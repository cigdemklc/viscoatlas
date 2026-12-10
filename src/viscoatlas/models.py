"""The six models, the subsampling of the molecules and the Optuna search.

Each fit uses a subsample of 80% of the training molecules; a molecule is
either wholly in or wholly out of a fit. Imputation, scaling and the target
transform are fitted inside the pipeline on the data it receives.
The search runs Optuna with 3x5 inner cross-validation on the development
pool, scored by the macro weighted MAE on ln η. It writes the stored
hyperparameters to `results/hyperparameters.json`.
"""
from __future__ import annotations

import glob
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel, DotProduct, Matern,
                                              RBF, RationalQuadratic, WhiteKernel)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from viscoatlas import config
from viscoatlas import data
from viscoatlas.splits import DevPool, load_dev_pool

logger = logging.getLogger(__name__)

try:
    import catboost as cb
    HAS_CAT = True
except Exception:
    HAS_CAT = False

# HP_DIR holds the journal study, trial log and best-params file of each search.
# FROZEN_HP_JSON holds the stored hyperparameters, merged by
# `pipeline.py tune --collect`.
HP_DIR = os.path.join(config.RESULTS_DIR, "hpo")
FROZEN_HP_JSON = os.path.join(config.RESULTS_DIR, "hyperparameters.json")
os.makedirs(HP_DIR, exist_ok=True)

_MLP_ARCHS = ["64", "128", "128_64", "256_128", "128_64_32", "256_128_64",
              "512", "1024", "512_256", "128_128_128", "256_128_64_32",
              "128_128_128_128", "512_256_128_64"]
_BOUNDARY_PROBES = {
    "CatBoost":    [{"depth": 1}, {"depth": 2}],
    "K Neighbors": [{"n_neighbors": 1}],
}
GP_N_RESTARTS = 2


# Subsampling of the molecules
def weighted_subsample_molecule_level(
    X: pd.DataFrame,
    y: pd.Series,
    weights: np.ndarray,
    groups: pd.Series,
    strata: Optional[pd.Series] = None,
    sample_fraction: float = config.SUBAGG_FRACTION,
    random_state: int = config.SEED,
) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.Series], pd.Series]:
    """Draw `sample_fraction` of the molecules and return all their data points.

    Molecules are drawn without replacement with probability proportional to
    their mean sample weight.
    `groups` is the molecule identifier of each data point.
    """
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
    rng = np.random.RandomState(random_state)

    group_vals = groups.to_numpy() if hasattr(groups, "to_numpy") else np.asarray(groups)
    w = np.asarray(weights, dtype=float)

    unique = np.unique(group_vals)
    group_rows = {g: np.where(group_vals == g)[0] for g in unique}
    group_w = np.array([w[group_rows[g]].mean() for g in unique])
    group_w = np.clip(group_w, 0.0, None)
    if group_w.sum() <= 0:
        group_w = np.ones(len(unique))
    probs = group_w / group_w.sum()

    n_keep = max(1, int(round(sample_fraction * len(unique))))
    n_keep = min(n_keep, len(unique))
    drawn = unique[rng.choice(len(unique), size=n_keep, replace=False, p=probs)]

    rows = np.sort(np.concatenate([group_rows[g] for g in drawn]))
    X_res = X.iloc[rows].reset_index(drop=True)
    y_res = y.iloc[rows].reset_index(drop=True)
    strata_res = (strata.iloc[rows].reset_index(drop=True) if strata is not None else None)
    groups_res = pd.Series(group_vals[rows]).reset_index(drop=True)
    return X_res, y_res, strata_res, groups_res


# The six models
class MLPWithArch(MLPRegressor):
    """MLP that accepts an architecture string such as '128_64_32'."""

    def __init__(self, arch="128_64", activation="relu", solver="adam", alpha=1e-4,
                 batch_size=64, learning_rate_init=1e-3, learning_rate="adaptive",
                 max_iter=5000, early_stopping=False, n_iter_no_change=50,
                 momentum=0.9, nesterovs_momentum=True, beta_1=0.9, beta_2=0.999,
                 validation_fraction=0.1, tol=1e-5, random_state=None):
        super().__init__(
            hidden_layer_sizes=self._parse_arch(arch), activation=activation,
            solver=solver, alpha=alpha, batch_size=batch_size,
            learning_rate_init=learning_rate_init, learning_rate=learning_rate,
            max_iter=max_iter, early_stopping=early_stopping,
            n_iter_no_change=n_iter_no_change, momentum=momentum,
            nesterovs_momentum=nesterovs_momentum, beta_1=beta_1, beta_2=beta_2,
            validation_fraction=validation_fraction, tol=tol,
            random_state=random_state)
        self.arch = arch

    @staticmethod
    def _parse_arch(arch):
        if isinstance(arch, (tuple, list)):
            return tuple(arch)
        parts = [p for p in str(arch).split("_") if p]
        if not parts:
            raise ValueError(f"Empty MLP arch: {arch!r}")
        return tuple(int(p) for p in parts)


def default_params(model_name: str) -> Dict:
    """Default hyperparameters, used for dry runs and the selection of K."""
    return {
        "Gaussian Process": dict(kernel="matern15", alpha=1e-6, n_restarts=4),
        "MLP Regressor":    dict(arch="128_64_32", activation="tanh", alpha=0.1,
                                 solver="lbfgs", max_iter=10000),
        "Ridge":            dict(alpha=10.0),
        "K Neighbors":      dict(n_neighbors=5, weights="distance", metric="manhattan"),
        "Random Forest":    dict(n_estimators=1000, max_depth=20, max_features=0.5),
        "CatBoost":         dict(iterations=1000, learning_rate=0.03, depth=5,
                                 l2_leaf_reg=1.0, subsample=0.8),
    }[model_name]


def _build_base(model_name: str, p: Dict, random_state: int,
                n_features: Optional[int] = None):
    """The bare regressor for one params dict."""
    if model_name == "Gaussian Process":
        kname = p.get("kernel", "matern15")
        bounds = (1e-2, 1e6)

        def stationary(kind, ls0):
            ls = (np.full(int(n_features), float(ls0))
                  if (p.get("ard", False) and n_features) else float(ls0))
            if kind == "rbf":
                return ConstantKernel(1.0) * RBF(ls, bounds)
            if kind == "rq":
                return ConstantKernel(1.0) * RationalQuadratic(  # sklearn RQ is isotropic
                    length_scale=float(ls0), alpha=p.get("rq_alpha", 1.0))
            nu = {"matern05": 0.5, "matern15": 1.5, "matern25": 2.5}.get(kind, 1.5)
            return ConstantKernel(1.0) * Matern(ls, bounds, nu=nu)

        ls0 = p.get("length_scale", 1.0)
        if kname in ("rbf+matern15", "rbf+rbf"):
            k = stationary("rbf", ls0) + stationary(
                kname.split("+")[1], p.get("length_scale2", 100.0))
        elif kname == "rbf+dot":
            k = stationary("rbf", ls0) + DotProduct(
                sigma_0=p.get("sigma_0", 1.0), sigma_0_bounds=(1e-5, 1e5))
        else:
            k = stationary(kname, ls0)
        if p.get("with_white", True):
            k = k + WhiteKernel(noise_level=p.get("noise_level", 1e-3),
                                noise_level_bounds=(1e-9, 2.0))
        return GaussianProcessRegressor(kernel=k, alpha=p.get("alpha", 1e-6),
                                        normalize_y=False,
                                        n_restarts_optimizer=p.get("n_restarts", GP_N_RESTARTS),
                                        random_state=random_state)
    if model_name == "MLP Regressor":
        return MLPWithArch(arch=p.get("arch", "128_64_32"),
                           activation=p.get("activation", "tanh"),
                           solver=p.get("solver", "lbfgs"),
                           alpha=p.get("alpha", 0.1),
                           batch_size=p.get("batch_size", 64),
                           learning_rate_init=p.get("learning_rate_init", 1e-3),
                           learning_rate=p.get("learning_rate", "adaptive"),
                           max_iter=p.get("max_iter", 10000),
                           early_stopping=p.get("early_stopping", False),
                           n_iter_no_change=p.get("n_iter_no_change", 50),
                           momentum=p.get("momentum", 0.9),
                           nesterovs_momentum=p.get("nesterovs_momentum", True),
                           beta_1=p.get("beta_1", 0.9),
                           beta_2=p.get("beta_2", 0.999),
                           validation_fraction=p.get("validation_fraction", 0.1),
                           random_state=random_state)
    if model_name == "Ridge":
        return Ridge(alpha=p.get("alpha", 10.0), solver=p.get("solver", "auto"),
                     random_state=random_state, max_iter=p.get("max_iter", 10000))
    if model_name == "K Neighbors":
        return KNeighborsRegressor(n_neighbors=p.get("n_neighbors", 5),
                                   weights=p.get("weights", "distance"),
                                   metric=p.get("metric", "manhattan"),
                                   p=p.get("p", 2), n_jobs=1)
    if model_name == "Random Forest":
        bootstrap = p.get("bootstrap", True)
        return RandomForestRegressor(
            n_estimators=p.get("n_estimators", 1000), max_depth=p.get("max_depth", 20),
            min_samples_split=p.get("min_samples_split", 2),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            max_features=p.get("max_features", 0.5),
            criterion=p.get("criterion", "squared_error"),
            bootstrap=bootstrap,
            max_samples=p.get("max_samples") if bootstrap else None,
            ccp_alpha=p.get("ccp_alpha", 0.0),
            min_impurity_decrease=p.get("min_impurity_decrease", 0.0),
            random_state=random_state, n_jobs=1)
    if model_name == "CatBoost":
        if not HAS_CAT:
            raise RuntimeError("catboost not installed")
        kw = dict(
            iterations=p.get("iterations", 1000),
            learning_rate=p.get("learning_rate", 0.03),
            depth=p.get("depth", 5), l2_leaf_reg=p.get("l2_leaf_reg", 1.0),
            colsample_bylevel=p.get("colsample_bylevel", 0.8),
            random_strength=p.get("random_strength", 1.0),
            min_data_in_leaf=p.get("min_data_in_leaf", 1),
            border_count=p.get("border_count", 254),
            loss_function=p.get("loss_function", "RMSE"),
            grow_policy=p.get("grow_policy", "SymmetricTree"),
            leaf_estimation_iterations=p.get("leaf_estimation_iterations", 1),
            bootstrap_type=p.get("bootstrap_type", "Bernoulli"),
            random_state=random_state, thread_count=1,
            verbose=0, allow_writing_files=False)
        if kw["bootstrap_type"] == "Bayesian":
            kw["bagging_temperature"] = p.get("bagging_temperature", 1.0)
        else:
            kw["subsample"] = p.get("subsample", 0.8)
        if kw["grow_policy"] == "Lossguide":
            kw["max_leaves"] = p.get("max_leaves", 31)
        return cb.CatBoostRegressor(**kw)
    raise ValueError(f"Unknown model: {model_name}")


def build_estimator(model_name: str, params: Optional[Dict] = None,
                    random_state: int = config.SEED,
                    n_features: Optional[int] = None) -> Pipeline:
    """The pipeline for one model: median imputation, scaling, standardised target.

    All three are fitted on the data passed to `fit`.
    `n_features` is used only by the GP ARD kernel.
    """
    p = params if params is not None else default_params(model_name)
    base = _build_base(model_name, p, random_state, n_features=n_features)
    wrapped = TransformedTargetRegressor(regressor=base, transformer=StandardScaler())
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   wrapped),
    ])


# Optuna search spaces
def suggest_params(trial, model_name: str) -> Dict:
    """Sample one configuration of `model_name`, keyed as `build_estimator` expects."""
    if model_name == "Gaussian Process":
        kernel = trial.suggest_categorical(
            "kernel", ["rbf", "matern05", "matern15", "matern25", "rq",
                       "rbf+matern15", "rbf+rbf", "rbf+dot"])
        p = {"kernel": kernel,
             "length_scale": trial.suggest_float("length_scale", 1e-4, 1e4, log=True),
             "ard": trial.suggest_categorical("ard", [False, True]),
             "n_restarts": GP_N_RESTARTS}
        if kernel == "rq":
            p["rq_alpha"] = trial.suggest_float("rq_alpha", 1e-2, 1e2, log=True)
        if kernel in ("rbf+matern15", "rbf+rbf"):
            p["length_scale2"] = trial.suggest_float("length_scale2", 1e-4, 1e4,
                                                     log=True)
        if kernel == "rbf+dot":
            p["sigma_0"] = trial.suggest_float("sigma_0", 1e-3, 1e3, log=True)
        p["with_white"] = trial.suggest_categorical("with_white", [True, False])
        if p["with_white"]:
            p["noise_level"] = trial.suggest_float("noise_level", 1e-9, 2.0, log=True)
            p["alpha"] = 1e-8
        else:
            p["alpha"] = trial.suggest_float("alpha", 1e-8, 1e-1, log=True)
        return p

    if model_name == "MLP Regressor":
        solver = trial.suggest_categorical("solver", ["lbfgs", "adam", "sgd"])
        p = {"solver": solver,
             "arch": trial.suggest_categorical("arch", _MLP_ARCHS),
             "activation": trial.suggest_categorical("activation",
                                                     ["relu", "tanh", "logistic"]),
             "alpha": trial.suggest_float("alpha", 1e-8, 10.0, log=True),
             "max_iter": trial.suggest_int("max_iter", 1000, 10000, log=True)}
        if solver in ("adam", "sgd"):
            p["learning_rate_init"] = trial.suggest_float("learning_rate_init",
                                                          1e-6, 1e-1, log=True)
            p["batch_size"] = trial.suggest_int("batch_size", 16, 256, log=True)
            p["early_stopping"] = trial.suggest_categorical("early_stopping",
                                                            [True, False])
            p["n_iter_no_change"] = trial.suggest_int("n_iter_no_change", 5, 50)
            if p["early_stopping"]:
                p["validation_fraction"] = trial.suggest_float(
                    "validation_fraction", 0.05, 0.2)
        if solver == "adam":
            p["beta_1"] = trial.suggest_float("beta_1", 0.5, 0.99)
            p["beta_2"] = trial.suggest_float("beta_2", 0.99, 0.9999)
        if solver == "sgd":
            p["momentum"] = trial.suggest_float("momentum", 0.5, 0.99)
            p["nesterovs_momentum"] = trial.suggest_categorical(
                "nesterovs_momentum", [True, False])
            p["learning_rate"] = trial.suggest_categorical(
                "learning_rate", ["constant", "adaptive"])
        return p

    if model_name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-7, 1e5, log=True)}

    if model_name == "K Neighbors":
        metric = trial.suggest_categorical(
            "metric", ["euclidean", "manhattan", "chebyshev", "minkowski"])
        p = {"n_neighbors": trial.suggest_int("n_neighbors", 1, 60),
             "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
             "metric": metric}
        if metric == "minkowski":
            p["p"] = trial.suggest_int("p", 3, 5)
        return p

    if model_name == "Random Forest":
        p = {"n_estimators": trial.suggest_int("n_estimators", 200, 3000, step=100),
             "max_depth": trial.suggest_int("max_depth", 5, 50),
             "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
             "max_features": trial.suggest_float("max_features", 0.05, 1.0, log=True),
             "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-8, 1e-2, log=True),
             "min_impurity_decrease": trial.suggest_float(
                 "min_impurity_decrease", 1e-8, 1e-2, log=True),
             "bootstrap": trial.suggest_categorical("bootstrap", [True, False])}
        if p["bootstrap"]:
            p["max_samples"] = trial.suggest_float("max_samples", 0.5, 1.0)
        return p

    if model_name == "CatBoost":
        p = {"iterations": trial.suggest_int("iterations", 200, 3000, step=100),
             "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
             "depth": trial.suggest_int("depth", 1, 12),
             "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 30.0, log=True),
             "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.3, 1.0),
             "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0,
                                                    log=True),
             "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
             "border_count": trial.suggest_int("border_count", 32, 255),
             "loss_function": trial.suggest_categorical(
                 "loss_function", ["RMSE", "MAE", "Huber:delta=1.0"]),
             "leaf_estimation_iterations": trial.suggest_int(
                 "leaf_estimation_iterations", 1, 10),
             "grow_policy": trial.suggest_categorical(
                 "grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"]),
             "bootstrap_type": trial.suggest_categorical(
                 "bootstrap_type", ["Bernoulli", "Bayesian", "MVS"])}
        if p["bootstrap_type"] == "Bayesian":
            p["bagging_temperature"] = trial.suggest_float("bagging_temperature",
                                                           0.0, 10.0)
        else:
            p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
        if p["grow_policy"] == "Lossguide":
            p["max_leaves"] = trial.suggest_int("max_leaves", 16, 128)
        return p

    raise ValueError(f"Unknown model: {model_name}")


# Objective: macro weighted MAE on ln η
def _macro_weighted_mae(y_true, y_pred, classes, weights) -> float:
    """Mean over classes of the per-class weighted MAE on the model target."""
    df = pd.DataFrame({"yt": y_true, "yp": y_pred, "cls": classes, "w": weights})
    per_class = []
    for _, g in df.groupby("cls", observed=True):
        w = g["w"].to_numpy()
        w = w / w.sum() if w.sum() > 0 else np.ones(len(g)) / len(g)
        per_class.append(float(np.sum(w * np.abs(g["yp"] - g["yt"]))))
    return float(np.mean(per_class)) if per_class else np.nan


def _macro_r2_log(y_true, y_pred, classes) -> float:
    df = pd.DataFrame({"yt": y_true, "yp": y_pred, "cls": classes})
    vals = []
    for _, g in df.groupby("cls", observed=True):
        if len(g) >= 3 and np.var(g["yt"]) > 0:
            vals.append(r2_score(g["yt"], g["yp"]))
    return float(np.mean(vals)) if vals else np.nan


def _fold_plan(dev: DevPool, features: List[str],
               n_reps: int, n_folds: int) -> List[Dict]:
    """The folds, weights and subsamples of the inner cross-validation.

    They do not depend on the trial, so they are computed once per study.
    """
    X = dev.X[features].reset_index(drop=True)
    y = dev.y.reset_index(drop=True)
    df_dev = dev.df.reset_index(drop=True)
    classes = df_dev[config.CLASS_COL]
    strata = dev.strata.reset_index(drop=True)
    mol_codes = dev.mol_codes.reset_index(drop=True)

    plan: List[Dict] = []
    for rep in range(n_reps):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                    random_state=config.SEED + rep)
        for tr, va in sgkf.split(X, strata, dev.groups):
            w_tr = data.compute_joint_weights(df_dev.iloc[tr])
            Xr, yr, _, _ = weighted_subsample_molecule_level(
                X.iloc[tr], y.iloc[tr], w_tr, mol_codes.iloc[tr],
                sample_fraction=config.SUBAGG_FRACTION,
                random_state=config.SEED + rep)
            plan.append({"Xr": Xr, "yr": yr, "Xva": X.iloc[va],
                         "yva": y.iloc[va].to_numpy(),
                         "cva": classes.iloc[va].to_numpy(),
                         "wva": data.compute_joint_weights(df_dev.iloc[va])})
    return plan


def _evaluate_fold(model_name: str, params: Dict, fold: Dict,
                   n_features: int) -> Tuple[float, float]:
    """(macro weighted MAE, macro R2_log) of one configuration on one fold."""
    est = build_estimator(model_name, params, random_state=config.SEED,
                          n_features=n_features)
    est.fit(fold["Xr"], fold["yr"])
    pred = est.predict(fold["Xva"])
    return (_macro_weighted_mae(fold["yva"], pred, fold["cva"], fold["wva"]),
            _macro_r2_log(fold["yva"], pred, fold["cva"]))


# One search (model, K, with or without products)
def optimize_model_k(model_name: str, K: int = config.K_FINAL,
                     dev: Optional[DevPool] = None,
                     n_trials: Optional[int] = None,
                     n_reps: int = config.HP_INNER_REPS,
                     n_folds: int = config.HP_INNER_FOLDS,
                     save: bool = True,
                     features: Optional[List[str]] = None,
                     tag_suffix: str = "",
                     worker: int = 0) -> Dict:
    """Run the TPE search for one model at one K; write the study and best parameters.

    `features` replaces the selected features of K (the product-free comparison
    selects its own). `tag_suffix` is added to the study name and file names.
    The study is stored in a journal file, so several `worker` processes can
    search it at once. Every trial is evaluated on all inner folds.
    """
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if n_trials is None:
        n_trials = config.hp_trials_for(model_name, K, tag_suffix)

    if dev is None:
        dev = load_dev_pool()
    features = features or config.features_for_K(K)
    missing = [f for f in features if f not in dev.X.columns]
    if missing:
        raise KeyError(f"{len(missing)} K={K} features absent from pool, e.g. {missing[:3]}")

    plan = _fold_plan(dev, features, n_reps, n_folds)
    n_features = len(features)

    tag = config.study_tag(model_name, K, tag_suffix)
    storage = None
    if save:
        path = os.path.join(HP_DIR, tag + ".journal")
        storage = JournalStorage(JournalFileBackend(
            path, lock_obj=JournalFileOpenLock(path)))
    study = optuna.create_study(
        study_name=tag, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED + worker,
                                           multivariate=True,
                                           constant_liar=True),
        pruner=optuna.pruners.NopPruner(),
        storage=storage, load_if_exists=True)

    seen_failures: set = set()

    def objective(trial):
        params = suggest_params(trial, model_name)
        maes, r2s = [], []
        try:
            for fold in plan:
                mae, r2 = _evaluate_fold(model_name, params, fold, n_features)
                maes.append(mae)
                r2s.append(r2)
        except Exception as e:
            cause = f"{type(e).__name__}: {e}"
            if cause not in seen_failures:
                seen_failures.add(cause)
                logger.warning("[%s] trials FAIL with %s", tag, cause)
            raise
        trial.set_user_attr("macro_r2_log", float(np.nanmean(r2s)))
        return float(np.nanmean(maes))

    def _complete():
        return len([t for t in study.trials if t.state == TrialState.COMPLETE])

    if worker == 0 and _complete():
        incumbent = dict(study.best_params)
        for probe in _BOUNDARY_PROBES.get(model_name, []):
            study.enqueue_trial({**incumbent, **probe}, skip_if_exists=True)

    remaining = max(0, n_trials - _complete())
    if remaining:
        study.optimize(objective, n_trials=remaining, catch=(Exception,),
                       callbacks=[MaxTrialsCallback(
                           n_trials, states=(TrialState.COMPLETE,))],
                       show_progress_bar=False)

    best = {"model": model_name, "K": K,
            "best_value_macro_mae": study.best_value,
            "best_macro_r2_log": study.best_trial.user_attrs.get("macro_r2_log"),
            "best_params": dict(study.best_params),
            "n_trials": _complete()}

    if save:
        with open(os.path.join(HP_DIR, tag + "__best.json"), "w") as f:
            json.dump(best, f, indent=2, default=str)
        study.trials_dataframe().to_csv(os.path.join(HP_DIR, tag + "__log.csv"),
                                        index=False)
    logger.info("[%s] best macro-MAE=%.4f (macro R2_log=%.3f) over %d complete trials",
                tag, best["best_value_macro_mae"],
                best["best_macro_r2_log"] or float("nan"), best["n_trials"])
    return best


# Stored hyperparameters
def frozen_studies() -> Dict[str, Dict]:
    """All stored studies, keyed by study tag; empty if the file is missing."""
    if not os.path.exists(FROZEN_HP_JSON):
        return {}
    with open(FROZEN_HP_JSON) as f:
        return json.load(f)


def frozen_params(model_name: str, K: Optional[int] = None, tag_suffix: str = "",
                  strict: bool = True) -> Dict:
    """Tuned hyperparameters for one model, K and study tag.

    Reads `hyperparameters.json`, then the best-params file in HP_DIR. If
    neither has an entry, raises FileNotFoundError when `strict`, otherwise
    returns the defaults.
    """
    K = config.K_FINAL if K is None else K
    tag = config.study_tag(model_name, K, tag_suffix)

    rec = frozen_studies().get(tag)
    if rec is not None:
        return dict(rec["params"])

    scratch = os.path.join(HP_DIR, tag + "__best.json")
    if os.path.exists(scratch):
        with open(scratch) as f:
            return dict(json.load(f)["best_params"])

    if strict:
        raise FileNotFoundError(
            f"No tuned hyperparameters for study {tag}. Run `pipeline.py tune` "
            f"then `pipeline.py tune --collect`.")
    logger.warning("No tuned hyperparameters for %s; using defaults (dry runs only).", tag)
    return default_params(model_name)


def collect_frozen_params() -> Dict[str, Dict]:
    """Merge the best-params files of HP_DIR into `hyperparameters.json`."""
    out = frozen_studies()
    for path in sorted(glob.glob(os.path.join(HP_DIR, "*__best.json"))):
        tag = os.path.basename(path)[:-len("__best.json")]
        with open(path) as f:
            d = json.load(f)
        out[tag] = {
            "model": d["model"],
            "K": d["K"],
            "arm": "nocross" if tag.endswith("_ablation") else "main",
            "n_trials": d["n_trials"],
            "best_at_trial": _best_trial_number(tag),
            "macro_mae": d["best_value_macro_mae"],
            "macro_r2_log": d["best_macro_r2_log"],
            "params": d["best_params"],
        }
    with open(FROZEN_HP_JSON, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    logger.info("Collected %d studies into %s", len(out), FROZEN_HP_JSON)
    return out


def _best_trial_number(tag: str) -> Optional[int]:
    """Number of the completed trial with the best value, read from the journal file."""
    path = os.path.join(HP_DIR, tag + ".journal")
    if not os.path.exists(path):
        return None
    number, state = {}, {}
    nxt = 0
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("op_code") == 4:
                number[d.get("trial_id", nxt)] = nxt
                nxt += 1
            elif d.get("op_code") == 6 and d.get("state") == 1 and d.get("values"):
                state[d["trial_id"]] = float(d["values"][0])
    done = {number[t]: v for t, v in state.items() if t in number}
    return min(done, key=done.get) if done else None
