"""Metrics, the final fits of the six models and the product-free comparison.

Metrics are computed on ln η and on η (mPa·s). Each model is fitted on the
training set of each split with the stored hyperparameters and predicts the
test set; the prediction is the mean of ten fits. The product-free comparison
repeats feature selection, tuning and evaluation without the
descriptor-temperature products. Results are written to `results/`.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from viscoatlas import config
from viscoatlas import data
from viscoatlas import models
from viscoatlas import selection
from viscoatlas import splits
from viscoatlas.models import weighted_subsample_molecule_level
from viscoatlas.splits import load_dev_pool

logger = logging.getLogger(__name__)

RESID_PATH   = os.path.join(config.RESULTS_DIR, "residuals_main.parquet")
METRICS_PATH = os.path.join(config.RESULTS_DIR, "metrics_main.csv")


# Metrics and residual records
def inverse_target(arr) -> np.ndarray:
    """Convert ln η to η (mPa·s)."""
    arr = np.asarray(arr, dtype=float)
    return np.exp(arr) if config.USE_LOG_TARGET else arr


def _rmse(yt, yp) -> float:
    return float(np.sqrt(mean_squared_error(yt, yp)))


def compute_metrics(y_true_model: np.ndarray, y_pred_model: np.ndarray) -> Dict[str, float]:
    """Metrics on η (mPa·s) and on ln η, from ln η inputs; AARD_pct is in percent."""
    yt_m = np.asarray(y_true_model, dtype=float).ravel()
    yp_m = np.asarray(y_pred_model, dtype=float).ravel()
    yt_p, yp_p = inverse_target(yt_m), inverse_target(yp_m)

    out = {
        "R2_orig": r2_score(yt_p, yp_p) if len(yt_p) >= 2 else np.nan,
        "RMSE":    _rmse(yt_p, yp_p) if len(yt_p) else np.nan,
        "MAE":     float(mean_absolute_error(yt_p, yp_p)) if len(yt_p) else np.nan,
        "AARD_pct": float(100 * np.mean(np.abs(yp_p - yt_p) / yt_p)) if len(yt_p) else np.nan,
    }
    if config.USE_LOG_TARGET:
        out["R2_log"]   = r2_score(yt_m, yp_m) if len(yt_m) >= 2 else np.nan
        out["RMSE_log"] = _rmse(yt_m, yp_m) if len(yt_m) else np.nan
        out["MAE_log"]  = float(mean_absolute_error(yt_m, yp_m)) if len(yt_m) else np.nan
    return out


def residual_records(y_true_model: np.ndarray, y_pred_model: np.ndarray,
                     df_meta: pd.DataFrame, model: str, split: str,
                     partition: str = "test") -> pd.DataFrame:
    """One record per data point; `df_meta` is aligned with the predictions."""
    yt_m = np.asarray(y_true_model, dtype=float).ravel()
    yp_m = np.asarray(y_pred_model, dtype=float).ravel()
    yt_p, yp_p = inverse_target(yt_m), inverse_target(yp_m)
    return pd.DataFrame({
        "model": model,
        "split": split,
        "partition": partition,
        "Chemical Class": df_meta[config.CLASS_COL].to_numpy(),
        "temp_bin": df_meta["temp_bin"].to_numpy(),
        "T_K": df_meta[config.T_COL].to_numpy(),
        "SMILES_Canon": df_meta[config.CANON_COL].to_numpy(),
        "y_true_log": yt_m, "y_pred_log": yp_m,
        "y_true": yt_p, "y_pred": yp_p,
        "resid_log": yp_m - yt_m,
        "abs_err_log": np.abs(yp_m - yt_m),
        "abs_err": np.abs(yp_p - yt_p),
        "is_cold": data.is_cold(df_meta[config.T_COL].to_numpy()),
    })


def _group_metrics(g: pd.DataFrame) -> pd.Series:
    """Metrics of one group of records; AARD_pct is in percent."""
    yt_m, yp_m = g["y_true_log"].to_numpy(), g["y_pred_log"].to_numpy()
    yt_p, yp_p = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
    n = len(g)
    return pd.Series({
        "n": n,
        "R2_log":   r2_score(yt_m, yp_m) if (n >= 3 and np.var(yt_m) > 0) else np.nan,
        "R2_orig":  r2_score(yt_p, yp_p) if (n >= 3 and np.var(yt_p) > 0) else np.nan,
        "RMSE_log": _rmse(yt_m, yp_m) if n else np.nan,
        "MAE_log":  float(np.mean(np.abs(yp_m - yt_m))) if n else np.nan,
        "RMSE":     _rmse(yt_p, yp_p) if n else np.nan,
        "MAE":      float(np.mean(g["abs_err"])) if n else np.nan,
        "AARD_pct": float(100 * np.mean(np.abs(yp_p - yt_p) / yt_p)) if n else np.nan,
    })


def stratified_metrics(resid_df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Metrics for each group of the columns `by`, from the residual records."""
    cols = [c for c in resid_df.columns if c not in by]
    return (resid_df.groupby(by, observed=True)[cols]
            .apply(_group_metrics)
            .reset_index())


def write_stratified_reports(resid_df: pd.DataFrame, outdir: str,
                             suffix: str = "") -> None:
    """Write the four metric tables: overall, by class, by temperature range, by both.

    Each is split by model, split and partition. `suffix` is added to the file
    names before the extension.
    """
    specs = {
        "metrics_overall.csv":    ["model", "split", "partition"],
        "metrics_by_class.csv":   ["model", "split", "partition", "Chemical Class"],
        "metrics_by_tempbin.csv": ["model", "split", "partition", "temp_bin"],
        "metrics_by_cell.csv":    ["model", "split", "partition",
                                   "Chemical Class", "temp_bin"],
    }
    for fname, by in specs.items():
        stem, ext = os.path.splitext(fname)
        stratified_metrics(resid_df, by).to_csv(
            os.path.join(outdir, f"{stem}{suffix}{ext}"), index=False)


def select_workhorse(resid_df: pd.DataFrame, split: str = "cold",
                     partition: str = "test") -> str:
    """Name of the model shown in the single-model figures.

    It is the model with the lowest MAE_log on the test set of `split`.
    """
    d = resid_df
    if "partition" in d.columns:
        d = d[d["partition"] == partition]
    d = d[d["split"] == split]
    if d.empty:
        return str(resid_df["model"].iloc[0])
    return str(d.groupby("model")["abs_err_log"].mean().idxmin())


#  Final fits
def load_frozen_params(model_name: str, K: int = None, strict: bool = True) -> Dict:
    """Stored hyperparameters for a model and K, with the products."""
    return models.frozen_params(model_name, K, strict=strict)


def _predict_ensemble(model_name: str, params: Dict,
                      X_dev: pd.DataFrame, y_dev: pd.Series, df_dev: pd.DataFrame,
                      mol_codes_dev: pd.Series, X_ho: pd.DataFrame,
                      n_members: int, seed_base: int,
                      keep_members: bool = False
                      ) -> Tuple[np.ndarray, np.ndarray, int, List]:
    """Average `n_members` fits over the training and test data points.

    Each fit uses a subsample of 80% of the training molecules.
    """
    weights = data.compute_joint_weights(df_dev)
    pred_dev = np.zeros(len(X_dev), dtype=float)
    pred_ho = np.zeros(len(X_ho), dtype=float)
    used = 0
    members = []
    for m in range(n_members):
        Xr, yr, _, _ = weighted_subsample_molecule_level(
            X_dev, y_dev, weights, mol_codes_dev,
            sample_fraction=config.SUBAGG_FRACTION, random_state=seed_base + m)
        est = models.build_estimator(model_name, params, random_state=config.SEED,
                                     n_features=X_dev.shape[1])
        try:
            est.fit(Xr, yr)
            pred_dev += np.asarray(est.predict(X_dev), dtype=float).ravel()
            pred_ho += np.asarray(est.predict(X_ho), dtype=float).ravel()
            used += 1
            if keep_members:
                members.append(est)
        except Exception as e:
            logger.warning("[%s] fit %d/%d FAILED: %s",
                           model_name, m + 1, n_members, e)
    if used == 0:
        raise RuntimeError(f"All fits failed for {model_name}")
    if used < n_members:
        logger.warning("[%s] only %d/%d fits succeeded.",
                       model_name, used, n_members)
    return pred_dev / used, pred_ho / used, used, members


def evaluate_split(model_name: str, params: Dict, features: List[str],
                   X_full: pd.DataFrame, df_full: pd.DataFrame, y_full: pd.Series,
                   dev_idx: np.ndarray, holdout_idx: np.ndarray, split_name: str,
                   n_members: int = config.N_ENSEMBLE_MEMBERS,
                   seed_base: int = config.SEED,
                   save_models_dir: str = None) -> pd.DataFrame:
    """Fit on the training set of a split, predict its test set, return the records."""
    Xf = X_full[features]
    X_dev, y_dev, df_dev = Xf.iloc[dev_idx], y_full.iloc[dev_idx], df_full.iloc[dev_idx]
    X_ho, y_ho, df_ho = (Xf.iloc[holdout_idx], y_full.iloc[holdout_idx],
                         df_full.iloc[holdout_idx])
    mol_codes_dev = pd.Series(
        df_dev[config.CANON_COL].astype("category").cat.codes.to_numpy(),
        index=X_dev.index)

    pred_dev, pred_ho, used, members = _predict_ensemble(
        model_name, params, X_dev, y_dev, df_dev, mol_codes_dev, X_ho,
        n_members, seed_base, keep_members=save_models_dir is not None)

    if save_models_dir:
        import joblib
        d = os.path.join(save_models_dir, split_name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, model_name.replace(" ", "_") + ".joblib")
        joblib.dump({"model": model_name, "split": split_name,
                     "params": params, "features": list(X_dev.columns),
                     "members": members, "seed_base": seed_base,
                     "n_members_used": used}, path, compress=3)
        logger.info("[%s|%s] saved %d fits -> %s",
                    model_name, split_name, used, path)

    rec_train = residual_records(y_dev.to_numpy(), pred_dev, df_dev,
                                 model_name, split_name, partition="train")
    rec_test = residual_records(y_ho.to_numpy(), pred_ho, df_ho,
                                model_name, split_name, partition="test")
    rec_train["n_ensemble_members_used"] = used
    rec_test["n_ensemble_members_used"] = used
    return pd.concat([rec_train, rec_test], ignore_index=True)


def run_main_arm(model_names: Optional[List[str]] = None, K: int = None,
                 n_members: int = config.N_ENSEMBLE_MEMBERS,
                 strict_hps: bool = True, force: bool = False,
                 save_models: bool = False) -> None:
    """Fit and score the six models on the three splits, with the products."""
    model_names = model_names or config.MODEL_PANEL
    K = config.K_FINAL if K is None else K
    features = config.features_for_K(K)

    if (os.path.exists(RESID_PATH) or os.path.exists(METRICS_PATH)) and not force:
        raise FileExistsError(
            f"{RESID_PATH} / {METRICS_PATH} already exist. These files are "
            "OVERWRITTEN, not appended; pass --force to replace them.")

    frozen = {m: load_frozen_params(m, K, strict=strict_hps) for m in model_names}
    models_dir = os.path.join(config.RESULTS_DIR, "models") if save_models else None

    X_full = pd.read_parquet(config.PRECOMPUTE_X)
    df_full = pd.read_parquet(config.PRECOMPUTE_DF)
    y_full = pd.read_parquet(config.PRECOMPUTE_Y).iloc[:, 0]
    manifest = splits.load_manifest()

    missing = [f for f in features if f not in X_full.columns]
    if missing:
        raise KeyError(f"{len(missing)} K={K} features absent from cache, "
                       f"e.g. {missing[:3]}")

    resid_all, metric_rows = [], []
    for split_name in config.SPLIT_REGIMES:
        reg = manifest["regimes"][split_name]
        dev_idx = np.asarray(reg["dev_idx"], dtype=int)
        ho_idx = np.asarray(reg["holdout_idx"], dtype=int)
        logger.info("=== split=%s | training=%d test=%d ===",
                    split_name, len(dev_idx), len(ho_idx))
        for model_name in model_names:
            rec = evaluate_split(model_name, frozen[model_name], features,
                                 X_full, df_full, y_full, dev_idx, ho_idx,
                                 split_name, n_members, save_models_dir=models_dir)
            resid_all.append(rec)
            te = rec[rec["partition"] == "test"]
            mets = compute_metrics(te["y_true_log"].to_numpy(),
                                   te["y_pred_log"].to_numpy())
            metric_rows.append({"model": model_name, "split": split_name,
                                "n": len(te), **mets})
            logger.info("  %-18s [test] R2_log=%.3f RMSE=%.3f MAE=%.3f",
                        model_name, mets.get("R2_log", float("nan")),
                        mets["RMSE"], mets["MAE"])

    residuals = pd.concat(resid_all, ignore_index=True)
    residuals.to_parquet(RESID_PATH)
    pd.DataFrame(metric_rows).to_csv(METRICS_PATH, index=False)
    write_stratified_reports(residuals, config.RESULTS_DIR)
    logger.info("Wrote %s (%d rows), %s, and the stratified metric tables",
                RESID_PATH, len(residuals), METRICS_PATH)

    run_manifest = {
        "K": K, "features": features, "models": model_names,
        "n_ensemble_members": n_members, "seed": config.SEED,
        "hyperparameters": {m: frozen[m] for m in model_names},
        "split_manifest": config.SPLIT_MANIFEST,
        "isolation_regimes": config.SPLIT_REGIMES,
        "timestamp": pd.Timestamp.now().isoformat(),
    }
    with open(os.path.join(config.RESULTS_DIR, "run_main_manifest.json"), "w") as f:
        json.dump(run_manifest, f, indent=2, default=str)


# Product-free comparison
def build_nocross_pool(df_full: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """The feature pool without the descriptor-temperature products, cached."""
    if (not force) and os.path.exists(config.PRECOMPUTE_X_NOCROSS):
        return pd.read_parquet(config.PRECOMPUTE_X_NOCROSS)
    X = data.generate_pool(df_full, include_cross_terms=False)
    X.to_parquet(config.PRECOMPUTE_X_NOCROSS)
    logger.info("Product-free pool: %d columns (cached).", X.shape[1])
    return X


def compare_splits(main_resid: pd.DataFrame, abl_resid: pd.DataFrame,
                   model_names: List[str]) -> pd.DataFrame:
    """MAE_log and RMSE (mPa·s) with and without the products, per split and partition."""
    rows = []
    for split in config.SPLIT_REGIMES:
        for model in model_names:
            m_all = main_resid[(main_resid.model == model) & (main_resid.split == split)]
            a_all = abl_resid[(abl_resid.model == model) & (abl_resid.split == split)]
            for part in ("train", "test"):
                m = m_all[m_all["partition"] == part]
                a = a_all[a_all["partition"] == part]
                if len(m) == 0 or len(a) == 0:
                    continue
                rows.append({
                    "split": split, "model": model,
                    "partition": part, "n": int(len(m)),
                    "MAE_log_with":    float(m["abs_err_log"].mean()),
                    "MAE_log_without": float(a["abs_err_log"].mean()),
                    "RMSE_with":       float(np.sqrt((m["abs_err"] ** 2).mean())),
                    "RMSE_without":    float(np.sqrt((a["abs_err"] ** 2).mean())),
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["delta_MAE_log"] = out["MAE_log_without"] - out["MAE_log_with"]
        out["pct_change"] = (100.0 * out["delta_MAE_log"]
                             / out["MAE_log_with"].replace(0, np.nan))
    return out


def run_ablation_arm(model_names: Optional[List[str]] = None, K: int = None,
                     retune: bool = True, n_trials: Optional[int] = None,
                     n_members: int = config.N_ENSEMBLE_MEMBERS,
                     fs_reps: int = config.FS_N_SUBAGG_REPS, n_jobs: int = -1,
                     stage: str = "all", save_models: bool = False) -> None:
    """Run the product-free comparison on the three splits.

    `stage` stops early: 'prep' after the pool and features, 'hpo' after tuning.
    `save_models` writes the fitted models to results/ablation/models_K<K>/.
    """
    os.makedirs(config.ABLATION_DIR, exist_ok=True)
    model_names = model_names or config.MODEL_PANEL
    K = config.K_FINAL if K is None else K

    df_full = pd.read_parquet(config.PRECOMPUTE_DF)
    y_full = pd.read_parquet(config.PRECOMPUTE_Y).iloc[:, 0]
    manifest = splits.load_manifest()

    X_nocross = build_nocross_pool(df_full)

    # Features: read the stored ones, or select them on the product-free pool.
    feat_json = os.path.join(config.ABLATION_DIR, "FEATURES_K_nocross.json")
    dev = load_dev_pool(X_override=X_nocross)
    if os.path.exists(feat_json):
        with open(feat_json) as f:
            features = json.load(f)[str(K)]
        logger.info("Reusing the stored product-free features (K=%d) from %s.",
                    K, feat_json)
    else:
        ranking, _ = selection.run_feature_selection(dev=dev, n_reps=fs_reps,
                                                     n_jobs=n_jobs, save=False,
                                                     tag="_nocross")
        K = min(K, len(ranking))
        with open(feat_json, "w") as f:
            json.dump({str(k): ranking["feature"].head(k).tolist()
                       for k in config.K_GRID if k <= len(ranking)}, f, indent=2)
        features = ranking["feature"].head(K).tolist()
        logger.info("Reselected %d features on the product-free pool -> %s.",
                    len(features), feat_json)
    if stage == "prep":
        return

    # Hyperparameters: use the stored ones, tune where missing.
    params_by_model: Dict[str, Dict] = {}
    for model in model_names:
        try:
            params_by_model[model] = models.frozen_params(
                model, K, tag_suffix="_ablation", strict=True)
            logger.info("[%s] stored product-free hyperparameters (K=%d).", model, K)
        except FileNotFoundError:
            if not retune:
                raise
            best = models.optimize_model_k(model, K=K, dev=dev, n_trials=n_trials,
                                           features=features,
                                           tag_suffix="_ablation", save=True)
            params_by_model[model] = best["best_params"]
    if stage == "hpo":
        return

    models_dir = (os.path.join(config.ABLATION_DIR, f"models_K{K}")
                  if save_models else None)
    resid_all = []
    for split_name in config.SPLIT_REGIMES:
        reg = manifest["regimes"][split_name]
        dev_idx = np.asarray(reg["dev_idx"], dtype=int)
        ho_idx = np.asarray(reg["holdout_idx"], dtype=int)
        for model in model_names:
            resid_all.append(evaluate_split(
                model, params_by_model[model], features, X_nocross, df_full,
                y_full, dev_idx, ho_idx, split_name, n_members,
                save_models_dir=models_dir))
    abl_resid = pd.concat(resid_all, ignore_index=True)
    abl_path = os.path.join(config.ABLATION_DIR, f"residuals_ablation_K{K}.parquet")
    abl_resid.to_parquet(abl_path)
    write_stratified_reports(abl_resid, config.ABLATION_DIR, suffix=f"_K{K}")
    logger.info("Wrote %s (%d rows) and the stratified metric tables for K=%d.",
                abl_path, len(abl_resid), K)

    if not os.path.exists(RESID_PATH):
        logger.warning("No main residuals at %s; run `evaluate --arm main` first to compare.",
                       RESID_PATH)
        return

    comp = compare_splits(pd.read_parquet(RESID_PATH), abl_resid, model_names)
    comp_path = os.path.join(config.ABLATION_DIR, f"ablation_by_split_K{K}.csv")
    comp.to_csv(comp_path, index=False)
    logger.info("Per-split comparison -> %s", comp_path)
    if not comp.empty:
        summary = (comp.groupby(["split", "partition"])
                   [["MAE_log_with", "MAE_log_without", "delta_MAE_log", "pct_change"]]
                   .mean().round(4))
        logger.info("Benefit of the descriptor-temperature products by split "
                    "(mean over models):\n%s",
                    summary.to_string())
