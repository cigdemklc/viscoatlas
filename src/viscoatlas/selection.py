"""Feature selection on the development pool and the choice of K.

1. Redundancy filter: features with an absolute Spearman rank correlation of
   at least `FS_CORR_THRESHOLD` are grouped; the feature most correlated with
   the target is kept from each group (Wang, Hou & Xu 2007).
2. Ranking on subsamples of 80% of the molecules: absolute Spearman
   correlation and mutual information with the target (ln eta) give ranks
   (Peng, Long & Ding 2005); the features are ordered by mean rank.
3. K is chosen from `K_GRID` by cross-validation with the six models and the
   one-standard-error rule.

Writes results/feature_ranking_2d.csv, FEATURES_K_2d.json,
K_selection_{curve,summary}.csv and K_final.json.
"""
from __future__ import annotations

import glob
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold

from viscoatlas import config
from viscoatlas import data
from viscoatlas import models
from viscoatlas.models import _macro_weighted_mae, weighted_subsample_molecule_level
from viscoatlas.splits import DevPool, load_dev_pool

logger = logging.getLogger(__name__)

RANKING_CSV     = os.path.join(config.RESULTS_DIR, "feature_ranking_2d.csv")
FEATURES_K_JSON = os.path.join(config.RESULTS_DIR, "FEATURES_K_2d.json")

PARTIAL_DIR         = os.path.join(config.RESULTS_DIR, "kselect")
PARTIAL_DIR_NOCROSS = os.path.join(config.ABLATION_DIR, "kselect_nocross")


# Weighted Spearman
def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    mx, my = np.sum(w * x), np.sum(w * y)
    cov = np.sum(w * (x - mx) * (y - my))
    vx = np.sum(w * (x - mx) ** 2)
    vy = np.sum(w * (y - my) ** 2)
    denom = np.sqrt(vx * vy)
    return float(cov / denom) if denom > 0 else 0.0


def weighted_spearman(x, y, w) -> float:
    """Weighted Pearson on the ranks of x and y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    if ok.sum() < 3:
        return 0.0
    rx = pd.Series(x[ok]).rank().to_numpy()
    ry = pd.Series(y[ok]).rank().to_numpy()
    return _weighted_pearson(rx, ry, w[ok])


# Redundancy filter
def layer1_prefilter(X: pd.DataFrame, y: pd.Series, weights: np.ndarray,
                     corr_threshold: float = config.FS_CORR_THRESHOLD,
                     tag: str = "") -> List[str]:
    """Redundancy filter: returns the kept features, ordered by descending
    absolute weighted Spearman correlation with the target.

    Features are visited in that order; a feature with an absolute correlation
    of at least `corr_threshold` to a kept feature is dropped. Writes
    results/fs_layer1_audit{tag}.csv.
    """
    cols = list(X.columns)
    rel = {c: abs(weighted_spearman(X[c].to_numpy(), y.to_numpy(), weights)) for c in cols}
    ordered = sorted(cols, key=lambda c: rel[c], reverse=True)

    Xr = X[ordered].rank().to_numpy()
    Xr = np.nan_to_num(Xr, nan=0.0)
    Xr = (Xr - Xr.mean(0)) / (Xr.std(0) + 1e-12)
    n = Xr.shape[1]

    kept: List[int] = []
    removed = np.zeros(n, dtype=bool)
    rep_of: Dict[str, str] = {}
    for i in range(n):
        if removed[i]:
            continue
        kept.append(i)
        corr = (Xr[:, i] @ Xr) / Xr.shape[0]
        for j in range(i + 1, n):
            if not removed[j] and abs(corr[j]) >= corr_threshold:
                removed[j] = True
                rep_of[ordered[j]] = ordered[i]

    survivors = [ordered[i] for i in kept]
    audit = pd.DataFrame(
        [{"feature": f, "status": "kept", "representative": f,
          "target_relevance": rel[f]} for f in survivors]
        + [{"feature": f, "status": "dropped", "representative": r,
            "target_relevance": rel[f]} for f, r in rep_of.items()])
    audit_path = os.path.join(config.RESULTS_DIR, f"fs_layer1_audit{tag}.csv")
    audit.to_csv(audit_path, index=False)
    logger.info("Layer 1: %d -> %d features after |r|>=%.2f de-correlation (-> %s).",
                len(cols), len(survivors), corr_threshold, audit_path)
    return survivors


# Ranking on subsamples of the molecules
def _rank_descending(scores: Dict[str, float], features: List[str]) -> np.ndarray:
    """Rank 1 = highest score, aligned to `features`."""
    s = np.array([scores.get(f, -np.inf) for f in features], dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(features), dtype=float)
    ranks[order] = np.arange(1, len(features) + 1)
    return ranks


def _one_replicate(rep_seed: int, X: pd.DataFrame, y: pd.Series, weights: np.ndarray,
                   mol_codes: pd.Series, features: List[str]) -> np.ndarray:
    """Rank of each feature on one subsample of the molecules.

    The two ranks, absolute Spearman correlation and mutual information with
    the target (scikit-learn), are averaged and ranked again.
    """
    Xr, yr, _, _ = weighted_subsample_molecule_level(
        X, y, weights, mol_codes, sample_fraction=config.SUBAGG_FRACTION,
        random_state=rep_seed)
    Xi = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(Xr),
                      columns=features)
    yv = yr.to_numpy()

    sp = {f: abs(weighted_spearman(Xi[f].to_numpy(), yv, np.ones(len(yv))))
          for f in features}
    rank_sp = _rank_descending(sp, features)
    mi = mutual_info_regression(Xi.to_numpy(), yv, random_state=rep_seed)
    rank_mi = _rank_descending({f: float(mi[i]) for i, f in enumerate(features)},
                               features)

    mean_rank = (rank_sp + rank_mi) / 2.0
    return _rank_descending({f: -mean_rank[i] for i, f in enumerate(features)}, features)


def layer2_consensus(X: pd.DataFrame, y: pd.Series, weights: np.ndarray,
                     mol_codes: pd.Series, features: List[str],
                     n_reps: int = config.FS_N_SUBAGG_REPS,
                     n_jobs: int = -1, tag: str = "") -> pd.DataFrame:
    """Mean rank, top-K frequency and rank std over `n_reps` subsamples."""
    Xf = X[features].reset_index(drop=True)
    yf = y.reset_index(drop=True)
    codes = mol_codes.reset_index(drop=True)
    seeds = [config.SEED + r for r in range(n_reps)]

    rank_mat = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_one_replicate)(s, Xf, yf, weights, codes, features) for s in seeds)
    rank_mat = np.vstack(rank_mat)                     # (n_reps, n_features)
    pd.DataFrame(rank_mat, columns=features).to_parquet(
        os.path.join(config.RESULTS_DIR, f"fs_replicate_ranks{tag}.parquet"))

    out = pd.DataFrame({"feature": features,
                        "mean_rank": rank_mat.mean(axis=0),
                        "topk_freq": (rank_mat <= config.FS_TOPK_STABLE).mean(axis=0),
                        "rank_std": rank_mat.std(axis=0)})
    logger.info("Layer 2: consensus over %d replicates done.", n_reps)
    return out.sort_values("mean_rank").reset_index(drop=True)


# Stage 3a: feature ranking
def run_feature_selection(dev: Optional[DevPool] = None,
                          n_reps: int = config.FS_N_SUBAGG_REPS,
                          n_jobs: int = -1,
                          save: bool = True,
                          tag: str = "") -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Filter and rank the features -> (ranking, selected features by K).

    `tag` is appended to the names of the audit and replicate-rank files.
    """
    if dev is None:
        dev = load_dev_pool()

    survivors = layer1_prefilter(dev.X, dev.y, dev.weights, tag=tag)
    ranking = layer2_consensus(dev.X, dev.y, dev.weights, dev.mol_codes,
                               survivors, n_reps=n_reps, n_jobs=n_jobs, tag=tag)
    ranking = ranking.sort_values(
        ["mean_rank", "topk_freq", "rank_std", "feature"],
        ascending=[True, False, True, True]).reset_index(drop=True)
    ranking.insert(4, "rank", np.arange(1, len(ranking) + 1))

    features_by_k = {str(k): ranking["feature"].head(k).tolist()
                     for k in config.K_GRID if k <= len(ranking)}

    if save:
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        ranking.to_csv(RANKING_CSV, index=False)
        with open(FEATURES_K_JSON, "w") as f:
            json.dump(features_by_k, f, indent=2)
        logger.info("Wrote %s and %s", RANKING_CSV, FEATURES_K_JSON)
    return ranking, features_by_k


def run_selection(n_reps: int = None, n_jobs: int = -1):
    """Stage 3a: rank the features and store the selected features by K."""
    n_reps = config.FS_N_SUBAGG_REPS if n_reps is None else n_reps

    ranking, features_by_k = run_feature_selection(
        n_reps=n_reps, n_jobs=n_jobs, save=True)

    print("\nTop 15 features:")
    print(ranking.head(15).to_string(index=False))
    print(f"\nStored feature lists: K = {sorted(int(k) for k in features_by_k)}")
    print("K is chosen by the next half (`pipeline.py select --half k`), "
          "which writes results/K_final.json.")
    return ranking, features_by_k


# Stage 3b: choice of K
def _compute_one_K(K, feats, dev, classes, strata, mol_codes, df_dev, y) -> pd.DataFrame:
    """Cross-validation score of the six models for one K, per fold.

    The models use their default parameters.
    """
    X = dev.X[feats].reset_index(drop=True)
    rows = []
    for model in config.K_SELECT_PANEL:
        for rep in range(config.N_REPEATS):
            sgkf = StratifiedGroupKFold(n_splits=config.N_SPLITS, shuffle=True,
                                        random_state=config.SEED + rep)
            for fold, (tr, va) in enumerate(sgkf.split(X, strata, dev.groups)):
                w_tr = data.compute_joint_weights(df_dev.iloc[tr])
                Xr, yr, _, _ = weighted_subsample_molecule_level(
                    X.iloc[tr], y.iloc[tr], w_tr, mol_codes.iloc[tr],
                    sample_fraction=config.SUBAGG_FRACTION,
                    random_state=config.SEED + rep)
                est = models.build_estimator(model, None, random_state=config.SEED,
                                             n_features=len(feats))
                est.fit(Xr, yr)
                pred = est.predict(X.iloc[va])
                w_va = data.compute_joint_weights(df_dev.iloc[va])
                rows.append({"K": K, "model": model, "rep": rep, "fold": fold,
                             "macro_mae": _macro_weighted_mae(
                                 y.iloc[va].to_numpy(), pred,
                                 classes.iloc[va].to_numpy(), w_va)})
    return pd.DataFrame(rows)


def _reduce(partial_dir=PARTIAL_DIR, curve_path=None, summary_path=None,
            out_json=None) -> None:
    """Join the partial files and apply the one-standard-error rule."""
    curve_path = curve_path or os.path.join(config.RESULTS_DIR, "K_selection_curve.csv")
    summary_path = summary_path or os.path.join(config.RESULTS_DIR,
                                                "K_selection_summary.csv")
    out_json = out_json or config.K_FINAL_JSON

    parts = sorted(glob.glob(os.path.join(partial_dir, "partial_K*.csv")))
    if not parts:
        raise SystemExit(f"No partials in {partial_dir}; run the array first.")
    det = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    have_K = sorted(det["K"].unique().tolist())
    missing = [k for k in sorted(config.K_GRID) if k not in have_K]
    if missing:
        print(f"WARNING: partials missing for K={missing}; reducing over {have_K} only.")
    det.to_csv(curve_path, index=False)

    # Mean over folds per (K, model, rep); each model is divided by its best
    # score, then the six models are averaged.
    kmr = det.groupby(["K", "model", "rep"])["macro_mae"].mean().reset_index()
    kmr["rel"] = kmr.groupby("model")["macro_mae"].transform(lambda s: s / s.min())
    repmean = (kmr.groupby(["K", "rep"])["rel"].mean().reset_index()
               .rename(columns={"rel": "macro_mae"}))
    summ = repmean.groupby("K")["macro_mae"].agg(["mean", "std", "count"]).reset_index()
    summ["se"] = summ["std"] / np.sqrt(summ["count"])

    best = summ.loc[summ["mean"].idxmin()]
    threshold = best["mean"] + best["se"]
    k_final = int(summ.loc[summ["mean"] <= threshold, "K"].min())
    summ["within_1SE_of_best"] = summ["mean"] <= threshold
    summ.to_csv(summary_path, index=False)

    with open(out_json, "w") as f:
        json.dump({"K_final": k_final, "rule": config.K_SELECT_RULE,
                   "panel": config.K_SELECT_PANEL,
                   "best_K": int(best["K"]), "best_mean": float(best["mean"]),
                   "threshold": float(threshold),
                   "K_evaluated": have_K}, f, indent=2)
    print(summ.to_string(index=False))
    print(f"\nK_final = {k_final} (1-SE; best K={int(best['K'])} "
          f"at {best['mean']:.4f}, threshold {threshold:.4f})")
    print(f"Wrote {out_json}")


def _nocross_arm():
    """Pool, features and output paths of the product-free comparison."""
    feat_json = os.path.join(config.ABLATION_DIR, "FEATURES_K_nocross.json")
    if not os.path.exists(feat_json):
        raise SystemExit(f"{feat_json} missing. Select the product-free features first: "
                         f"python scripts/pipeline.py select --half select --nocross")
    with open(feat_json) as f:
        feat_map = json.load(f)

    X_over = (pd.read_parquet(config.PRECOMPUTE_X_NOCROSS)
              if os.path.exists(config.PRECOMPUTE_X_NOCROSS)
              else data.generate_pool(pd.read_parquet(config.PRECOMPUTE_DF),
                                      include_cross_terms=False))
    reduce_kwargs = dict(
        partial_dir=PARTIAL_DIR_NOCROSS,
        curve_path=os.path.join(config.ABLATION_DIR, "K_selection_curve_nocross.csv"),
        summary_path=os.path.join(config.ABLATION_DIR, "K_selection_summary_nocross.csv"),
        out_json=os.path.join(config.ABLATION_DIR, "K_final_nocross.json"))
    return PARTIAL_DIR_NOCROSS, feat_map, dict(X_override=X_over), reduce_kwargs


def _main_arm():
    """Pool, features and output paths of the models with the products."""
    if not os.path.exists(FEATURES_K_JSON):
        raise SystemExit(f"{FEATURES_K_JSON} missing. Run the selection half first: "
                         f"python scripts/pipeline.py select --half select")
    with open(FEATURES_K_JSON) as f:
        feat_map = json.load(f)
    return PARTIAL_DIR, feat_map, {}, {}


def run_k_selection(k: int = None, k_index: int = None,
                    reduce_only: bool = False, nocross: bool = False) -> None:
    """Score K values on the development pool and choose K.

    `k` or `k_index` scores a single K; `reduce_only` joins the partial files.
    With none of them, every K in `K_GRID` is scored and K is chosen.
    """
    partial_dir, feat_map, pool_kwargs, reduce_kwargs = (
        _nocross_arm() if nocross else _main_arm())

    if reduce_only:
        _reduce(**reduce_kwargs)
        return

    if k is not None:
        Ks = [k]
    elif k_index is not None:
        Ks = [config.K_GRID[k_index]]
    else:
        Ks = list(config.K_GRID)

    dev = load_dev_pool(**pool_kwargs)
    classes = dev.df[config.CLASS_COL].reset_index(drop=True)
    strata = dev.strata.reset_index(drop=True)
    mol_codes = dev.mol_codes.reset_index(drop=True)
    df_dev = dev.df.reset_index(drop=True)
    y = dev.y.reset_index(drop=True)

    os.makedirs(partial_dir, exist_ok=True)
    for K in Ks:
        feats = feat_map.get(str(K))
        if feats is None:
            print(f"K={K}: no stored feature list, skipped.")
            continue
        df = _compute_one_K(K, feats, dev, classes, strata, mol_codes, df_dev, y)
        out = os.path.join(partial_dir, f"partial_K{K}.csv")
        df.to_csv(out, index=False)
        print(f"K={K}: done -> {out}")

    if k is None and k_index is None:
        _reduce(**reduce_kwargs)
