"""The random, cold and cluster splits, the development pool and the checks.

    random   data points drawn at random; a molecule can be in both sets
    cold     test set: data points below 273.15 K of molecules that also have
             data at or above 273.15 K; training set: all data points at or
             above 273.15 K
    cluster  whole Butina clusters form the test set; a test cluster with a
             molecule above the Tanimoto threshold to a training molecule is
             moved to the training set

The development pool holds the data points in the training set of all three
splits. Writes the split manifest (row positions) to `config.SPLIT_MANIFEST`
and `results/split_report.csv`, `cluster_purity.csv`, `dev_pool_audit.csv`.
`run_sanity_checks` is the check of stage 1; `run_leakage_check` is the check
of stage 2 and returns nonzero if a check fails.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from viscoatlas import config
from viscoatlas import data
from viscoatlas import setup_logging
from viscoatlas.data import is_cold

logger = logging.getLogger(__name__)


@dataclass
class Split:
    """One split: row positions of the training and test sets in the data."""
    regime: str
    seed: int
    dev_idx: np.ndarray
    holdout_idx: np.ndarray
    info: Dict = field(default_factory=dict)


@dataclass
class DevPool:
    """The development pool with what the cross-validation needs."""
    X: pd.DataFrame          # feature matrix
    y: pd.Series             # target, ln eta
    df: pd.DataFrame         # metadata: class, temp_bin, T_K, SMILES_Canon, ...
    groups: np.ndarray       # Butina cluster id per data point
    strata: pd.Series        # temp_bin and class; rare cells -> "__RARE__"
    weights: np.ndarray      # joint inverse-frequency weights
    mol_codes: pd.Series     # integer code of the canonical SMILES (molecule)


# Butina clusters
def build_groups(df: pd.DataFrame) -> pd.Series:
    """Butina cluster id per data point; writes results/cluster_purity.csv.

    Purity is the fraction of the data points of a cluster in its modal class.
    """
    ids = data.cluster_ids_for_rows(df[config.CANON_COL],
                                    threshold=config.TANIMOTO_THRESHOLD)
    groups = pd.Series(ids, index=df.index, name="cluster_id")
    logger.info("Butina: %d clusters from %d molecules (%d rows).",
                groups.nunique(), df[config.CANON_COL].nunique(), len(df))

    tmp = pd.DataFrame({"cluster": groups.to_numpy(),
                        "cls": df[config.CLASS_COL].to_numpy()})
    per = tmp.groupby("cluster")["cls"].agg(
        modal_class=lambda s: s.mode().iloc[0],
        n_rows="size",
        purity=lambda s: (s == s.mode().iloc[0]).mean())
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    per.to_csv(os.path.join(config.RESULTS_DIR, "cluster_purity.csv"))
    n_impure = int((per["purity"] < 1.0).sum())
    logger.info("Cluster class purity: mean=%.4f min=%.4f | %d/%d clusters impure "
                "(-> results/cluster_purity.csv)",
                per["purity"].mean(), per["purity"].min(), n_impure, len(per))
    return groups


# The three splits
def split_random(df: pd.DataFrame, seed: int = config.SEED,
                 holdout_fraction: float = config.HOLDOUT_FRACTION) -> Split:
    """Random split of the data points; a molecule can be in both sets."""
    rng = np.random.RandomState(seed)
    n = len(df)
    n_ho = max(1, int(round(holdout_fraction * n)))
    perm = rng.permutation(n)
    holdout_idx = np.sort(perm[:n_ho])
    dev_idx = np.sort(perm[n_ho:])
    info = {"n_dev_rows": len(dev_idx), "n_holdout_rows": len(holdout_idx),
            "note": "row-level random; molecules may appear on both sides"}
    logger.info("[random] training=%d test=%d rows", len(dev_idx), len(holdout_idx))
    return Split("random", seed, dev_idx, holdout_idx, info)


def split_cold_temperature(df: pd.DataFrame, seed: int = config.SEED) -> Split:
    """Cold split at `config.COLD_CUTOFF_K` (273.15 K).

    Training set: every data point at or above 273.15 K. Test set: the data
    points below 273.15 K of molecules that also have data at or above
    273.15 K. Molecules with data only below 273.15 K are in neither set.
    """
    T = df[config.T_COL].to_numpy()
    canon = df[config.CANON_COL].to_numpy()
    cold = is_cold(T)

    warm_mols = set(canon[~cold])
    holdout_mask = cold & np.array([m in warm_mols for m in canon])

    holdout_idx = np.where(holdout_mask)[0]
    dev_idx = np.where(~cold)[0]

    dev_mols = set(canon[dev_idx])
    ho_mols = set(canon[holdout_idx])
    assert ho_mols.issubset(dev_mols), "the cold test set has molecules without training rows"
    assert bool(np.all(cold[holdout_idx])), "the cold test set contains warm rows"
    assert not bool(np.any(cold[dev_idx])), "the cold training set contains cold rows"

    excluded = cold & ~holdout_mask
    info = {"n_dev_rows": len(dev_idx), "n_holdout_rows": len(holdout_idx),
            "n_dev_molecules": len(dev_mols),
            "n_holdout_molecules": len(ho_mols),
            "n_excluded_unanchored_rows": int(excluded.sum()),
            "n_excluded_unanchored_molecules": len(set(canon[excluded])),
            "cold_cutoff_K": config.COLD_CUTOFF_K,
            "note": "strictly cold-blind: dev = warm rows only; unanchored "
                    "all-cold molecules excluded from this regime"}
    logger.info("[cold] training=%d warm rows, test=%d rows (%d molecules, all "
                "in the training set); %d cold rows of molecules without warm "
                "rows excluded",
                len(dev_idx), len(holdout_idx), len(ho_mols), int(excluded.sum()))
    return Split("cold", seed, dev_idx, holdout_idx, info)


def _enforce_tanimoto_bound(df: pd.DataFrame, groups: pd.Series,
                            ho_clusters: List[int],
                            threshold: float = config.TANIMOTO_THRESHOLD):
    """Move test clusters to the training set until no test molecule has a
    Tanimoto similarity above `threshold` to a training molecule.

    Repeats until no such molecule is left. Returns (kept, dropped) clusters.
    """
    canon = df[config.CANON_COL].to_numpy()
    group_vals = groups.to_numpy()
    kept, dropped = set(ho_clusters), []

    while True:
        mask = np.isin(group_vals, list(kept))
        ho_mols = sorted(set(canon[mask]))
        dev_mols = sorted(set(canon[~mask]))
        sims = data.max_tanimoto_to_reference(ho_mols, dev_mols)
        over = [m for m, s in zip(ho_mols, sims)
                if np.isfinite(s) and s > threshold]
        if not over:
            return sorted(kept), dropped

        drop = {int(group_vals[np.where(canon == m)[0][0]]) for m in over}
        logger.info("[whole_cluster] Tanimoto bound %.2f: %d molecule(s) above it; "
                    "moving cluster(s) %s to the training set.",
                    threshold, len(over), sorted(drop))
        dropped += sorted(drop)
        kept -= drop


def split_whole_cluster(df: pd.DataFrame, groups: pd.Series, seed: int = config.SEED,
                        frac: float = config.WC_ROW_FRACTION,
                        overshoot: float = config.WC_OVERSHOOT) -> Split:
    """Cluster split: whole Butina clusters form the test set, by class.

    Per chemical class, clusters are added in a seeded random order until
    about `frac` of the data points of the class are withheld; a cluster that
    would push the class past frac * overshoot is skipped.
    """
    group_vals = groups.to_numpy()
    class_col = df[config.CLASS_COL].to_numpy()
    rng = np.random.RandomState(seed)

    cluster_rows: Dict[int, List[int]] = {}
    cluster_classes: Dict[int, List] = {}
    for pos in range(len(df)):
        cid = group_vals[pos]
        cluster_rows.setdefault(cid, []).append(pos)
        cluster_classes.setdefault(cid, []).append(class_col[pos])
    cluster_major = {c: pd.Series(v).mode().iloc[0] for c, v in cluster_classes.items()}

    ho_clusters: List[int] = []
    for cls in config.CLASS_ORDER:
        cids = [c for c, mc in cluster_major.items() if mc == cls]
        if not cids:
            continue
        budget = frac * int((class_col == cls).sum())
        taken, picked = 0, []
        for cid in rng.permutation(cids):
            r = len(cluster_rows[cid])
            if taken + r <= budget * overshoot:
                picked.append(cid)
                taken += r
            if taken >= budget:
                break
        if not picked:
            picked = [min(cids, key=lambda x: len(cluster_rows[x]))]
        ho_clusters += picked

    if config.WC_ENFORCE_TANIMOTO_BOUND:
        ho_clusters, dropped_sim = _enforce_tanimoto_bound(df, groups, ho_clusters)
    else:
        dropped_sim = []

    ho_rows = [r for c in ho_clusters for r in cluster_rows[c]]
    holdout_idx = np.array(sorted(ho_rows), dtype=int)
    dev_idx = np.array(sorted(set(range(len(df))) - set(ho_rows)), dtype=int)

    dev_mols = set(df[config.CANON_COL].to_numpy()[dev_idx])
    ho_mols = set(df[config.CANON_COL].to_numpy()[holdout_idx])
    overlap = dev_mols & ho_mols
    assert not overlap, f"whole-cluster leakage: {len(overlap)} molecules on both sides"

    max_sim = data.max_tanimoto_to_reference(sorted(ho_mols), sorted(dev_mols))
    median_dist = float(np.nanmedian(1.0 - max_sim)) if len(max_sim) else float("nan")
    max_cross_sim = float(np.nanmax(max_sim)) if len(max_sim) else float("nan")
    if config.WC_ENFORCE_TANIMOTO_BOUND:
        assert max_cross_sim <= config.TANIMOTO_THRESHOLD + 1e-9, (
            f"test-to-training Tanimoto {max_cross_sim:.4f} exceeds "
            f"{config.TANIMOTO_THRESHOLD}")

    n_cold_ho = int(is_cold(df[config.T_COL].to_numpy()[holdout_idx]).sum())
    if n_cold_ho < config.WC_MIN_COLD_ROWS:
        logger.warning("[whole_cluster] seed=%d: the test set has %d cold rows "
                       "(< WC_MIN_COLD_ROWS=%d, advisory only).",
                       seed, n_cold_ho, config.WC_MIN_COLD_ROWS)

    info = {
        "seed_used": seed,
        "n_clusters_total": len(cluster_rows),
        "n_holdout_clusters": len(ho_clusters),
        "n_dev_rows": len(dev_idx), "n_holdout_rows": len(holdout_idx),
        "n_dev_molecules": len(dev_mols), "n_holdout_molecules": len(ho_mols),
        "n_holdout_cold_rows": n_cold_ho,
        "median_holdout_to_dev_tanimoto_distance": round(median_dist, 4),
        "max_holdout_to_dev_tanimoto": round(max_cross_sim, 4),
        "tanimoto_bound_enforced": bool(config.WC_ENFORCE_TANIMOTO_BOUND),
        "tanimoto_bound": config.TANIMOTO_THRESHOLD,
        "n_clusters_dropped_for_similarity": len(dropped_sim),
        "clusters_dropped_for_similarity": dropped_sim,
        "row_fraction": round(len(holdout_idx) / len(df), 4),
        "row_budget_frac": frac,
    }
    logger.info("[whole_cluster] seed=%d | training=%d/test=%d rows | %d/%d molecules | "
                "%d/%d clusters | cold-corner rows=%d | median NN distance=%.3f | "
                "max NN similarity=%.4f (%d cluster(s) moved to the training set "
                "for the bound)",
                seed, len(dev_idx), len(holdout_idx), len(dev_mols), len(ho_mols),
                len(ho_clusters), len(cluster_rows), n_cold_ho, median_dist,
                max_cross_sim, len(dropped_sim))
    return Split("whole_cluster", seed, dev_idx, holdout_idx, info)


def make_all_splits(df: pd.DataFrame, groups: pd.Series,
                    seed: int = config.SEED) -> Dict[str, Split]:
    """The random, cold and cluster splits, by name."""
    return {
        "random":        split_random(df, seed),
        "cold":          split_cold_temperature(df, seed),
        "whole_cluster": split_whole_cluster(df, groups, seed),
    }


# The split manifest
def save_manifest(splits: Dict[str, Split], groups: pd.Series,
                  path: str = config.SPLIT_MANIFEST) -> None:
    """Write the manifest: row positions per split, cluster ids, run config."""
    payload = {
        "fingerprint": {"radius": config.MORGAN_RADIUS, "nbits": config.MORGAN_NBITS,
                        "tanimoto_threshold": config.TANIMOTO_THRESHOLD},
        "holdout_fraction": config.HOLDOUT_FRACTION,
        "cluster_ids": groups.tolist(),
        "regimes": {
            name: {"seed": sp.seed,
                   "dev_idx": sp.dev_idx.tolist(),
                   "holdout_idx": sp.holdout_idx.tolist(),
                   "info": sp.info}
            for name, sp in splits.items()
        },
        **config.RUN_CONFIG.to_dict(),
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, path)

    _write_split_report(splits)
    logger.info("Wrote split manifest -> %s", path)


def _write_split_report(splits: Dict[str, Split]) -> None:
    """Write results/split_report.csv: data points, molecules and data points
    below 273.15 K per split, set and class."""
    if not os.path.exists(config.PRECOMPUTE_DF):
        logger.warning("Precompute cache absent; skipped split_report.csv "
                       "(rerun stage 2 after stage 1 to generate it).")
        return
    df_full = pd.read_parquet(config.PRECOMPUTE_DF)
    rows = []
    for name, sp in splits.items():
        for part, idx in (("dev", sp.dev_idx), ("holdout", sp.holdout_idx)):
            sub = df_full.iloc[idx]
            for cls, g in sub.groupby(config.CLASS_COL):
                rows.append({"split": name, "partition": part, "class": cls,
                             "n_rows": len(g),
                             "n_molecules": g[config.CANON_COL].nunique(),
                             "n_cold_rows": int(is_cold(g[config.T_COL]).sum())})
    path = os.path.join(config.RESULTS_DIR, "split_report.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("Wrote per-split report -> %s", path)


def load_manifest(path: str = config.SPLIT_MANIFEST) -> dict:
    """Read the split manifest."""
    with open(path) as f:
        return json.load(f)


# The development pool
def _dev_mask_from_manifest(n_rows: int, manifest: dict) -> np.ndarray:
    """True for data points outside the test sets of all three splits."""
    holdout = np.zeros(n_rows, dtype=bool)
    for regime in config.SPLIT_REGIMES:
        idx = manifest["regimes"][regime]["holdout_idx"]
        holdout[np.asarray(idx, dtype=int)] = True
    return ~holdout


def load_dev_pool(X_override: "pd.DataFrame | None" = None) -> DevPool:
    """Build the development pool from the precompute cache and the manifest.

    The pool holds the data points outside the test sets of all three splits
    and at or above 273.15 K.

    `X_override` replaces the feature matrix; it has the same data points in
    the same order as the cleaned data.
    """
    X_full = X_override if X_override is not None else pd.read_parquet(config.PRECOMPUTE_X)
    df_full = pd.read_parquet(config.PRECOMPUTE_DF)
    y_full = pd.read_parquet(config.PRECOMPUTE_Y).iloc[:, 0]
    manifest = load_manifest()
    assert len(X_full) == len(df_full), "X_override length must match the cleaned df"

    groups_all = np.asarray(manifest["cluster_ids"], dtype=int)
    assert len(groups_all) == len(df_full), "manifest cluster_ids out of sync with cache"

    mask = _dev_mask_from_manifest(len(df_full), manifest)
    mask &= ~is_cold(df_full[config.T_COL])
    dev_idx = np.where(mask)[0]

    X = X_full.iloc[dev_idx].copy()
    y = y_full.iloc[dev_idx].copy()
    df = df_full.iloc[dev_idx].copy()
    groups = groups_all[dev_idx]

    strata_raw = df["temp_bin"].astype(str) + "__" + df[config.CLASS_COL].astype(str)
    counts = strata_raw.value_counts()
    rare = counts[counts < config.MIN_CELL_POP_COVERAGE].index
    strata = strata_raw.where(~strata_raw.isin(rare), "__RARE__")

    weights = data.compute_joint_weights(df)
    mol_codes = pd.Series(
        df[config.CANON_COL].astype("category").cat.codes.to_numpy(),
        index=X.index, name="mol_code")

    assert int(is_cold(df[config.T_COL].to_numpy()).sum()) == 0, \
        "cold row in the development pool"

    n_excluded = int((~mask).sum())
    logger.info("Development pool: %d rows (%d excluded as %s test rows or cold) | "
                "%d molecules | %d clusters | cold-free.",
                len(dev_idx), n_excluded, " + ".join(config.SPLIT_REGIMES),
                df[config.CANON_COL].nunique(), len(np.unique(groups)))

    _write_pool_audit(df_full, mask, manifest)
    return DevPool(X=X, y=y, df=df, groups=groups, strata=strata,
                   weights=weights, mol_codes=mol_codes)


def _write_pool_audit(df_full: pd.DataFrame, mask: np.ndarray, manifest: dict) -> None:
    """Write results/dev_pool_audit.csv: pool membership and test-set flags."""
    audit = df_full[[config.CANON_COL, config.CLASS_COL, config.T_COL, "temp_bin"]].copy()
    audit["in_fs_hpo_pool"] = mask
    for regime in config.SPLIT_REGIMES:
        idx = np.asarray(manifest["regimes"][regime]["holdout_idx"], dtype=int)
        col = np.zeros(len(df_full), dtype=bool)
        col[idx] = True
        audit[f"holdout_{regime}"] = col
    audit.to_csv(os.path.join(config.RESULTS_DIR, "dev_pool_audit.csv"),
                 index=True)


# Stage 2
def build_and_freeze() -> None:
    """Build the three splits and write the split manifest."""
    if os.path.exists(config.PRECOMPUTE_DF):
        df = pd.read_parquet(config.PRECOMPUTE_DF)
        logger.info("Loaded cleaned df from the precompute cache (%d rows).", len(df))
    else:
        logger.info("No precompute cache; cleaning from CSV.")
        df = data.load_and_clean()

    groups = build_groups(df)
    all_splits = make_all_splits(df, groups)
    save_manifest(all_splits, groups)

    logger.info("=" * 60)
    logger.info("SPLIT SUMMARY (seed=%d)", config.SEED)
    for name, sp in all_splits.items():
        logger.info("  %-14s | training=%-5d test=%-4d | %s",
                    name, len(sp.dev_idx), len(sp.holdout_idx),
                    json.dumps({k: v for k, v in sp.info.items() if k != "note"}))
    logger.info("=" * 60)


# Stage 1 checks
log = logging.getLogger("sanity")


def _load_clean_df() -> pd.DataFrame:
    """Cleaned data, from the precompute cache if it exists."""
    if os.path.exists(config.PRECOMPUTE_DF):
        df = pd.read_parquet(config.PRECOMPUTE_DF)
        log.info("Loaded cleaned df from the precompute cache (%d rows).", len(df))
    else:
        log.info("No precompute cache; cleaning from CSV for the sanity pass.")
        df = data.load_and_clean()
    df = df.copy()
    df[config.CLASS_COL] = df[config.CLASS_COL].astype(str).str.strip().str.lower()
    return df


def check_class_coverage(df: pd.DataFrame) -> bool:
    """False if the data has a class outside `config.CLASS_ORDER`."""
    present = sorted(set(df[config.CLASS_COL]))
    expected = list(config.CLASS_ORDER)
    unknown = sorted(set(present) - set(expected))
    missing = [c for c in expected if c not in present]

    log.info("[1] Chemical-class coverage")
    log.info("    classes in data       : %s", present)
    log.info("    classes in CLASS_ORDER: %s", expected)
    counts = df[config.CLASS_COL].value_counts()
    for c in expected:
        log.info("      %-14s %5d rows  %4d molecules", c, int(counts.get(c, 0)),
                 df.loc[df[config.CLASS_COL] == c, config.CANON_COL].nunique())
    if missing:
        log.warning("    classes in CLASS_ORDER with NO rows: %s", missing)
    if unknown:
        log.error("    HARD FAIL: data has classes outside CLASS_ORDER: %s", unknown)
        log.error("    -> fix the labels in MASTER_DATA.csv or extend config.CLASS_ORDER.")
        return False
    log.info("    OK: every populated class resolves to CLASS_ORDER.")
    return True


def check_feature_lists() -> bool:
    """False if a selected feature of `K_FINAL` is not in the feature pool."""
    log.info("[2] Selected features vs the feature pool")
    if not os.path.exists(config.PRECOMPUTE_X):
        log.info("    feature cache absent; skipping (rerun after `pipeline.py prepare`).")
        return True
    cols = set(pd.read_parquet(config.PRECOMPUTE_X).columns)
    ok = True
    for k, feats in config.FEATURES_BY_K.items():
        missing = [f for f in feats if f not in cols]
        tag = "OK" if not missing else f"MISSING {len(missing)}"
        log.info("    K=%-3d %s%s", k, tag, "" if not missing else f"  e.g. {missing[:3]}")
        if k == config.K_FINAL and missing:
            ok = False
    if not ok:
        log.error("    HARD FAIL: K_FINAL=%d features absent from the pool.", config.K_FINAL)
        log.error("    -> feature names changed; rebuild the cache or repeat stage 3.")
    return ok


def check_splits(df: pd.DataFrame) -> None:
    """Log the test-set sizes and the size of the development pool."""
    log.info("[3] Test sets and the development pool")
    groups = build_groups(df)
    n_rows, n_mols, n_clusters = len(df), df[config.CANON_COL].nunique(), groups.nunique()

    cold = split_cold_temperature(df)
    canonical = split_whole_cluster(df, groups, seed=config.SEED)
    rand = split_random(df)

    excluded = (set(cold.holdout_idx.tolist())
                | set(canonical.holdout_idx.tolist())
                | set(rand.holdout_idx.tolist())
                | set(np.where(is_cold(df[config.T_COL].to_numpy()))[0].tolist()))
    dev_idx = np.array(sorted(set(range(n_rows)) - excluded), dtype=int)
    dev_df = df.iloc[dev_idx]
    dev_mols = dev_df[config.CANON_COL].nunique()
    dev_clusters = groups.iloc[dev_idx].nunique()

    log.info("    random test rows        : %d", len(rand.holdout_idx))
    log.info("    cold test rows          : %d", len(cold.holdout_idx))
    log.info("    whole_cluster test rows : %d (%d molecules, %d clusters, "
             "%d in the cold corner)",
             len(canonical.holdout_idx), canonical.info["n_holdout_molecules"],
             canonical.info["n_holdout_clusters"], canonical.info["n_holdout_cold_rows"])
    log.info("    -> development pool: %d/%d rows | %d/%d molecules | %d/%d clusters "
             "| cold-free by construction",
             len(dev_idx), n_rows, dev_mols, n_mols, dev_clusters, n_clusters)

    if dev_mols < config.MIN_DEV_MOLECULE_FRACTION * n_mols:
        log.warning("    THIN POOL: the development pool keeps %.0f%% of molecules "
                    "(< %.0f%%).",
                    100 * dev_mols / n_mols, 100 * config.MIN_DEV_MOLECULE_FRACTION)
    if dev_clusters < config.MIN_DEV_CLUSTERS_FACTOR * config.N_SPLITS:
        log.warning("    FEW CLUSTERS: %d clusters in the development pool; %d-fold "
                    "grouped cross-validation may be unstable.",
                    dev_clusters, config.N_SPLITS)
    dev_class_counts = dev_df[config.CLASS_COL].value_counts()
    for c in config.CLASS_ORDER:
        n = int(dev_class_counts.get(c, 0))
        if 0 < n < config.MIN_CELL_POP_COVERAGE:
            log.warning("    SPARSE CLASS in the development pool: %s has only %d rows.",
                        c, n)
        elif n == 0 and c in set(df[config.CLASS_COL]):
            log.warning("    CLASS REMOVED from the development pool by the test sets: %s.",
                        c)


def check_temperature_boundary(df: pd.DataFrame) -> None:
    """Log the data points at and around 273.15 K; at 273.15 K is not cold."""
    log.info("[4] Temperature boundary (cutoff = %.2f K)", config.COLD_CUTOFF_K)
    T = df[config.T_COL].to_numpy(dtype=float)
    at_cutoff = int(np.sum(np.isclose(T, config.COLD_CUTOFF_K)))
    just_below = int(np.sum((T >= config.COLD_CUTOFF_K - 5) & (T < config.COLD_CUTOFF_K)))
    just_above = int(np.sum((T >= config.COLD_CUTOFF_K) & (T < config.COLD_CUTOFF_K + 5)))
    cold = int(np.sum(is_cold(T)))
    log.info("    rows exactly at 273.15 K (-> counted WARM): %d", at_cutoff)
    log.info("    rows in [268.15, 273.15) cold side        : %d", just_below)
    log.info("    rows in [273.15, 278.15) warm side        : %d", just_above)
    log.info("    total cold rows (T < cutoff)              : %d / %d (%.1f%%)",
             cold, len(T), 100 * cold / max(len(T), 1))

    cold_df = df[is_cold(df[config.T_COL])]
    if not cold_df.empty:
        log.info("    cold rows / unique molecules per class:")
        for c in config.CLASS_ORDER:
            cc = cold_df[cold_df[config.CLASS_COL] == c]
            log.info("      %-14s %4d rows  %3d molecules",
                     c, len(cc), cc[config.CANON_COL].nunique())


def run_sanity_checks() -> int:
    """Run the checks of stage 1; returns 1 if a check fails, else 0."""
    setup_logging()
    log.info("=" * 70)
    log.info("PRE-FLIGHT SANITY CHECK")
    log.info("=" * 70)

    df = _load_clean_df()
    hard_ok = check_class_coverage(df)
    hard_ok &= check_feature_lists()
    check_splits(df)
    check_temperature_boundary(df)

    log.info("=" * 70)
    if hard_ok:
        log.info("RESULT: no hard failures. Review any WARNINGs above before "
                 "committing compute.")
        return 0
    log.error("RESULT: HARD FAIL(S) above. Fix before running any later stage.")
    return 1


# Stage 2 check
def run_leakage_check() -> int:
    """Check the manifest: test and training data are separate in each split
    and the development pool holds no test data point.

    Returns 1 if a check fails, else 0.
    """
    df = pd.read_parquet(config.PRECOMPUTE_DF)
    canon = df[config.CANON_COL].to_numpy()
    T = df[config.T_COL].to_numpy()
    mf = load_manifest()
    clusters = np.asarray(mf["cluster_ids"], dtype=int)
    n = len(df)

    wc_test = np.asarray(mf["regimes"]["whole_cluster"]["holdout_idx"], dtype=int)
    wc_dev = np.asarray(mf["regimes"]["whole_cluster"]["dev_idx"], dtype=int)
    cold_test = np.asarray(mf["regimes"]["cold"]["holdout_idx"], dtype=int)
    rand_test = np.asarray(mf["regimes"]["random"]["holdout_idx"], dtype=int)

    fails = []

    def check(cond, msg):
        print(("  OK  " if cond else " FAIL ") + msg)
        if not cond:
            fails.append(msg)

    print("[1] whole_cluster test set vs its training set")
    tm, dm = set(canon[wc_test]), set(canon[wc_dev])
    tc, dc = set(clusters[wc_test]), set(clusters[wc_dev])
    check(len(tm & dm) == 0, f"molecule-disjoint (overlap={len(tm & dm)})")
    check(len(tc & dc) == 0, f"cluster-disjoint (overlap={len(tc & dc)})")
    check(len(set(wc_test) & set(wc_dev)) == 0, "row-disjoint")

    sims = data.max_tanimoto_to_reference(sorted(tm), sorted(dm))
    mx = float(np.nanmax(sims)) if len(sims) else float("nan")
    if config.WC_ENFORCE_TANIMOTO_BOUND:
        check(mx <= config.TANIMOTO_THRESHOLD + 1e-9,
              f"max test-to-training Tanimoto {mx:.4f} <= {config.TANIMOTO_THRESHOLD}")
    else:
        print(f"  INFO  max test-to-training Tanimoto {mx:.4f} "
              f"(bound not enforced; WC_ENFORCE_TANIMOTO_BOUND=False)")

    print("[2] cold test set vs its training set")
    cold_dev = np.asarray(mf["regimes"]["cold"]["dev_idx"], dtype=int)
    check(bool(np.all(is_cold(T[cold_test]))), "every cold row is cold (T < cutoff)")
    check(set(canon[cold_test]).issubset(set(canon[cold_dev])),
          "every molecule of the cold test set has warm rows in the training set")
    check(not bool(np.any(is_cold(T[cold_dev]))), "the cold training set is cold-free")
    check(len(np.intersect1d(cold_dev, cold_test)) == 0, "row-disjoint")
    excl = np.setdiff1d(np.arange(n), np.union1d(cold_dev, cold_test))
    check(bool(np.all(is_cold(T[excl]))),
          f"rows outside the cold split are all cold rows of molecules without "
          f"warm rows ({len(excl)} rows)")

    print("[3] development pool vs the three test sets")
    isolated = np.union1d(np.union1d(wc_test, cold_test), rand_test)
    pool = np.setdiff1d(np.arange(n), isolated)
    pool = pool[~is_cold(T[pool])]
    check(len(set(pool) & set(wc_test)) == 0, "no whole_cluster-test ROW in the pool")
    check(len(set(pool) & set(cold_test)) == 0, "no cold-test ROW in the pool")
    check(len(set(pool) & set(rand_test)) == 0, "no random-test ROW in the pool")
    check(len(set(canon[pool]) & set(canon[wc_test])) == 0,
          "no whole_cluster-test MOLECULE in the pool")
    check(int(is_cold(T[pool]).sum()) == 0, "no sub-cutoff ROW in the pool")
    print(f"    -> development pool: {len(pool)}/{n} rows | "
          f"{pd.Series(canon[pool]).nunique()} molecules | "
          f"{pd.Series(clusters[pool]).nunique()} clusters | cold-free")

    print("[4] load_dev_pool() vs the intended pool")
    actual = load_dev_pool()
    actual_mols = set(actual.df[config.CANON_COL].to_numpy())
    check(set(actual.X.index) == {int(i) for i in pool},
          "actual pool ROW INDICES match intended exactly")
    check(actual_mols == set(canon[pool]),
          f"actual pool molecules match intended "
          f"({len(actual_mols)} vs {len(set(canon[pool]))})")
    check(len(actual_mols & set(canon[wc_test])) == 0,
          "no whole_cluster-test molecule in the actual pool")
    check(len(actual.X) == len(pool),
          f"actual pool row count matches intended ({len(actual.X)} vs {len(pool)})")

    print("\nRESULT:", "ALL CHECKS PASSED, no leakage." if not fails
          else f"{len(fails)} FAILURE(S). DO NOT RUN until fixed.")
    return 1 if fails else 0
