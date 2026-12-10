"""External evaluation: the saved models predict the hydrocarbons of the
dataset of Chew et al. (J. Cheminf. 2024, 16, 31). Nothing is fitted.

The saved models of the three splits predict every external data point. The
paper reports three subsets, each with the models of one split:

    shared molecules   molecules of the internal dataset, without the data
                       points within 1.0 K of an internal data point of the
                       same molecule (near-duplicates); random-split models
    cold subset        data points below 273.15 K; cold-split models
    unseen molecules   molecules that are not in the internal dataset;
                       cluster-split models

The cold subset and the unseen molecules hold only molecules of the five
chemical classes with a carbon number inside the range of the internal
dataset.

Needs the models saved by `pipeline.py evaluate --save-models`. Writes
results/external/residuals_external.parquet, one row per data point, model and
split, and results/external/metrics_external.csv.

Usage
-----
    python scripts/external_chew.py --external data/chew2024-dataset.csv
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from viscoatlas import config, data

logger = logging.getLogger("external_chew")

# Column names of the external file.
EXT_SMILES = "CANON_SMILES"
EXT_T = "Temperature (K)"
EXT_VISC = "Viscosity (cP)"        # 1 cP = 1 mPa·s
EXT_NAME = "Name"

DUP_TOL_K = 1.0                    # K; near-duplicate tolerance in T
OUT_DIR = os.path.join(config.RESULTS_DIR, "external")
MODELS_DIR = os.path.join(config.RESULTS_DIR, "models")

# Subset -> split of the models that score it (`matched`).
MATCHED_SPLIT = {
    "seen": "random",
    "seen_no_dup": "random",
    "cold": "cold",
    "unseen_in_domain": "whole_cluster",
}

# The five chemical classes of the internal dataset; with the carbon number
# range, they define `in_domain`.
IN_DOMAIN_CLASSES = ("alkane", "alkene", "cycloalkane", "cycloalkene",
                     "aromatic")


def hydrocarbon_only(frame: pd.DataFrame, smiles_col: str) -> pd.DataFrame:
    """Data points whose molecule has only carbon and hydrogen atoms."""
    from rdkit import Chem

    keep = []
    for smi in frame[smiles_col]:
        mol = Chem.MolFromSmiles(str(smi))
        keep.append(mol is not None and
                    all(a.GetAtomicNum() in (1, 6) for a in mol.GetAtoms()))
    return frame[np.asarray(keep)].copy()


def inchikeys(canon_smiles) -> pd.Series:
    """InChIKey per canonical SMILES; molecules are matched by InChIKey."""
    from rdkit import Chem

    out = []
    for smi in canon_smiles:
        mol = Chem.MolFromSmiles(str(smi))
        out.append(Chem.MolToInchiKey(mol) if mol is not None else None)
    return pd.Series(out, index=getattr(canon_smiles, "index", None)
                     if isinstance(canon_smiles, pd.Series) else None)


def classify(canon_smiles) -> pd.Series:
    """Chemical class by ring and bond content.

    Aromatic takes precedence over other unsaturation, and a ring over a
    triple bond. A molecule without a ring and with a triple bond is labeled
    "alkyne", a class outside the five.
    """
    from rdkit import Chem

    labels = []
    for smi in canon_smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            labels.append(None)
            continue
        aromatic = any(a.GetIsAromatic() for a in mol.GetAtoms())
        ring = mol.GetRingInfo().NumRings() > 0
        double = any(b.GetBondType() == Chem.BondType.DOUBLE and
                     not b.GetIsAromatic() for b in mol.GetBonds())
        triple = any(b.GetBondType() == Chem.BondType.TRIPLE
                     for b in mol.GetBonds())
        if aromatic:
            labels.append("aromatic")
        elif ring and double:
            labels.append("cycloalkene")
        elif ring:
            labels.append("cycloalkane")
        elif triple:
            labels.append("alkyne")
        elif double:
            labels.append("alkene")
        else:
            labels.append("alkane")
    return pd.Series(labels, index=getattr(canon_smiles, "index", None))


def load_external(path: str) -> pd.DataFrame:
    """Read the external file; keep the hydrocarbons and the columns used."""
    raw = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    missing = [c for c in (EXT_SMILES, EXT_T, EXT_VISC) if c not in raw.columns]
    if missing:
        raise ValueError(f"external file missing columns: {missing}")

    n_all, n_mol_all = len(raw), raw[EXT_SMILES].nunique()
    hc = hydrocarbon_only(raw, EXT_SMILES)
    hc = hc.dropna(subset=[EXT_T, EXT_VISC])
    hc = hc[(hc[EXT_T] > 0) & (hc[EXT_VISC] > 0)].copy()

    ext = pd.DataFrame({
        config.T_COL: hc[EXT_T].astype(float).to_numpy(),
        config.TARGET_COLUMN: hc[EXT_VISC].astype(float).to_numpy(),
        "source_name": hc[EXT_NAME].to_numpy() if EXT_NAME in hc else "",
    })
    ext[config.CANON_COL] = data.canonicalize_series(hc[EXT_SMILES]).to_numpy()
    ext = ext[ext[config.CANON_COL].notna()].reset_index(drop=True)
    ext[config.CLASS_COL] = classify(ext[config.CANON_COL])
    ext["temp_bin"] = data.assign_temperature_bins(ext[config.T_COL])

    logger.info("external file: %d rows / %d molecules", n_all, n_mol_all)
    logger.info("hydrocarbon subset: %d rows / %d molecules, %.0f-%.0f K, "
                "%d rows below %.2f K", len(ext), ext[config.CANON_COL].nunique(),
                ext[config.T_COL].min(), ext[config.T_COL].max(),
                int((ext[config.T_COL] < config.COLD_CUTOFF_K).sum()),
                config.COLD_CUTOFF_K)
    return ext


def carbon_counts(canon_smiles) -> pd.Series:
    """Number of carbon atoms per canonical SMILES."""
    from rdkit import Chem

    out = []
    for smi in canon_smiles:
        mol = Chem.MolFromSmiles(str(smi))
        out.append(sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms())
                   if mol is not None else np.nan)
    return pd.Series(out, index=getattr(canon_smiles, "index", None)
                     if isinstance(canon_smiles, pd.Series) else None)


def annotate_overlap(ext: pd.DataFrame, internal: pd.DataFrame) -> pd.DataFrame:
    """Add `seen`, `near_duplicate` and `in_domain`.

    `seen`: the molecule is in the internal dataset (same InChIKey).
    `near_duplicate`: the data point is within `DUP_TOL_K` (1.0 K) of an
    internal data point of the same molecule.
    `in_domain`: a carbon number inside the range of the internal dataset and
    one of the five chemical classes.
    """
    ext = ext.copy()
    ext["inchikey"] = inchikeys(ext[config.CANON_COL]).to_numpy()
    int_keys = inchikeys(pd.Series(sorted(internal[config.CANON_COL].unique())))
    int_key_set = set(int_keys.dropna())
    ext["seen"] = ext["inchikey"].isin(int_key_set)

    # Internal temperatures (K) per InChIKey.
    internal = internal.copy()
    internal["inchikey"] = internal[config.CANON_COL].map(
        dict(zip(sorted(internal[config.CANON_COL].unique()), int_keys)))
    temps = internal.groupby("inchikey")[config.T_COL].apply(
        lambda s: np.sort(s.to_numpy()))

    dup = np.zeros(len(ext), bool)
    for i, (key, t) in enumerate(zip(ext["inchikey"], ext[config.T_COL])):
        known = temps.get(key)
        if known is not None and len(known):
            dup[i] = bool(np.min(np.abs(known - t)) <= DUP_TOL_K)
    ext["near_duplicate"] = dup

    n_c_train = carbon_counts(pd.Series(sorted(
        internal[config.CANON_COL].unique())))
    lo, hi = int(n_c_train.min()), int(n_c_train.max())
    ext["n_carbon"] = carbon_counts(ext[config.CANON_COL]).to_numpy()
    ext["in_domain"] = (ext.n_carbon.between(lo, hi)
                        & ext[config.CLASS_COL].isin(IN_DOMAIN_CLASSES))

    logger.info("overlap: %d of %d external molecules are in the internal "
                "dataset; %d of %d data points are within %.1f K of an internal "
                "data point",
                int(ext.loc[ext.seen, config.CANON_COL].nunique()),
                int(ext[config.CANON_COL].nunique()),
                int(dup.sum()), len(ext), DUP_TOL_K)
    logger.info("internal carbon numbers span C%d to C%d; %d external data "
                "points (%d molecules) are outside this range or the five "
                "classes", lo, hi,
                int((~ext.in_domain).sum()),
                int(ext.loc[~ext.in_domain, config.CANON_COL].nunique()))
    return ext


def load_saved_ensemble(model_name: str, split: str) -> dict:
    """Load the saved fits of one model and split (`evaluate --save-models`)."""
    import joblib

    path = os.path.join(MODELS_DIR, split,
                        model_name.replace(" ", "_") + ".joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. The external evaluation needs the saved models; "
            "run `python scripts/pipeline.py evaluate --arm main --save-models` "
            "first.")
    return joblib.load(path)


def predict_external(ext: pd.DataFrame, model_names) -> pd.DataFrame:
    """Predict every external data point with the saved models of every split.

    `scoring_split` is the split of the model; `summarise` marks the matched
    pairs. Nothing is fitted.
    """
    # skip_constant=False: the products are built for every descriptor of the
    # external molecules, so that every selected feature exists.
    X_full = data.generate_pool(ext, skip_constant=False)
    y_true = ext[config.TARGET_COLUMN].to_numpy()
    y_true_log = np.log(y_true)

    frames = []
    for name in model_names:
        for split in config.SPLIT_REGIMES:
            saved = load_saved_ensemble(name, split)
            features = list(saved["features"])
            missing = [f for f in features if f not in X_full.columns]
            if missing:
                raise RuntimeError(
                    "the external pool lacks selected features, so the feature "
                    f"code has diverged: {missing[:5]}")
            members = saved.get("members") or []
            if not members:
                raise RuntimeError(
                    f"{name}/{split}: the pickle holds no fitted members; "
                    "rerun `evaluate --save-models`")
            X_ext = X_full[features]
            pred = np.zeros(len(X_ext), float)
            for est in members:
                pred += np.asarray(est.predict(X_ext), float).ravel()
            pred /= len(members)

            rec = ext.copy()
            rec["model"] = name
            rec["scoring_split"] = split
            rec["y_true_log"] = y_true_log
            rec["y_pred_log"] = pred
            rec["y_true"] = y_true
            rec["y_pred"] = np.exp(pred)
            rec["abs_err_log"] = np.abs(rec.y_true_log - rec.y_pred_log)
            rec["n_ensemble_members_used"] = len(members)
            frames.append(rec)
            logger.info("[%s|%s] %d saved fits, external MAE_log %.4f",
                        name, split, len(members), rec.abs_err_log.mean())
    return pd.concat(frames, ignore_index=True)


def metrics(frame: pd.DataFrame) -> dict:
    """MAE_log and R2_log on ln eta; AARD (%) and MAE (mPa·s) on eta."""
    if frame.empty:
        return {}
    ss_res = ((frame.y_true_log - frame.y_pred_log) ** 2).sum()
    ss_tot = ((frame.y_true_log - frame.y_true_log.mean()) ** 2).sum()
    return {
        "n_rows": len(frame),
        "n_molecules": frame[config.CANON_COL].nunique(),
        "MAE_log": frame.abs_err_log.mean(),
        "AARD_pct": 100 * (np.abs(frame.y_pred - frame.y_true)
                           / frame.y_true).mean(),
        "MAE": np.abs(frame.y_pred - frame.y_true).mean(),
        "R2_log": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
    }


def summarise(resid: pd.DataFrame) -> pd.DataFrame:
    """Metrics per model, split of the model and subset.

    The three reported subsets are `seen_no_dup` (shared molecules,
    random-split models), `cold` (data points below 273.15 K that are in the
    domain, cold-split models) and `unseen_in_domain` (unseen molecules,
    cluster-split models). `matched` is True for these pairs and for `seen`
    (shared molecules with their near-duplicates) with the random-split models.
    """
    rows = []
    for (model, split), d in resid.groupby(["model", "scoring_split"]):
        subsets = {
            "seen": d[d.seen],
            "seen_no_dup": d[d.seen & (~d.near_duplicate)],
            "unseen_in_domain": d[(~d.seen) & d.in_domain],
            "in_domain": d[d.in_domain],
            "cold": d[(d[config.T_COL] < config.COLD_CUTOFF_K) & d.in_domain],
        }
        for name, sub in subsets.items():
            m = metrics(sub)
            if m:
                rows.append({"model": model, "scoring_split": split,
                             "subset": name,
                             "matched": MATCHED_SPLIT.get(name) == split, **m})
    return pd.DataFrame(rows)


def main() -> None:
    """Predict the external data points with the saved models and write the
    two files."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", required=True,
                    help="the file published by Chew et al. (CSV)")
    ap.add_argument("--models", nargs="*", default=None,
                    help="models to use; default is all six")
    args = ap.parse_args()

    model_names = args.models or config.MODEL_PANEL

    _, internal, _ = data.precompute_or_load()
    ext = annotate_overlap(load_external(args.external), internal)

    resid = predict_external(ext, model_names)
    os.makedirs(OUT_DIR, exist_ok=True)
    resid.to_parquet(os.path.join(OUT_DIR, "residuals_external.parquet"),
                     index=False)
    summary = summarise(resid)
    summary.to_csv(os.path.join(OUT_DIR, "metrics_external.csv"), index=False)

    pd.set_option("display.width", 160)
    headline = summary[summary.matched]
    print("\nMatched headline (subset scored by its matched split model):")
    print(headline.round(4).to_string(index=False))
    print(f"\nwrote {OUT_DIR}/metrics_external.csv (full matrix, "
          f"{len(summary)} rows) and residuals_external.parquet")


if __name__ == "__main__":
    main()
