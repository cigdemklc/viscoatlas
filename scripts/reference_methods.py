"""Reference methods: the Andrade equation and the Joback method.

Andrade (cold split only)
    ln(eta) = a + b/T is fitted by unweighted least squares to the warm data
    points (T >= 273.15 K) of each cold-test molecule and extrapolated to its
    cold test data points.

Joback (all three splits)
    Group-contribution estimate of Joback and Reid (1987), through the
    `thermo` package:
        eta = M * exp((sum_a - 597.82) / T + sum_b - 11.202)    [Pa s]
    Molecules with a group that has no viscosity parameters are skipped.

Needs stages 1 and 2 (the cleaned dataset and the split manifest). Writes

    results/residuals_andrade.parquet     one row per cold-test data point
    results/residuals_baselines.parquet   one row per test data point, Joback
    results/metrics_reference.csv         MAE_log, AARD_pct, MAE (mPa·s), R2_log,
                                          RMSE_log, RMSE (mPa·s) and R2_orig per
                                          method and split

Usage
-----
    python scripts/reference_methods.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from viscoatlas import config

RES = config.RESULTS_DIR


def load() -> tuple[pd.DataFrame, dict]:
    """Read the dataset and the test-set indices of each split."""
    df = pd.read_parquet(config.PRECOMPUTE_DF).reset_index(drop=True)
    df["y_true_log"] = np.log(df[config.TARGET_COLUMN])
    with open(config.SPLIT_MANIFEST) as f:
        regimes = json.load(f)["regimes"]
    test_idx = {s: np.asarray(regimes[s]["holdout_idx"], dtype=int)
                for s in config.SPLIT_REGIMES}
    return df, test_idx


def records(rows: pd.DataFrame, pred_log: np.ndarray) -> pd.DataFrame:
    """Table of data points with the true and predicted ln eta."""
    return pd.DataFrame({
        "SMILES_Canon": rows[config.CANON_COL].to_numpy(),
        "Chemical Class": rows[config.CLASS_COL].to_numpy(),
        "T_K": rows[config.T_COL].to_numpy(),
        "y_true_log": rows["y_true_log"].to_numpy(),
        "y_pred_log": np.asarray(pred_log, dtype=float),
        "abs_err_log": np.abs(np.asarray(pred_log, dtype=float)
                              - rows["y_true_log"].to_numpy()),
    })


def andrade(df: pd.DataFrame, cold_idx: np.ndarray) -> pd.DataFrame:
    """Andrade fit per molecule on the data points at or above 273.15 K.

    The fit predicts the cold test data points of the molecule. A molecule
    with fewer than two data points at or above 273.15 K is skipped.
    """
    cold = df.iloc[cold_idx]
    out = []
    for smi, g in cold.groupby(config.CANON_COL):
        mol = df[df[config.CANON_COL] == smi]
        warm = mol[mol[config.T_COL] >= config.COLD_CUTOFF_K]
        if len(warm) < 2:
            continue
        b, a = np.polyfit(1.0 / warm[config.T_COL], warm["y_true_log"], 1)
        rec = records(g, a + b / g[config.T_COL])
        rec["n_warm_fit"] = len(warm)
        out.append(rec)
    return pd.concat(out, ignore_index=True)


def joback_function(smiles: str):
    """Viscosity (mPa·s) as a function of T (K), or None without parameters."""
    from thermo.group_contribution import Joback
    j = Joback(smiles)
    if j.status != "OK" or j.mul(300.0) is None:
        return None
    return lambda t: j.mul(t) * 1000.0


def check_joback() -> None:
    """Stop if the Joback viscosities of toluene and heptane (mPa·s) are far
    from the measured values."""
    toluene = joback_function("Cc1ccccc1")(298.15)
    heptane = joback_function("CCCCCCC")(300.0)
    if not (0.30 < toluene < 0.85 and 0.20 < heptane < 0.60):
        raise SystemExit(f"Joback check failed: toluene {toluene:.3f}, "
                         f"heptane {heptane:.3f} mPa s")


def joback(df: pd.DataFrame, test_idx: dict) -> pd.DataFrame:
    """Joback prediction for the test data points of each split."""
    check_joback()
    fn = {s: joback_function(s) for s in df[config.CANON_COL].unique()}
    missing = sorted(s for s, f in fn.items() if f is None)
    print(f"Joback covers {len(fn) - len(missing)} of {len(fn)} molecules; "
          f"without viscosity parameters: {missing}")
    out = []
    for split, idx in test_idx.items():
        rows = df.iloc[idx]
        rows = rows[rows[config.CANON_COL].map(lambda s: fn[s] is not None)]
        pred = [np.log(fn[s](t))
                for s, t in zip(rows[config.CANON_COL], rows[config.T_COL])]
        rec = records(rows, pred)
        rec.insert(0, "split", split)
        rec.insert(0, "baseline", "Joback")
        out.append(rec)
    return pd.concat(out, ignore_index=True)


def metrics(g: pd.DataFrame) -> dict:
    """MAE_log, RMSE_log and R2_log on ln eta; AARD (%), MAE and RMSE (mPa·s)
    and R2_orig on eta."""
    true, pred = np.exp(g["y_true_log"]), np.exp(g["y_pred_log"])
    ss = float(np.sum((g["y_true_log"] - g["y_true_log"].mean()) ** 2))
    return {
        "n_rows": len(g),
        "n_molecules": g["SMILES_Canon"].nunique(),
        "MAE_log": float(g["abs_err_log"].mean()),
        "AARD_pct": float(100 * np.mean(np.abs(pred - true) / true)),
        "MAE": float(np.mean(np.abs(pred - true))),
        "R2_log": float(1 - np.sum((g["y_pred_log"] - g["y_true_log"]) ** 2) / ss),
        "RMSE_log": float(np.sqrt(np.mean((g["y_pred_log"] - g["y_true_log"]) ** 2))),
        "RMSE": float(np.sqrt(np.mean((pred - true) ** 2))),
        "R2_orig": float(1 - np.sum((pred - true) ** 2)
                         / np.sum((true - true.mean()) ** 2)),
    }

def main() -> None:
    """Compute both reference methods and write the three files."""
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    df, test_idx = load()
    andr = andrade(df, test_idx["cold"])
    andr.to_parquet(os.path.join(RES, "residuals_andrade.parquet"), index=False)
    job = joback(df, test_idx)
    job.to_parquet(os.path.join(RES, "residuals_baselines.parquet"), index=False)

    rows = [{"method": "Andrade", "split": "cold", **metrics(andr)}]
    for split in config.SPLIT_REGIMES:
        rows.append({"method": "Joback", "split": split,
                     **metrics(job[job.split == split])})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RES, "metrics_reference.csv"), index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
