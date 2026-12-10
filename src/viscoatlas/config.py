"""Constants of the pipeline: paths, seed, columns, temperature ranges,
clustering, weights, splits, cross-validation, feature selection, tuning.

Reads results/K_final.json, results/ablation/K_final_nocross.json and
feature_lists.json when they exist. Reads no data.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# --- Paths ------------------------------------------------------------------
REPO_ROOT   = os.path.abspath(os.environ.get("VISCOATLAS_ROOT", os.getcwd()))
DATA_DIR    = os.path.join(REPO_ROOT, "data")
CACHE_DIR   = os.path.join(REPO_ROOT, "cache")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR     = os.path.join(REPO_ROOT, "figures")

INPUT_CSV           = os.path.join(DATA_DIR, "MASTER_DATA.csv")
SPLIT_MANIFEST      = os.path.join(CACHE_DIR, "split_manifest.json")
PRECOMPUTE_X        = os.path.join(CACHE_DIR, "X_full_2d.parquet")
PRECOMPUTE_DF       = os.path.join(CACHE_DIR, "df_clean_2d.parquet")
PRECOMPUTE_Y        = os.path.join(CACHE_DIR, "y_full_2d.parquet")
PRECOMPUTE_MANIFEST = os.path.join(CACHE_DIR, "precompute_manifest_2d.json")

for _d in (DATA_DIR, CACHE_DIR, RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# --- Reproducibility --------------------------------------------------------
SEED = int(os.environ.get("VISCOATLAS_SEED", 2853))

# --- Dataset columns and target ---------------------------------------------
SMILES_COL = "SMILES Formula"     # raw SMILES column of MASTER_DATA.csv
CANON_COL  = "SMILES_Canon"       # canonical SMILES, created by data.py
T_COL      = "T_K"                # temperature in kelvin
CLASS_COL  = "Chemical Class"

TARGET_SELECTION = "Viscosity"
TARGET_COLUMN    = "Viscosity_mPa_s"   # viscosity in mPa·s
USE_LOG_TARGET   = True                # the modeled target is ln eta

OPTIONAL_META_COLS = ["DIPPR ID", "IUPAC Name", "Formula"]
PHASE_COL          = "Phase_Check"   # if present, keep only "Liquid"

# --- Temperature ranges, half-open [low, high), in K -------------------------
# The cold range is below 273.15 K; a data point at 273.15 K is not cold.
COLD_CUTOFF_K = 273.15   # K
COLD_T_LABEL  = "< 0°C"  # label of the cold range
TEMPERATURE_BINS: Dict[str, Tuple[float, float]] = {
    "< 0°C":    (0.0,     273.15),
    "0-25°C":   (273.15,  298.15),
    "25-40°C":  (298.15,  313.15),
    "40-100°C": (313.15,  373.15),
    "> 100°C":  (373.15,  np.inf),
}
TEMP_BIN_ORDER = list(TEMPERATURE_BINS.keys())          # cold to hot
CLASS_ORDER = ["alkane", "alkene", "cycloalkane", "cycloalkene", "aromatic"]

# --- Fingerprint and clustering ---------------------------------------------
MORGAN_RADIUS      = 2       # radius 2 is ECFP4 (Rogers & Hahn 2010)
MORGAN_NBITS       = 2048    # bits of the fingerprint
TANIMOTO_THRESHOLD = 0.70    # Butina distance cut = 1 - threshold

# --- Sample weights per combination of chemical class and temperature range --
COLD_MULTIPLIER = 1.0   # factor on the weight of cold data points; 1.0 is none
WEIGHT_CAP      = 5.0   # largest weight divided by the mean weight
                        # (Cortes et al. 2010)
COLD_MIN_COUNT  = 3     # a cold combination with fewer data points gets no
                        # cold multiplier

# --- The three splits --------------------------------------------------------
#   random         random split of the data points
#   cold           test set: the data points below COLD_CUTOFF_K of the
#                  molecules that also have data at or above it
#   whole_cluster  the cluster split: whole Butina clusters are withheld
SPLIT_REGIMES = ["random", "cold", "whole_cluster"]

HOLDOUT_FRACTION = 0.15   # share of the data points in the random test set

# Cluster split: the test set is chosen per class, by whole clusters.
WC_ROW_FRACTION  = 0.15  # share of the data points of each class withheld
WC_OVERSHOOT     = 1.3   # a cluster that would take a class above the
                         # share times this value is skipped
WC_MIN_COLD_ROWS = 20    # warning only if fewer cold data points are withheld

# If True, a test cluster that holds a molecule with a Tanimoto similarity
# above TANIMOTO_THRESHOLD to the training set is moved to the training set.
WC_ENFORCE_TANIMOTO_BOUND = True

# Thresholds of the pre-flight warnings; none of them stops a run.
MIN_CELL_POP_COVERAGE     = 5      # data points; a class with fewer in the
                                   # development pool gets a warning, and
                                   # strata with fewer share one stratum
MIN_DEV_MOLECULE_FRACTION = 0.60   # warn if the development pool keeps a
                                   # smaller share of the molecules
MIN_DEV_CLUSTERS_FACTOR   = 2      # warn if clusters < this factor * N_SPLITS

# --- Cross-validation -------------------------------------------------------
N_REPEATS = 5            # repeats of the outer CV
N_SPLITS  = 5            # folds per repeat (StratifiedGroupKFold)
SUBAGG_FRACTION = 0.80   # share of the molecules in one subsample
                         # (Buhlmann & Yu 2002)

# --- Feature pool -----------------------------------------------------------
# Descriptor-temperature products (descriptor times 1/T, ln T, 1/T^2) and the
# four temperature variables (T, 1/T, ln T, 1/T^2); data.py builds the columns.
CROSS_SUFFIXES  = ("_x_invT", "_x_logT", "_x_invT2")   # product suffixes
CORE_T_COLUMNS  = ("T_K", "inv_T", "log_T", "inv_T2")  # temperature variables
FEATURE_PIPELINE_VERSION = "2d-rdkit-cross-v1"   # change to reset cache

# --- Feature selection ------------------------------------------------------
FS_N_SUBAGG_REPS   = 50    # number of subsamples of 80% of the molecules
FS_CORR_THRESHOLD  = 0.95  # a feature with an absolute Spearman correlation
                           # of at least this value to a kept feature is
                           # dropped (Wang, Hou & Xu 2007)
FS_TOPK_STABLE     = 100   # a feature counts in a subsample if it is in the
                           # top N of that subsample
K_GRID = [10, 20, 25, 30, 35, 40, 45, 50, 70, 100]  # candidate K

# --- Hyperparameter search --------------------------------------------------
HP_TRIALS      = 500   # number of trials of one hyperparameter search
HP_INNER_REPS  = 3     # repeats of the inner CV
HP_INNER_FOLDS = 5     # folds of the inner CV
# Number of trials per study, keyed by study_tag(); a study not listed here
# gets HP_TRIALS.
HP_TRIALS_BY_STUDY: Dict[str, int] = {}


def study_tag(model_name: str, K: int, tag_suffix: str = "") -> str:
    """Name of the Optuna study for one (model, K, arm)."""
    return f"{model_name.replace(' ', '_')}__K{K}{tag_suffix}"


def hp_trials_for(model_name: str, K: int, tag_suffix: str = "") -> int:
    """Number of trials for one study."""
    return HP_TRIALS_BY_STUDY.get(study_tag(model_name, K, tag_suffix), HP_TRIALS)


# --- The six models ---------------------------------------------------------
MODEL_PANEL = [
    "Ridge",
    "K Neighbors",
    "Random Forest",
    "CatBoost",
    "Gaussian Process",
    "MLP Regressor",
]

# The six models choose K together, each normalised by its own best score.
K_SELECT_PANEL = list(MODEL_PANEL)
K_SELECT_RULE  = "1SE"   # one-standard-error rule: smallest K within one
                         # standard error of the best mean

# --- Chosen K and the selected features -------------------------------------
# `pipeline.py select --half k` scores K_GRID on the development pool and
# writes the choice to results/K_final.json. K_FINAL_DEFAULT is used if that
# file does not exist.
K_FINAL_DEFAULT = 30
K_FINAL_JSON    = os.path.join(RESULTS_DIR, "K_final.json")


def _read_k_final() -> int:
    """K from results/K_final.json, else K_FINAL_DEFAULT."""
    if os.path.exists(K_FINAL_JSON):
        with open(K_FINAL_JSON) as f:
            return int(json.load(f)["K_final"])
    return K_FINAL_DEFAULT


K_FINAL = _read_k_final()

# The product-free comparison is tuned and scored at two values of K: its own
# choice and K_FINAL. K_NOCROSS is read from K_final_nocross.json, as K_FINAL
# is; K_NOCROSS_DEFAULT is used if that file does not exist.
K_NOCROSS_DEFAULT = 25
K_FINAL_NOCROSS_JSON = os.path.join(RESULTS_DIR, "ablation", "K_final_nocross.json")


def _read_k_final_nocross() -> int:
    """K of the product-free comparison from its json file, else default."""
    if os.path.exists(K_FINAL_NOCROSS_JSON):
        with open(K_FINAL_NOCROSS_JSON) as f:
            return int(json.load(f)["K_final"])
    return K_NOCROSS_DEFAULT


K_NOCROSS = _read_k_final_nocross()
ABLATION_KS = sorted({K_NOCROSS, K_FINAL})

# The selected features per K are stored next to this module, written by
# `pipeline.py select`.
FEATURE_LISTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "feature_lists.json")


def _load_feature_lists() -> Dict[int, List[str]]:
    """Read feature_lists.json; the list for each K must have K entries."""
    if not os.path.exists(FEATURE_LISTS_JSON):
        return {}
    with open(FEATURE_LISTS_JSON) as f:
        lists = {int(k): v for k, v in json.load(f).items()}
    for k, feats in lists.items():
        if len(feats) != k:
            raise ValueError(
                f"feature_lists.json: K={k} holds {len(feats)} features")
    return lists


FEATURES_BY_K: Dict[int, List[str]] = _load_feature_lists()


def features_for_K(k: int = None) -> List[str]:
    """Selected features for one K, from feature_lists.json or from
    results/FEATURES_K_2d.json."""
    k = K_FINAL if k is None else k
    if k in FEATURES_BY_K:
        return list(FEATURES_BY_K[k])
    path = os.path.join(RESULTS_DIR, "FEATURES_K_2d.json")
    if os.path.exists(path):
        with open(path) as f:
            selected = json.load(f)
        if str(k) in selected:
            return list(selected[str(k)])
    raise ValueError(f"No feature list for K={k}. Run `pipeline.py select` first.")


# --- Product-free comparison ------------------------------------------------
# Features are selected again from the pool without the products.
ABLATION_DIR         = os.path.join(RESULTS_DIR, "ablation")
PRECOMPUTE_X_NOCROSS = os.path.join(CACHE_DIR, "X_nocross_2d.parquet")


# --- Final evaluation on the test set ---------------------------------------
# Each model is fitted on the training set of the split as several fits, each
# on a weighted subsample of the molecules; the predictions are averaged.
N_ENSEMBLE_MEMBERS = 10   # number of fits that are averaged


# --- Snapshot written into every cache manifest -----------------------------
@dataclass(frozen=True)
class RunConfig:
    """Parameters that affect the cached files; stored in the manifest."""
    seed: int = SEED
    target_selection: str = TARGET_SELECTION
    target_column: str = TARGET_COLUMN
    use_log_target: bool = USE_LOG_TARGET
    morgan_radius: int = MORGAN_RADIUS
    morgan_nbits: int = MORGAN_NBITS
    tanimoto_threshold: float = TANIMOTO_THRESHOLD
    feature_pipeline_version: str = FEATURE_PIPELINE_VERSION
    temperature_bins: Tuple[Tuple[str, float, float], ...] = field(
        default_factory=lambda: tuple(
            (label, lo, float(hi)) for label, (lo, hi) in TEMPERATURE_BINS.items()
        )
    )

    def to_dict(self) -> dict:
        return asdict(self)


RUN_CONFIG = RunConfig()
