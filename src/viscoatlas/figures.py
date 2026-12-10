"""Figures of the paper and of its Supporting Information.

Task names and output file names carry the figure numbers of the paper.
Figure 1 of the paper (previous studies) and the table-of-contents graphic
are not drawn by this module.

    task    output file                 content
    fig2    fig2_overview               dataset and the three splits
    fig3    fig3_performance            predicted versus measured viscosity
    fig4    fig4_products               effect of the descriptor-temperature
                                        products
    fig5    fig5_cold_test_set          cold test set at the jet-fuel
                                        specification temperatures
    fig6    fig6_similarity             cluster test set, structural
                                        similarity and temperature
    fig7    fig7_external               external evaluation

    figS1   figS1_cluster_examples      examples of Butina clusters
    figS2   figS2_selection_of_K        selection of the number of features
    figS3   figS3_parity_all_models     predicted versus measured, six models
    figS4   figS4_external_all_models   external evaluation, six models

This module only draws. It reads the stored predictions, the cleaned dataset
and the split manifest, and writes PDF and PNG files to figures/main and
figures/si.

Visual vocabulary
-----------------
The evaluation split is the only categorical colour:
    Random split = neutral grey
    Cold split = blue
    Cluster split = vermilion
Chemical class is shown by marker shape (and grey level in stacked bars).
Continuous error maps use one sequential colormap.

VISCOATLAS_FIG_STYLE=print|color|mono (default: print)
VISCOATLAS_TEMP_UNIT=K|C (default: K; C converts every temperature axis to
Celsius and suffixes output filenames with `_celsius`)
VISCOATLAS_FIG7_OPEN_LOWSIM=1|0 (default: 1; 0 draws every data point of the
unseen-molecule panel filled instead of opening the markers of the molecules
without a structural relative in the internal dataset)

Examples
--------
python scripts/pipeline.py figures
python scripts/pipeline.py figures --figs fig3 fig5 figS3

Parity metrics are MAE_log, AARD and R2_log; R2 is labelled R2_log because
the fitted target is ln(eta).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Patch, FancyBboxPatch

from viscoatlas import config


# =============================================================================
# Global style and vocabulary
# =============================================================================

JOURNAL_COLUMNS = {
    "jcim": (3.33, 7.00),
    "dd": (3.27, 6.73),
    "jcheminf": (3.50, 7.20),
}
JOURNAL = os.environ.get("VISCOATLAS_JOURNAL", "jcim").lower()
if JOURNAL not in JOURNAL_COLUMNS:
    raise ValueError(f"Unknown VISCOATLAS_JOURNAL={JOURNAL!r}; "
                     f"choose from {sorted(JOURNAL_COLUMNS)}")
SINGLE_COL, DOUBLE_COL = JOURNAL_COLUMNS[JOURNAL]
PNG_DPI = 600
FS_MIN = 7.0

STYLE_MODE = os.environ.get("VISCOATLAS_FIG_STYLE", "print").lower()
if STYLE_MODE not in {"print", "color", "mono"}:
    raise ValueError("VISCOATLAS_FIG_STYLE must be print, color, or mono")

TEMP_UNIT = os.environ.get("VISCOATLAS_TEMP_UNIT", "K").upper()
if TEMP_UNIT not in {"K", "C"}:
    raise ValueError("VISCOATLAS_TEMP_UNIT must be K or C")


def temp_display(t):
    """Temperature in K converted to the display unit (K or degC)."""
    return t - 273.15 if TEMP_UNIT == "C" else t


def temp_axis_label() -> str:
    """Label of a temperature axis in the display unit (K or degC)."""
    return "Temperature, $T$ (°C)" if TEMP_UNIT == "C" else "Temperature, $T$ (K)"


def _cold_cut_text() -> str:
    """The cold cutoff as printed in the display unit."""
    return "0 °C" if TEMP_UNIT == "C" else "273.15 K"


OUT_DIR = config.FIG_DIR
RES = config.RESULTS_DIR
MOL_COL = config.CANON_COL
CLASS_COL = config.CLASS_COL
T_COL = config.T_COL
TARGET_COL = config.TARGET_COLUMN
COLD_K = config.COLD_CUTOFF_K
SEED = config.SEED
K_MATCHED = int(getattr(config, "K_FINAL", 30))
if K_MATCHED <= 0:
    K_MATCHED = 30
ABLATION_K = 45

OKABE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#7A7A7A",
}

CLASS_ORDER = ["alkane", "alkene", "cycloalkane", "cycloalkene", "aromatic"]
ALL_CLASSES = CLASS_ORDER + ["alkyne"]
CLASS_LABEL = {
    "alkane": "Alkanes",
    "alkene": "Alkenes",
    "cycloalkane": "Cycloalkanes",
    "cycloalkene": "Cycloalkenes",
    "aromatic": "Aromatics",
    "alkyne": "Alkynes",
}
CLASS_MARK = {
    "alkane": "o",
    "alkene": "^",
    "cycloalkane": "s",
    "cycloalkene": "X",
    "aromatic": "D",
    "alkyne": "P",
}
CLASS_GREY = {
    "alkane": "0.15",
    "alkene": "0.35",
    "cycloalkane": "0.52",
    "cycloalkene": "0.68",
    "aromatic": "0.82",
    "alkyne": "0.45",
}
CLASS_COLOR_CB = {
    "alkane": "#0072B2",
    "alkene": "#E69F00",
    "cycloalkane": "#009E73",
    "cycloalkene": "#CC79A7",
    "aromatic": "#D55E00",
    "alkyne": "#56B4E9",
}

SPLITS = list(config.SPLIT_REGIMES)
COLD_SPLIT = "cold"
STRUCT_SPLIT = "whole_cluster"
INTERP_SPLIT = "random"

TRAIN_LABEL = "training"
TEST_LABEL = "test"
REGIME_LABEL = {
    INTERP_SPLIT: "Random split",
    COLD_SPLIT: "Cold split",
    STRUCT_SPLIT: "Cluster split",
}
MAE_LOG_LABEL = r"MAE$_{\mathrm{log}}$"
RATIO_LABEL = "Predicted / measured viscosity"
MINUS = "\N{MINUS SIGN}"
ABS_ERR_LABEL = r"$|\Delta \ln \eta|$"
ETA_AXIS_LABEL = r"Viscosity, $\eta$ (mPa$\cdot$s)"

SPLIT_EXAMPLES = {
    INTERP_SPLIT: ("CCCCCCCCCCCCCCC", "pentadecane"),
    COLD_SPLIT: ("Cc1ccccc1", "toluene"),
    STRUCT_SPLIT: ("CC(C)C", "isobutane"),
}


if STYLE_MODE == "mono":
    SPLIT_COLOR = {
        INTERP_SPLIT: "0.45",
        COLD_SPLIT: "0.20",
        STRUCT_SPLIT: "0.65",
    }
else:
    SPLIT_COLOR = {
        INTERP_SPLIT: "0.48",
        COLD_SPLIT: OKABE["blue"],
        STRUCT_SPLIT: OKABE["vermilion"],
    }

PAPER_MODELS = (
    "Ridge",
    "K Neighbors",
    "Random Forest",
    "CatBoost",
    "Gaussian Process",
    "MLP Regressor",
)
MODEL_ORDER = list(PAPER_MODELS)
MODEL_SHORT = {
    "Ridge": "Ridge",
    "K Neighbors": "KNN",
    "Random Forest": "RF",
    "CatBoost": "CatBoost",
    "Gaussian Process": "GP",
    "MLP Regressor": "MLP",
}
MODEL_MARK = {
    "Ridge": "v",
    "K Neighbors": "P",
    "Random Forest": "s",
    "CatBoost": "d",
    "Gaussian Process": "*",
    "MLP Regressor": "o",
}

FIG4_SHOWCASE_MODEL = "CatBoost"

ERROR_CMAP = "magma_r"


def class_face(cls: str) -> str:
    """Display colour for a chemical class under the requested style mode."""
    if STYLE_MODE == "color":
        return CLASS_COLOR_CB.get(cls, "0.4")
    return CLASS_GREY.get(cls, "0.4")


def apply_style() -> None:
    """Set the Matplotlib style (journal sizes, fonts in points)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "legend.title_fontsize": 7.2,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": PNG_DPI,
    })


PANEL_INSET_PT = 2.4


def panel_label(ax, text: str, inset_pt: float | None = None):
    """Draw a panel letter on a white backing and return it.

    Without `inset_pt` the inset is a fraction of the axes; with it, the
    inset is `inset_pt` points from the top-left corner."""
    box = dict(facecolor="white", edgecolor="none", alpha=0.82,
               boxstyle="round,pad=0.10")
    if inset_pt is None:
        return ax.text(0.018, 0.982, text, transform=ax.transAxes,
                       ha="left", va="top", fontsize=9.2, fontweight="bold",
                       zorder=30, bbox=box)
    return ax.annotate(text, xy=(0.0, 1.0), xycoords="axes fraction",
                       xytext=(inset_pt, -inset_pt), textcoords="offset points",
                       ha="left", va="top", fontsize=9.2, fontweight="bold",
                       zorder=30, bbox=box)


def model_note(ax, model: str, split: str) -> None:
    """Write the model and split in the lower-right corner of a panel."""
    ax.text(0.95, 0.045, f"{MODEL_SHORT[model]}, {REGIME_LABEL[split]}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS_MIN, color=SPLIT_COLOR[split])


def save(fig, name: str, si: bool = False) -> None:
    """Save the figure as PDF and 600-dpi PNG."""
    if TEMP_UNIT == "C":
        name = f"{name}_celsius"
    d = os.path.join(OUT_DIR, "si" if si else "main")
    os.makedirs(d, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=PNG_DPI)
    plt.close(fig)
    print(f"wrote {'si' if si else 'main'}/{name}.pdf/.png")


# =============================================================================
# Data loaders and validation
# =============================================================================


def _require(path: str, stage: str) -> str:
    """Return `path`, or raise if the file is missing; `stage` names the stage
    that writes it."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; expected from {stage}")
    return path


def load_df() -> pd.DataFrame:
    """The cleaned dataset written by stage 1."""
    return pd.read_parquet(_require(config.PRECOMPUTE_DF, "precompute/data stage"))


def load_manifest() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Row positions of the training and the test set of each split, from the
    split manifest."""
    with open(_require(config.SPLIT_MANIFEST, "split stage")) as f:
        raw = json.load(f)["regimes"]
    out = {}
    for s in SPLITS:
        out[s] = (np.asarray(raw[s]["dev_idx"], dtype=int),
                  np.asarray(raw[s]["holdout_idx"], dtype=int))
    return out


def _verify_residuals(r: pd.DataFrame, label: str) -> None:
    """Check that every split has the number of test data points of the split
    manifest. Skipped if VISCOATLAS_SKIP_VERIFY is set."""
    if os.environ.get("VISCOATLAS_SKIP_VERIFY"):
        return
    man = load_manifest()
    for sp in SPLITS:
        q = r[(r["split"] == sp) & (r["partition"] == "test")]
        if q.empty:
            raise AssertionError(f"{label}: no test data points for split {sp!r}")
        expected = len(man[sp][1]) * q["model"].nunique()
        if len(q) != expected:
            raise AssertionError(
                f"{label}: {sp} has {len(q)} data points but the manifest implies "
                f"{expected}; residuals and manifest are from different runs")


def _paper_model_filter(r: pd.DataFrame, label: str) -> pd.DataFrame:
    """Keep the six models of the paper; raise if one is missing."""
    if "model" not in r.columns:
        return r
    present = set(r["model"].dropna().astype(str))
    missing = [m for m in MODEL_ORDER if m not in present]
    if missing:
        raise AssertionError(
            f"{label}: manuscript model(s) missing from the artefact: {missing}. "
            f"Present models: {sorted(present)}"
        )
    return r[r["model"].isin(MODEL_ORDER)].copy()


def load_resid(test_only: bool = True) -> pd.DataFrame:
    """Predictions of the six models with the products
    (results/residuals_main.parquet); by default the test sets only."""
    p = os.path.join(RES, "residuals_main.parquet")
    r = pd.read_parquet(_require(p, "main evaluation stage"))
    _verify_residuals(r, "residuals_main")
    r = _paper_model_filter(r, "residuals_main")
    return r[r["partition"] == "test"].copy() if test_only else r.copy()

def load_resid_ablation(K: int = ABLATION_K, test_only: bool = True) -> pd.DataFrame:
    """Predictions of the product-free models with K features; by default the
    test sets only."""
    p = os.path.join(config.ABLATION_DIR, f"residuals_ablation_K{K}.parquet")
    r = pd.read_parquet(_require(p, f"product-free evaluation stage at K = {K}"))
    _verify_residuals(r, f"residuals_ablation_K{K}")
    r = _paper_model_filter(r, f"residuals_ablation_K{K}")
    return r[r["partition"] == "test"].copy() if test_only else r.copy()

def load_external_resid() -> pd.DataFrame:
    """Predictions for the external dataset
    (results/external/residuals_external.parquet)."""
    p = os.path.join(RES, "external", "residuals_external.parquet")
    r = pd.read_parquet(_require(p, "external evaluation stage"))
    return _paper_model_filter(r, "external residuals")

def workhorse(resid: pd.DataFrame) -> str:
    """Name the model shown in the single-model figures.

    It is the model with the lowest MAE_log (mean over data points) on the
    cold test set, among the six models.
    """
    q = _paper_model_filter(resid, "workhorse input")
    q = q[(q["split"] == COLD_SPLIT) & (q["partition"] == "test")]
    if q.empty:
        raise AssertionError("workhorse(): no Cold-split test data points")
    return str(q.groupby("model")["abs_err_log"].mean().idxmin())

def mae_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Mean absolute error of ln eta."""
    return float(np.mean(np.abs(np.asarray(y_pred_log) - np.asarray(y_true_log))))


# =============================================================================
# Chemistry helpers
# =============================================================================


def _rdkit_mol(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def carbon_count(smiles: str) -> int:
    """Number of carbon atoms; 0 if the SMILES cannot be parsed."""
    mol = _rdkit_mol(smiles)
    return sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()) if mol else 0


def mol_image(smiles: str, width: int = 520, height: int = 340) -> np.ndarray:
    """Skeletal 2D structure as an RGBA array with a transparent background."""
    import io
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = _rdkit_mol(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES for structure drawing: {smiles}")
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.setBackgroundColour((1.0, 1.0, 1.0, 0.0))
    opts.bondLineWidth = 5
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return plt.imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def molecule_name(df: pd.DataFrame, smiles: str) -> str:
    """Name of a molecule for a label, from the name column of the dataset;
    the SMILES if the dataset holds no name."""
    q = df[df[MOL_COL] == smiles]
    for col in ("IUPAC Name", "Name", "Compound Name"):
        if col in q.columns and q[col].notna().any():
            name = str(q[col].dropna().iloc[0]).strip()
            replacements = {
                "decahydronaphthalene": "decalin",
                "2,2,4-trimethylpentane": "isooctane",
                "tert-butyl": "t-butyl",
            }
            for old, new in replacements.items():
                name = re.sub(re.escape(old), new, name, flags=re.IGNORECASE)
            return name
    return str(smiles)


def display_name(name: str) -> str:
    """Compound label with the database capitals removed."""
    s = str(name).strip()
    if not s:
        return s
    if re.search(r"[A-Z]{3,}", s):
        s = s.lower()
    s = re.sub(r"^n-", "", s, flags=re.IGNORECASE)
    m = re.match(r"^((?:\(?(?:cis|trans|sec|tert|[EZ])\)?-)?(?:[\d,]+-)?)(.*)$",
                 s, flags=re.IGNORECASE)
    head, rest = m.group(1).lower(), m.group(2)
    head = re.sub(r"\b([ez])\b", lambda g: g.group(1).upper(), head)
    return head + (rest[:1].upper() + rest[1:] if rest else "")


# =============================================================================
# Physical reference (Andrade) of Figure 5
# =============================================================================


def andrade_curve_from_warm(warm_rows: pd.DataFrame):
    """Andrade line ln(eta) against 1/T (T in K), fitted to the given warm data points."""
    if len(warm_rows) < 2:
        raise ValueError("At least two warm data points are required for Andrade fitting")
    coef = np.polyfit(1.0 / warm_rows[T_COL].to_numpy(float),
                      warm_rows["y_true_log"].to_numpy(float), 1)
    return lambda T: np.polyval(coef, 1.0 / np.asarray(T, float))


# =============================================================================
# Figure 2: study design
# =============================================================================

def make_fig2_overview() -> None:
    """Figure 2: the five stages with the dataset (a, b) and the three
    splits (c-e). Double-column width; positions in inches from the top."""
    apply_style()
    df = load_df()
    man = load_manifest()

    W, H = DOUBLE_COL, 5.26
    fig = plt.figure(figsize=(W, H))

    def place(left, top, width, height):
        """Axes from a box given in inches, measured from the top-left."""
        return fig.add_axes([left / W, 1 - (top + height) / H,
                             width / W, height / H])

    ov = fig.add_axes([0, 0, 1, 1], zorder=5)
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")
    ov.patch.set_alpha(0)

    edge, neutral, dev_fc = "0.40", "#F8F8F8", "#EEF3F7"
    X0, X1 = 0.10, W - 0.10

    def bar(top, height, fc=neutral, x=X0, w=X1 - X0):
        ov.add_patch(FancyBboxPatch(
            (x, top), w, height,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fc, edgecolor=edge, linewidth=0.8))

    def arrow(xa, ya, xb, yb):
        ov.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", lw=0.85, color="0.44",
                                    mutation_scale=8, shrinkA=0, shrinkB=0))

    def text_width_in(t):
        fig.canvas.draw()
        return t.get_window_extent().width / fig.dpi

    T_FS, B_FS = 7.3, 6.4

    y_bar1, h_bar = 0.04, 0.21
    bar(y_bar1, h_bar)
    title = ov.text(0, y_bar1 + h_bar / 2, "1  Dataset curation", ha="left",
                    va="center", fontsize=T_FS, fontweight="bold", color="0.12")
    body = ov.text(0, y_bar1 + h_bar / 2,
                   "1,808 data points · 184 hydrocarbons", ha="left",
                   va="center", fontsize=B_FS, color="0.27")
    wt, wb, sep = text_width_in(title), text_width_in(body), 0.14
    xs0 = W / 2 - (wt + sep + wb) / 2
    title.set_x(xs0)
    body.set_x(xs0 + wt + sep)

    top_ab, h_ab = 0.66, 1.08
    ax_a = place(0.80, top_ab, 3.25, h_ab)
    ax_b = place(4.72, top_ab, 2.18, h_ab)

    for cls in CLASS_ORDER:
        d = df[df[CLASS_COL] == cls]
        if d.empty:
            continue
        ax_a.scatter(
            temp_display(d[T_COL]), d[TARGET_COL], s=9, marker=CLASS_MARK[cls],
            facecolor=class_face(cls), edgecolor="0.20", linewidth=0.22,
            alpha=0.55, rasterized=True)
    ax_a.set_yscale("log")
    ax_a.axvline(temp_display(COLD_K), color="0.38", ls="--", lw=0.8)
    ax_a.text(temp_display(COLD_K), 1.02, _cold_cut_text(),
              transform=ax_a.get_xaxis_transform(), ha="center", va="bottom",
              fontsize=6.3, color="0.42", clip_on=False)
    ax_a.set_xlabel(temp_axis_label(), labelpad=1.5)
    ax_a.set_ylabel(ETA_AXIS_LABEL, labelpad=2)
    panel_label(ax_a, "a")

    mols = df.drop_duplicates(MOL_COL).copy()
    mols["nC"] = mols[MOL_COL].map(carbon_count)
    xs = np.arange(int(mols.nC.min()), int(mols.nC.max()) + 1)
    bottom = np.zeros(len(xs), float)
    for cls in CLASS_ORDER:
        vals = (mols.loc[mols[CLASS_COL] == cls, "nC"].value_counts()
                .reindex(xs, fill_value=0).to_numpy())
        ax_b.bar(xs, vals, bottom=bottom, width=0.82,
                 facecolor=class_face(cls), edgecolor="white", linewidth=0.5)
        bottom += vals
    ax_b.set_xlabel("Carbon number, $C_n$", labelpad=1.5)
    ax_b.set_ylabel("Number of molecules", labelpad=2)
    ax_b.set_xticks(np.arange(xs.min(), xs.max() + 1, 2))
    panel_label(ax_b, "b")

    class_handles = []
    for cls in CLASS_ORDER:
        ncls = int(mols.loc[mols[CLASS_COL] == cls, MOL_COL].nunique())
        class_handles.append(
            Line2D([], [], marker=CLASS_MARK[cls], linestyle="", ms=4.6,
                   mfc=class_face(cls), mec="0.20", mew=0.35,
                   label=f"{CLASS_LABEL[cls]} ({ncls})"))
    fig.legend(handles=class_handles, loc="center", ncol=5,
               bbox_to_anchor=(0.5, 1 - 0.375 / H), fontsize=6.25,
               handletextpad=0.30, columnspacing=0.72, borderpad=0,
               borderaxespad=0)

    y_bar2 = 2.20
    arrow(W / 2, y_bar2 - 0.11, W / 2, y_bar2 - 0.005)
    bar(y_bar2, h_bar)
    yc = y_bar2 + h_bar / 2
    title2 = ov.text(0, yc, "2  Evaluation splits", ha="left", va="center",
                     fontsize=T_FS, fontweight="bold", color="0.12")
    lab_te = ov.text(0, yc, f"{TEST_LABEL} data points", ha="left",
                     va="center", fontsize=B_FS, color="0.27")
    lab_tr = ov.text(0, yc, f"{TRAIN_LABEL} data points", ha="left",
                     va="center", fontsize=B_FS, color="0.27")
    w2, wte, wtr = (text_width_in(title2), text_width_in(lab_te),
                    text_width_in(lab_tr))
    dot, gap_t, gap_g = 0.085, 0.07, 0.22     # inches: dot pitch, dot-text, group
    total = w2 + gap_g + 3 * dot + gap_t + wte + gap_g + dot + gap_t + wtr
    x = W / 2 - total / 2
    title2.set_x(x)
    x += w2 + gap_g
    for i, sp in enumerate(SPLITS):
        ov.plot([x + dot * (i + 0.5)], [yc], marker="o", ms=4.2,
                mfc=SPLIT_COLOR[sp], mec="none", ls="")
    x += 3 * dot + gap_t
    lab_te.set_x(x)
    x += wte + gap_g
    ov.plot([x + dot / 2], [yc], marker="o", ms=4.0, mfc="0.82", mec="none",
            ls="")
    x += dot + gap_t
    lab_tr.set_x(x)

    top_r, h_r, w_r, gap_r = 2.80, 1.40, 1.90, 0.20
    axes = [place(0.80 + i * (w_r + gap_r), top_r, w_r, h_r) for i in range(3)]
    order = (df.groupby(MOL_COL)
             .agg(cls=(CLASS_COL, "first"), medT=(T_COL, "median"))
             .reset_index())
    order["rank"] = order.cls.map({c: i for i, c in enumerate(CLASS_ORDER)})
    order = order.sort_values(["rank", "medT", MOL_COL]).reset_index(drop=True)
    ypos = {s: i for i, s in enumerate(order[MOL_COL])}
    T = temp_display(df[T_COL].to_numpy(float))
    Y = df[MOL_COL].map(ypos).to_numpy(float)

    mids, bounds = {}, []
    for cls in CLASS_ORDER:
        yy = order.index[order.cls == cls].to_numpy()
        if len(yy):
            mids[cls] = float((yy.min() + yy.max()) / 2)
            bounds.append(float(yy.max() + 0.5))
    bounds = bounds[:-1]

    ex_layout = {
        INTERP_SPLIT: dict(text=(0.55, 0.52), img=(0.87, 0.17)),
        COLD_SPLIT: dict(text=(0.50, 0.76), img=(0.85, 0.52)),
        STRUCT_SPLIT: dict(text=(0.50, 0.37), img=(0.87, 0.13)),
    }

    for ax, sp, letter in zip(axes, SPLITS, "cde"):
        hold = np.zeros(len(df), bool)
        hold[man[sp][1]] = True
        for smi, g in df.groupby(MOL_COL):
            yy = ypos[smi]
            ax.plot([temp_display(g[T_COL].min()), temp_display(g[T_COL].max())],
                    [yy, yy], color="0.92", lw=0.34, zorder=0)
        for b in bounds:
            ax.axhline(b, color="0.83", lw=0.50, zorder=0)
        if sp == COLD_SPLIT:
            train = (~hold) & (df[T_COL].to_numpy() >= COLD_K)
        else:
            train = ~hold
        ax.scatter(T[train], Y[train], s=3.0, facecolor="0.82",
                   edgecolor="none", rasterized=True, zorder=1)
        ax.scatter(T[hold], Y[hold], s=5.2, facecolor=SPLIT_COLOR[sp],
                   edgecolor="none", rasterized=True, zorder=2)
        ax.set_ylim(-1, len(order))
        try:
            title_col = format(min(float(SPLIT_COLOR[sp]), 0.30), ".2f")
        except ValueError:
            title_col = SPLIT_COLOR[sp]
        n_mol = df.iloc[man[sp][1]][MOL_COL].nunique()
        ax.text(0.5, 1.115, REGIME_LABEL[sp], transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7.7, color=title_col)
        ax.text(0.5, 1.015, f"{hold.sum()} data points · {n_mol} molecules",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.0, color="0.45")

        smi, name = SPLIT_EXAMPLES[sp]
        if smi not in ypos:
            raise KeyError(f"Fig. 2 example molecule {name!r} ({smi}) "
                           "is not in the dataset")
        mask = (df[MOL_COL] == smi).to_numpy()
        yy = ypos[smi]
        n_test, n_tot = int((mask & hold).sum()), int(mask.sum())
        if sp == INTERP_SPLIT:
            gloss = (f"one line = one molecule\n"
                     f"{n_test} of {n_tot} data points: {TEST_LABEL}")
        elif sp == COLD_SPLIT:
            gloss = (f"cold data points: {TEST_LABEL}\n"
                     f"warm data points: {TRAIN_LABEL}")
        else:
            gloss = (f"all {n_tot} data points: {TEST_LABEL}\n"
                     f"molecule never in {TRAIN_LABEL}")
        anchor_x = float(T[mask & hold].max())
        lay = ex_layout[sp]
        ax.annotate(f"{name[0].upper()}{name[1:]}\n{gloss}",
                    xy=(anchor_x, yy), xycoords="data",
                    xytext=lay["text"], textcoords="axes fraction",
                    ha="left", va="center", fontsize=5.3, color="0.15",
                    linespacing=1.25,
                    bbox=dict(facecolor="white", edgecolor="0.72",
                              linewidth=0.4, alpha=1.0,
                              boxstyle="round,pad=0.25"),
                    arrowprops=dict(arrowstyle="-", lw=0.55, color="0.35",
                                    shrinkA=2, shrinkB=1),
                    zorder=20)
        ab = AnnotationBbox(OffsetImage(mol_image(smi), zoom=0.055),
                            lay["img"], xycoords="axes fraction",
                            frameon=True, pad=0.15, zorder=21,
                            bboxprops=dict(facecolor="white", edgecolor="0.72",
                                           linewidth=0.4, alpha=1.0,
                                           boxstyle="round,pad=0.2"))
        ax.add_artist(ab)

        if ax is axes[0]:
            ax.set_yticks([mids[c] for c in CLASS_ORDER if c in mids])
            ax.set_yticklabels([CLASS_LABEL[c] for c in CLASS_ORDER if c in mids],
                               fontsize=6.6)
            ax.tick_params(axis="y", length=0, pad=3)
            ax.set_ylabel(f"{len(order)} molecules, one line each",
                          fontsize=6.6, labelpad=2)
        else:
            ax.set_yticks([])
        panel_label(ax, letter)
    axes[1].set_xlabel(temp_axis_label(), labelpad=1.5)

    y_s, h_s, a_w = 4.72, 0.50, 0.17
    b_w = (X1 - X0 - 2 * a_w) / 3
    xb = [X0 + i * (b_w + a_w) for i in range(3)]
    y_br, tick = y_s - 0.115, 0.04
    x_l = 0.80
    x_r = 0.80 + 3 * w_r + 2 * gap_r
    ov.plot([x_l, x_l, x_r, x_r], [y_br - tick, y_br, y_br, y_br - tick],
            color="0.44", lw=0.85, solid_capstyle="butt",
            solid_joinstyle="miter")
    arrow(xb[0] + b_w / 2, y_br, xb[0] + b_w / 2, y_s - 0.005)

    def stage(i, title, lines, fc=neutral):
        bar(y_s, h_s, fc=fc, x=xb[i], w=b_w)
        ov.text(xb[i] + b_w / 2, y_s + 0.045, title, ha="center", va="top",
                fontsize=T_FS, fontweight="bold", color="0.12")
        return ov.text(xb[i] + b_w / 2, y_s + 0.20, "\n".join(lines),
                       ha="center", va="top", fontsize=6.1, color="0.27",
                       linespacing=1.30)

    stage(0, "3  Model development",
          ["Feature selection + hyperparameter tuning",
           "Development pool only · no test data"], fc=dev_fc)
    stage(1, "4  Training",
          ["Each model trained per split",
           "Ridge · KNN · RF · CatBoost · GP · MLP"])
    stage(2, "5  Evaluation",
          ["Internal: test set of each split",
           "External: published dataset, no retraining"])
    for i in (0, 1):
        arrow(xb[i] + b_w + 0.012, y_s + h_s / 2,
              xb[i + 1] - 0.012, y_s + h_s / 2)

    save(fig, "fig2_overview")



def regression_metrics(sub: pd.DataFrame) -> Dict[str, float]:
    """MAE_log and R2_log (on ln eta), AARD (%) and counts for one set of data points."""
    if sub.empty:
        return {"mae_log": np.nan, "aard": np.nan, "r2_log": np.nan,
                "n_rows": 0, "n_mol": 0}
    yt = sub["y_true_log"].to_numpy(float)
    yp = sub["y_pred_log"].to_numpy(float)
    y = np.exp(yt)
    p = np.exp(yp)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1.0 - np.sum((yp - yt) ** 2) / ss_tot if ss_tot > 0 else np.nan
    return {
        "mae_log": float(np.mean(np.abs(yp - yt))),
        "aard": float(100.0 * np.mean(np.abs(p - y) / y)),
        "r2_log": float(r2),
        "n_rows": int(len(sub)),
        "n_mol": int(sub[MOL_COL].nunique()),
    }


def _parity_limits(subsets: Sequence[pd.DataFrame], pad: float = 1.12) -> Tuple[float, float]:
    vals = []
    for d in subsets:
        if d is None or d.empty:
            continue
        vals.extend(np.exp(d["y_true_log"].to_numpy(float)))
        vals.extend(np.exp(d["y_pred_log"].to_numpy(float)))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if not len(vals):
        return 0.1, 10.0
    lo = vals.min() / pad
    hi = vals.max() * pad
    dlo = 10 ** np.floor(np.log10(lo))
    dhi = 10 ** np.ceil(np.log10(hi))
    if dhi / dlo <= 1e5:
        lo, hi = dlo, dhi
    return float(lo), float(hi)


def draw_parity(ax, sub: pd.DataFrame, *, color="0.25", marker="o",
                limits: Tuple[float, float] | None = None,
                class_markers: bool = False, metric_box: bool = True,
                title: str | None = None, filled: bool = True,
                open_mask: pd.Series | None = None,
                size: float = 17.0) -> Dict[str, float]:
    """Predicted versus measured viscosity (mPa·s) on log-log axes.

    With `class_markers` the chemical class sets the marker shape. `open_mask`
    (boolean, aligned with `sub`) draws the flagged data points as open
    markers. `size` is the marker area in points squared.
    """
    if limits is None:
        limits = _parity_limits([sub])
    lo, hi = limits
    xx = np.geomspace(lo, hi, 300)
    ax.plot(xx, xx, color="0.18", lw=0.9, zorder=1)

    def _scatter(d, mk, fill):
        if d.empty:
            return
        if fill:
            fc, ec, lw = color, "white", 0.30
        else:
            fc, ec, lw = "none", color, 0.75
        ax.scatter(np.exp(d.y_true_log), np.exp(d.y_pred_log),
                   s=size, marker=mk, facecolor=fc, edgecolor=ec,
                   linewidth=lw, alpha=0.74, zorder=2)

    def _scatter_group(d, mk):
        if open_mask is None:
            _scatter(d, mk, filled)
            return
        is_open = open_mask.reindex(d.index).fillna(False).astype(bool)
        _scatter(d[~is_open], mk, filled)
        _scatter(d[is_open], mk, False)

    if class_markers and CLASS_COL in sub.columns:
        present = list(pd.unique(sub[CLASS_COL].astype(str)))
        ordered = ([c for c in ALL_CLASSES if c in present] +
                   [c for c in present if c not in ALL_CLASSES])
        for cls in ordered:
            _scatter_group(sub[sub[CLASS_COL] == cls], CLASS_MARK.get(cls, "o"))
    else:
        _scatter_group(sub, marker)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Measured viscosity, $\eta$ (mPa$\cdot$s)")
    ax.set_ylabel(r"Predicted viscosity, $\eta$ (mPa$\cdot$s)")
    if title:
        ax.set_title(title, pad=4)

    met = regression_metrics(sub)
    if metric_box:
        r2txt = "n/a" if not np.isfinite(met["r2_log"]) else f"{met['r2_log']:.3f}"
        metric_text = (f"{MAE_LOG_LABEL} = {met['mae_log']:.3f}\n"
                       f"AARD = {met['aard']:.1f}%\n"
                       f"$R^2_{{\\mathrm{{log}}}}$ = {r2txt}")
        ax.text(0.045, 0.870, metric_text,
                transform=ax.transAxes, va="top", ha="left", fontsize=FS_MIN,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.82",
                          lw=0.45, alpha=0.93))
    return met


def _class_legend_handles(color="0.35", classes: Sequence[str] = None):
    if classes is None:
        classes = CLASS_ORDER
    return [Line2D([], [], marker=CLASS_MARK.get(c, "o"), linestyle="", ms=4.8,
                   markerfacecolor=color, markeredgecolor="white",
                   markeredgewidth=0.35, label=CLASS_LABEL.get(c, str(c)))
            for c in classes]


# =============================================================================
# Figure 3: internal parity across the three splits
# =============================================================================


def make_fig3_performance() -> None:
    """Figure 3: parity of the model shown in the single-model figures on the
    three test sets."""
    apply_style()
    resid = load_resid(test_only=True)
    wh = workhorse(resid)
    dwh = resid[resid.model == wh]
    lims = _parity_limits([dwh[dwh.split == sp] for sp in SPLITS])

    fig = plt.figure(figsize=(DOUBLE_COL, 2.45))
    gs = fig.add_gridspec(
        1, 3,
        left=0.085, right=0.985,
        bottom=0.20, top=0.82,
        wspace=0.22
    )

    for k, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs[0, k])
        d = dwh[dwh.split == sp]
        draw_parity(
            ax, d, color=SPLIT_COLOR[sp], limits=lims,
            class_markers=True, title=REGIME_LABEL[sp]
        )
        ax.title.set_color(SPLIT_COLOR[sp])
        if k:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        panel_label(ax, chr(97 + k), PANEL_INSET_PT)

    fig.legend(handles=_class_legend_handles(color="0.42"),
               loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.995),
               fontsize=FS_MIN, handletextpad=0.28, columnspacing=0.85)

    save(fig, "fig3_performance")


# =============================================================================
# Figure 4: effect of the descriptor-temperature products
# =============================================================================


def _fig4_table_and_slices(K: int = ABLATION_K):
    """MAE_log per model and split with and without the descriptor-temperature
    products (product-free comparison with `K` features), and the cold test
    set predictions of the model drawn in panels b and c."""
    main = load_resid(test_only=True)
    noc = load_resid_ablation(K, test_only=True)

    rows = []
    for m in MODEL_ORDER:
        for sp in SPLITS:
            a = regression_metrics(main[(main.model == m) & (main.split == sp)])
            b = regression_metrics(noc[(noc.model == m) & (noc.split == sp)])
            rows.append({"model": m, "split": sp,
                         "mae_with": a["mae_log"],
                         "mae_without": b["mae_log"]})
    tab = pd.DataFrame(rows)

    show = FIG4_SHOWCASE_MODEL
    if show not in set(main["model"]) or show not in set(noc["model"]):
        raise AssertionError(f"Figure 4 showcase model {show!r} is missing")
    d_with = main[(main.model == show) & (main.split == COLD_SPLIT)]
    d_without = noc[(noc.model == show) & (noc.split == COLD_SPLIT)]
    return tab, show, d_with, d_without


def _fig4_draw_effect(ax, tab, ms=3.8):
    """MAE_log per model and split: open marker without the products,
    filled marker with them, joined by a line in the split colour."""
    offsets = {INTERP_SPLIT: 0.26, COLD_SPLIT: 0.0, STRUCT_SPLIT: -0.26}
    for i, m in enumerate(MODEL_ORDER):
        y0 = float(len(MODEL_ORDER) - 1 - i)
        if i:
            ax.axhline(y0 + 0.5, color="0.90", lw=0.6, zorder=0)
        for sp in SPLITS:
            r = tab[(tab.model == m) & (tab.split == sp)].iloc[0]
            y = y0 + offsets[sp]
            col = SPLIT_COLOR[sp]
            ax.plot([r.mae_without, r.mae_with], [y, y],
                    color=col, lw=1.0, solid_capstyle="round", zorder=2)
            ax.plot([r.mae_with], [y], marker="o", ms=ms, mfc=col,
                    mec="none", lw=0, zorder=3)
            ax.plot([r.mae_without], [y], marker="o", ms=ms, mfc="white",
                    mec=col, mew=0.9, lw=0, zorder=3.1)
    ax.set_yticks(np.arange(len(MODEL_ORDER), dtype=float))
    ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER[::-1]],
                       fontsize=FS_MIN)
    ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
    hi = float(tab[["mae_with", "mae_without"]].to_numpy().max())
    ax.set_xlim(0.0, hi * 1.06)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"{MAE_LOG_LABEL} per data point")

    handles = [
        Line2D([], [], marker="o", lw=0, ms=ms, mfc="white", mec="0.35",
               mew=0.9, label="without products"),
        Line2D([], [], marker="o", lw=0, ms=ms, mfc="0.35", mec="none",
               label="with products"),
    ] + [Line2D([], [], color=SPLIT_COLOR[sp], lw=1.4,
                label=REGIME_LABEL[sp]) for sp in SPLITS]
    ax.legend(handles=handles, loc="lower right", fontsize=FS_MIN,
              handlelength=1.4, handletextpad=0.45, labelspacing=0.20,
              borderpad=0.30, borderaxespad=0.2, frameon=True, framealpha=0.9,
              edgecolor="0.85")


def _fig4_parity_pair(fig, slots, d_with, d_without, show) -> None:
    """Panels b and c: cold test set parity without (open) and with (filled)
    the products, on shared axes."""
    lims = _parity_limits([d_with, d_without])
    comparisons = [(d_without, "Without descriptor-temperature\nproducts", False),
                   (d_with, "With descriptor-temperature\nproducts", True)]
    for i, (d, head, filled) in enumerate(comparisons):
        ax = fig.add_subplot(slots[i])
        draw_parity(ax, d, color=SPLIT_COLOR[COLD_SPLIT], limits=lims,
                    class_markers=True, filled=filled, metric_box=True)
        ax.set_title(head, fontsize=FS_MIN, pad=4)
        if i:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        model_note(ax, show, COLD_SPLIT)
        panel_label(ax, chr(98 + i), PANEL_INSET_PT)


def _fig4_wide(tab, show, d_with, d_without):
    """Figure 4, double column: (a) effect chart, (b, c) parity pair."""
    fig = plt.figure(figsize=(DOUBLE_COL, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.0, 1.0], left=0.075,
                          right=0.978, bottom=0.185, top=0.88, wspace=0.30)
    axh = fig.add_subplot(gs[0, 0])
    _fig4_draw_effect(axh, tab)
    panel_label(axh, "a", PANEL_INSET_PT)
    _fig4_parity_pair(fig, [gs[0, 1], gs[0, 2]], d_with, d_without, show)
    return fig


def make_fig4_ablation() -> None:
    """Figure 4: effect of the descriptor-temperature products."""
    apply_style()
    save(_fig4_wide(*_fig4_table_and_slices()), "fig4_products")


# =============================================================================
# Figure 5: cold test set at the jet-fuel specification temperatures
# =============================================================================


ANDRADE_MARK = "^"


# Temperature windows of the cold test set, bounded by the jet-fuel
# specification temperatures -20 and -40 degC (253.15 and 233.15 K), listed
# warm to cold. Temperatures are rounded to 0.01 K before the comparison; a
# data point at a boundary counts in the colder window. The labels are in
# degC for any display unit.
WINDOW_EDGES_K = (253.15, 233.15)
WINDOW_TICKLABELS = ["above $-$20 °C", "$-$20 °C to above $-$40 °C",
                     "$-$40 °C and below"]
WINDOW_SIZES = (48, 34, 26)
WINDOW_MAE_LOG = {
    "Ridge":    (0.088, 0.176, 0.258),
    "KNN":      (0.162, 0.403, 0.326),
    "RF":       (0.075, 0.249, 0.291),
    "CatBoost": (0.096, 0.221, 0.169),
    "GP":       (0.055, 0.148, 0.112),
    "MLP":      (0.037, 0.134, 0.293),
    "Andrade":  (0.092, 0.135, 0.273),
}


def _window_bin(temperature: pd.Series) -> pd.Series:
    """Window index 0-2 (warm to cold) of each temperature in K.

    Temperatures are rounded to 0.01 K first; a data point at a boundary
    counts in the colder window."""
    t = pd.Series(temperature, dtype=float).round(2)
    warm_edge, cold_edge = WINDOW_EDGES_K
    return pd.Series(np.where(t > warm_edge, 0, np.where(t > cold_edge, 1, 2)),
                     index=t.index)


def _check_windows(one_model: pd.DataFrame) -> pd.Series:
    """Check the number of cold test data points per window against
    `WINDOW_SIZES` and return the counts."""
    n_expected = int(sum(WINDOW_SIZES))
    if len(one_model) != n_expected:
        raise AssertionError(
            f"{len(one_model)} Cold split test data points for one model; "
            f"expected {n_expected}")
    counts = (_window_bin(one_model[T_COL]).value_counts()
              .reindex(range(len(WINDOW_SIZES)), fill_value=0).sort_index())
    if tuple(int(v) for v in counts) != WINDOW_SIZES:
        raise AssertionError(
            f"window sizes {[int(v) for v in counts]} != expected "
            f"{list(WINDOW_SIZES)}")
    return counts


def _andrade_point_errors(allr: pd.DataFrame, wh: str) -> pd.DataFrame:
    """Andrade prediction (ln eta) and absolute error for each cold test data
    point, from the warm training data points of the same molecule."""
    tr = allr[(allr.split == COLD_SPLIT) & (allr.partition == "train")
              & (allr.model == wh)]
    te = allr[(allr.split == COLD_SPLIT) & (allr.partition == "test")
              & (allr.model == wh)]
    frames = []
    for smi, g in te.groupby(MOL_COL):
        fn = andrade_curve_from_warm(tr[tr[MOL_COL] == smi])
        d = g[[MOL_COL, T_COL, CLASS_COL, "y_true_log"]].copy()
        d["andrade_pred_log"] = fn(d[T_COL].to_numpy(float))
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out["andrade_abs_err_log"] = np.abs(out.y_true_log - out.andrade_pred_log)
    return out


FIG5_FAMILIES = ("alkane", "cycloalkane", "aromatic")
FIG5_NAME_SIZE = 7.6
FIG5_NAME_GREY = "0.30"
FIG5_REFERENCE_LINE = dict(color="0.18", lw=0.9)
FIG5_LIGHT_RULE = dict(color="0.90", lw=0.6)
FIG5_MODEL_GREY = "0.62"
FIG5_ANDRADE_DARK = "0.25"
FIG5_MOLECULE_LINE = dict(color="#c4c4c4", lw=FIG5_LIGHT_RULE["lw"])
FIG5_SMALL_LABEL = dict(fontsize=6.6, color="0.45")
FIG5_MARKER_SIZE = {"circle": 4.6, "circle_emphasis": 5.8,
                    "triangle": 4.8, "triangle_emphasis": 6.4}
FIG5_MARKER_EDGE = {"filled": 0.3, "open": 0.7}
WINDOW_TINT = ("white", "0.955", "0.90")
FIG5_RATIO_TICKS = (0.4, 0.6, 1.0, 1.5)
FIG5_TEMPERATURE_TICKS_K = tuple(round(COLD_K - 20.0 * i, 2) for i in range(5, -1, -1))


def _plain_tick(value: float, _pos=None) -> str:
    """Tick label with one decimal; zero is '0'."""
    if abs(value) < 5e-10:
        return "0"
    return f"{value:.1f}".replace("-", MINUS)


def _ratio_tick(value: float, _pos=None) -> str:
    """Tick label of the ratio axis."""
    return f"{value:g}"


def _temperature_tick(value: float, _pos=None) -> str:
    """Temperature tick label: two decimals in K, whole degrees in degC."""
    if TEMP_UNIT == "C":
        return f"{value:.0f}".replace("-", MINUS)
    return f"{value:.2f}"


def _temperature_text(kelvin: float) -> str:
    """Temperature in K as text in the display unit."""
    if TEMP_UNIT == "C":
        return f"{kelvin - 273.15:.0f} °C".replace("-", MINUS)
    return f"{kelvin:.2f} K"


def _window_titles() -> List[str]:
    """The three windows as conditions on T, warm to cold. A window is closed
    at its warm end."""
    warm, cold = (_temperature_text(edge) for edge in WINDOW_EDGES_K)
    leq = "\N{LESS-THAN OR EQUAL TO}"
    return [f"$T$ > {warm}", f"{cold} < $T$ {leq} {warm}", f"$T$ {leq} {cold}"]


def make_fig5_depth() -> None:
    """Figure 5: cold test set at the jet-fuel specification temperatures
    -40 degC (233.15 K) and -20 degC (253.15 K).

    Panels a-f: ratio of predicted to measured viscosity of each cold test
    data point against T, one row per chemical class; left column the model
    shown in the single-model figures, right column the Andrade reference.
    Panel g: MAE_log of the six models and Andrade in the three windows.
    Windows: boundaries 253.15 and 233.15 K; a data point at a boundary counts
    in the colder window. The function checks the window sizes, the class
    rows, the panel g values against `WINDOW_MAE_LOG`, and that the mean of
    |ln ratio| of panels a-f equals the panel g value.
    """
    apply_style()
    allr = load_resid(test_only=False)
    wh = workhorse(allr[allr.partition == "test"])
    n_win = len(WINDOW_SIZES)

    te = allr[(allr.split == COLD_SPLIT) & (allr.partition == "test")].copy()
    te["window"] = _window_bin(te[T_COL])
    gp = te[te.model == wh].copy()
    window_counts = _check_windows(gp)
    # ln(predicted / measured); the panels draw the ratio.
    gp["deviation"] = gp.y_pred_log - gp.y_true_log
    andr = _andrade_point_errors(allr, wh)
    andr["window"] = _window_bin(andr[T_COL])
    andr["deviation"] = andr.andrade_pred_log - andr.y_true_log
    series = {MODEL_SHORT[wh]: gp, "Andrade": andr}

    def data_points(d: pd.DataFrame) -> list:
        return sorted(zip(d[MOL_COL].astype(str), d[T_COL].astype(float).round(2)))

    if data_points(gp) != data_points(andr):
        raise AssertionError("the model and the Andrade reference are not "
                             "scored on the same data points")
    class_counts = {}
    for name, d in series.items():
        if not np.isfinite(d["deviation"].to_numpy(float)).all():
            raise AssertionError(f"{name}: a deviation is not finite")
        present = set(d[CLASS_COL].astype(str))
        if present != set(FIG5_FAMILIES):
            raise AssertionError(
                f"{name}: Cold split test classes {sorted(present)} != the "
                f"rows of the figure {sorted(FIG5_FAMILIES)}")
        tab = (pd.crosstab(d[CLASS_COL].astype(str), d["window"])
               .reindex(index=list(FIG5_FAMILIES), columns=range(n_win),
                        fill_value=0))
        if tuple(int(v) for v in tab.sum(axis=0)) != WINDOW_SIZES:
            raise AssertionError(
                f"{name}: the class rows hold {[int(v) for v in tab.sum(axis=0)]} "
                f"data points per window; expected {list(WINDOW_SIZES)}")
        class_counts[name] = tab
    if not class_counts[MODEL_SHORT[wh]].equals(class_counts["Andrade"]):
        raise AssertionError("the model and the Andrade reference do not "
                             "cover the same data points per class and window")
    per_molecule = gp.groupby([gp[CLASS_COL].astype(str), gp[MOL_COL]]).size()
    molecules = {fam: int(len(per_molecule.loc[fam])) for fam in FIG5_FAMILIES}
    with_line = {fam: int((per_molecule.loc[fam] >= 2).sum()) for fam in FIG5_FAMILIES}

    row_names = [MODEL_SHORT[m] for m in MODEL_ORDER] + ["Andrade"]
    values = {MODEL_SHORT[m]: (te[te.model == m].groupby("window")["abs_err_log"]
                               .mean().reindex(range(n_win)))
              for m in MODEL_ORDER}
    values["Andrade"] = (andr.groupby("window")["andrade_abs_err_log"].mean()
                         .reindex(range(n_win)))
    for name in row_names:
        for lab, v, expected in zip(WINDOW_TICKLABELS, values[name],
                                    WINDOW_MAE_LOG[name]):
            if not abs(float(v) - expected) <= 0.0005 + 1e-9:
                raise AssertionError(
                    f"panel g, {name}, window '{lab}': MAE_log {float(v):.5f} "
                    f"does not round to the tabulated {expected:.3f}")
    for name, d in series.items():
        drawn = d["deviation"].abs().groupby(d["window"]).mean().reindex(range(n_win))
        if not np.allclose(drawn.to_numpy(float), values[name].to_numpy(float),
                           rtol=0.0, atol=1e-12):
            raise AssertionError(
                f"{name}: the mean of |ln ratio| of panels a-f differs from "
                "the panel g value in at least one window")

    print("fig5 self-check, data points per class row and window "
          "(-40 C and below | -20 C to above -40 C | above -20 C):")
    for fam in FIG5_FAMILIES:
        row = class_counts["Andrade"].loc[fam]
        print(f"  {CLASS_LABEL[fam]:13s} "
              + " | ".join(f"{int(row[k]):2d}" for k in range(n_win)[::-1])
              + f"  (row total {int(row.sum())}; {molecules[fam]} molecules, "
              f"{with_line[fam]} with a line)")
    print("  all           "
          + " | ".join(f"{int(window_counts[k]):2d}" for k in range(n_win)[::-1])
          + f"  (asserted {list(WINDOW_SIZES)[::-1]})")
    print("fig5 self-check, panel g per-data-point MAE_log, same window order:")
    for name in row_names:
        print(f"  {name:9s} "
              + " | ".join(f"{float(values[name].iloc[k]):.3f}" for k in range(n_win)[::-1])
              + "  (asserted "
              + " | ".join(f"{e:.3f}" for e in WINDOW_MAE_LOG[name][::-1]) + ")")

    fig_height = 4.60
    fig = plt.figure(figsize=(DOUBLE_COL, fig_height))
    page_w, page_h = DOUBLE_COL * 72.0, fig_height * 72.0

    def place(left, top, width, height, **kwargs):
        return fig.add_axes([left / page_w, 1.0 - (top + height) / page_h,
                             width / page_w, height / page_h], **kwargs)

    x_left, x_right = 59.0, 491.0
    col_gap = 11.0
    row_top, row_height, row_gap = 25.0, 52.0, 5.5
    g_top, g_height, g_gap = 239.0, 60.0, 6.0
    name_left = 6.5
    ylabel_right = 33.0
    xlabel_drop = 16.5
    title_pad = 11.0
    edge_margin = 6.0
    clearance = 2.0
    marker_reach = (max(FIG5_MARKER_SIZE["circle"], FIG5_MARKER_SIZE["triangle"])
                    + max(FIG5_MARKER_EDGE.values())) / 2.0

    model_mark = dict(ls="none", marker="o", mec="white",
                      mew=FIG5_MARKER_EDGE["filled"])
    gp_mark = dict(model_mark, mfc=SPLIT_COLOR[COLD_SPLIT])
    andrade_mark = dict(ls="none", marker=ANDRADE_MARK, mfc="none",
                        mec=FIG5_ANDRADE_DARK, mew=FIG5_MARKER_EDGE["open"])
    point_mark = {MODEL_SHORT[wh]: dict(gp_mark, ms=FIG5_MARKER_SIZE["circle"]),
                  "Andrade": dict(andrade_mark, ms=FIG5_MARKER_SIZE["triangle"])}
    title_colour = {MODEL_SHORT[wh]: SPLIT_COLOR[COLD_SPLIT],
                    "Andrade": FIG5_ANDRADE_DARK}

    n_col = len(series)
    col_width = (x_right - x_left - (n_col - 1) * col_gap) / n_col
    panels, cells, letters = [], [], []
    for r, fam in enumerate(FIG5_FAMILIES):
        for c, name in enumerate(series):
            ax = place(x_left + c * (col_width + col_gap),
                       row_top + r * (row_height + row_gap), col_width, row_height,
                       sharex=panels[0] if panels else None,
                       sharey=panels[0] if panels else None)
            letters.append(panel_label(ax, chr(97 + len(panels)), PANEL_INSET_PT))
            panels.append(ax)
            cells.append((r, c, fam, name))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    letter_right = letter_depth = 0.0
    for ax, letter in zip(panels, letters):
        frame = ax.get_window_extent(renderer)
        backing = letter.get_bbox_patch().get_window_extent(renderer)
        letter_right = max(letter_right, (backing.x1 - frame.x0) / px)
        letter_depth = max(letter_depth, (frame.y1 - backing.y0) / px)


    t_cold = float(gp[T_COL].min())
    first_room = letter_right + clearance + marker_reach
    k_per_pt = (COLD_K - t_cold) / (col_width - first_room - edge_margin)
    xlim = (t_cold - first_room * k_per_pt, COLD_K + edge_margin * k_per_pt)


    dev_all = np.concatenate([d["deviation"].to_numpy(float) for d in series.values()])
    dev_lo, dev_hi = float(dev_all.min()), float(dev_all.max())
    edge_room = marker_reach + clearance
    needs = [(dev_hi, edge_room), (0.0, letter_depth + clearance),
             (float(np.log(max(FIG5_RATIO_TICKS))), clearance)]
    unit_per_pt = max((v - dev_lo) / (row_height - edge_room - above)
                      for v, above in needs)
    ylim = (float(np.exp(dev_lo - edge_room * unit_per_pt)),
            float(np.exp(dev_lo + (row_height - edge_room) * unit_per_pt)))
    if not (ylim[0] < min(FIG5_RATIO_TICKS) and max(FIG5_RATIO_TICKS) < ylim[1]):
        raise AssertionError(
            f"the ratio axis {ylim[0]:.2f} to {ylim[1]:.2f} does not hold its "
            f"ticks {FIG5_RATIO_TICKS}")
    if not set(WINDOW_EDGES_K) <= set(FIG5_TEMPERATURE_TICKS_K):
        raise AssertionError("a window boundary does not stand on a tick of "
                             "the temperature axis")
    print(f"fig5 self-check, ratio axis {ylim[0]:.2f} to {ylim[1]:.2f} and "
          f"temperature axis {xlim[0]:.0f} to {xlim[1]:.0f} K in the six panels, "
          "set from the data")

    for ax, (r, c, fam, name) in zip(panels, cells):
        for k, lo, hi in ((2, xlim[0], WINDOW_EDGES_K[1]),
                          (1, WINDOW_EDGES_K[1], WINDOW_EDGES_K[0])):
            ax.axvspan(temp_display(lo), temp_display(hi),
                       facecolor=WINDOW_TINT[k], edgecolor="none", zorder=0)
        q = series[name]
        q = q[q[CLASS_COL].astype(str) == fam]
        for _, one in q.groupby(MOL_COL):
            if len(one) < 2:
                continue
            one = one.sort_values(T_COL)
            ax.plot(temp_display(one[T_COL].to_numpy(float)),
                    np.exp(one["deviation"].to_numpy(float)),
                    ls="-", marker="None", zorder=0.5, **FIG5_MOLECULE_LINE)
        ax.axhline(1.0, color=plt.rcParams["ytick.color"],
                   lw=plt.rcParams["ytick.major.width"], zorder=1)
        for edge in WINDOW_EDGES_K:
            ax.axvline(temp_display(edge), zorder=1.5, **FIG5_REFERENCE_LINE)
        ax.plot(temp_display(q[T_COL].to_numpy(float)),
                np.exp(q["deviation"].to_numpy(float)), zorder=3, **point_mark[name])
        ax.tick_params(axis="both", labelsize=FS_MIN)
        ax.tick_params(axis="x", labelbottom=(r == len(FIG5_FAMILIES) - 1))
        ax.tick_params(axis="y", labelleft=(c == 0))
    first = panels[0]
    first.set_yscale("log")
    first.set_xlim(temp_display(xlim[0]), temp_display(xlim[1]))
    first.set_ylim(*ylim)
    first.xaxis.set_major_locator(mticker.FixedLocator(
        [temp_display(t) for t in FIG5_TEMPERATURE_TICKS_K]))
    first.xaxis.set_major_formatter(mticker.FuncFormatter(_temperature_tick))
    first.yaxis.set_major_locator(mticker.FixedLocator(FIG5_RATIO_TICKS))
    first.yaxis.set_major_formatter(mticker.FuncFormatter(_ratio_tick))
    first.yaxis.set_minor_locator(mticker.NullLocator())

    for ax, name in zip(panels[:n_col], series):
        ax.set_title(name, fontweight="bold", color=title_colour[name], pad=title_pad)
        for edge in WINDOW_EDGES_K:
            ax.annotate(f"{MINUS}{COLD_K - edge:.0f} °C",
                        xy=(temp_display(edge), 1.0),
                        xycoords=ax.get_xaxis_transform(),
                        xytext=(0.0, clearance), textcoords="offset points",
                        ha="center", va="bottom", **FIG5_SMALL_LABEL)

    for r, fam in enumerate(FIG5_FAMILIES):
        centre = row_top + r * (row_height + row_gap) + row_height / 2.0
        fig.text(name_left / page_w, 1.0 - centre / page_h, CLASS_LABEL[fam],
                 ha="left", va="center", rotation=90, fontsize=FIG5_NAME_SIZE,
                 color=FIG5_NAME_GREY, fontweight="bold")
    middle_left = panels[(len(FIG5_FAMILIES) // 2) * n_col]
    middle_left.set_ylabel(RATIO_LABEL)
    middle_left.yaxis.set_label_coords(-(x_left - ylabel_right) / col_width, 0.5)
    bottom_left = panels[-n_col]
    bottom_left.set_xlabel(temp_axis_label())
    bottom_left.xaxis.set_label_coords((x_right - x_left) / 2.0 / col_width,
                                       -xlabel_drop / row_height)

    g_width = (x_right - x_left - (n_win - 1) * g_gap) / n_win
    x_max = max(float(v.max()) for v in values.values())
    titles = _window_titles()
    subs = []
    for j, k in enumerate(range(n_win)[::-1]):
        ax = place(x_left + j * (g_width + g_gap), g_top, g_width, g_height,
                   sharex=subs[0] if subs else None)
        subs.append(ax)
        tinted = WINDOW_TINT[k] != "white"
        ax.set_facecolor(WINDOW_TINT[k])
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="white" if tinted else FIG5_LIGHT_RULE["color"],
                      lw=FIG5_LIGHT_RULE["lw"])
        for i, name in enumerate(row_names):
            y = float(len(row_names) - 1 - i)
            v = float(values[name].iloc[k])
            if name == "Andrade":
                ax.plot([v], [y], ms=FIG5_MARKER_SIZE["triangle_emphasis"],
                        zorder=3, **andrade_mark)
            elif name == MODEL_SHORT[wh]:
                ax.plot([v], [y], ms=FIG5_MARKER_SIZE["circle_emphasis"],
                        zorder=3, **gp_mark)
            else:
                ax.plot([v], [y], ms=FIG5_MARKER_SIZE["circle"],
                        mfc=FIG5_MODEL_GREY, zorder=3, **model_mark)
        ax.set_yticks(np.arange(len(row_names), dtype=float))
        ax.set_yticklabels(row_names[::-1], fontsize=FS_MIN)
        ax.set_ylim(-0.55, len(row_names) - 0.45)
        ax.tick_params(axis="y", length=0, labelleft=(j == 0))
        ax.tick_params(axis="x", labelsize=FS_MIN)
        ax.set_title(f"{titles[k]}  ($n$ = {int(window_counts[k])})",
                     fontsize=FS_MIN, pad=4)
    subs[0].set_xlim(0.0, x_max * 1.06)
    subs[0].xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    subs[0].xaxis.set_major_formatter(mticker.FuncFormatter(_plain_tick))
    subs[n_win // 2].set_xlabel(MAE_LOG_LABEL)
    panel_label(subs[0], "g", PANEL_INSET_PT)

    save(fig, "fig5_cold_test_set")


# =============================================================================
# Figure 6: cluster test set, structural similarity and temperature
# =============================================================================


FIG6_LIMIT_DECIMALS = 3


def _support_bands(sim: pd.Series) -> Tuple[pd.Series, List[str], Tuple[float, float]]:
    """Three groups of molecules by similarity to the training set.

    The groups are cut at the 1/3 and 2/3 quantiles, right-inclusive. The
    printed upper limit of the two lower groups is the highest similarity in
    the group, rounded to `FIG6_LIMIT_DECIMALS` decimals; the function checks
    that these limits give the same groups as the quantiles."""
    s = sim.dropna().astype(float)
    q1, q2 = np.nanquantile(s, [1 / 3, 2 / 3])
    nd = FIG6_LIMIT_DECIMALS
    b1 = round(float(s[s <= q1].max()), nd)
    b2 = round(float(s[(s > q1) & (s <= q2)].max()), nd)
    if not (((s <= b1) == (s <= q1)).all() and ((s <= b2) == (s <= q2)).all()):
        raise AssertionError(
            f"Figure 6: the limits {b1:.{nd}f} and {b2:.{nd}f} printed in the titles "
            "do not give the similarity groups of the 1/3 and 2/3 quantiles")
    labels = [
        f"Least similar to training\nsimilarity ≤ {b1:.{nd}f}",
        f"Intermediate\n{b1:.{nd}f} to {b2:.{nd}f}",
        f"Most similar to training\nsimilarity > {b2:.{nd}f}",
    ]
    cat = pd.cut(sim, bins=[-np.inf, q1, q2, np.inf], labels=labels,
                 include_lowest=True, right=True)
    return cat, labels, (float(q1), float(q2))


FIG6_BAND_SHORT = ("least similar", "intermediate", "most similar")
FIG6_HX_GRID = np.geomspace(0.02, 1.0, 13)
FIG6_HY_GRID = np.geomspace(10.0, 160.0, 13)


def _structural_error_points(dwh: pd.DataFrame,
                             sim_to_training: pd.Series) -> pd.DataFrame:
    """One row per cluster test data point of the model shown: similarity to
    the training set (x), temperature in K (y), |error| in ln eta."""
    p = pd.DataFrame({
        MOL_COL: dwh[MOL_COL].astype(str).to_numpy(),
        T_COL: dwh[T_COL].to_numpy(float),
        "error": dwh["abs_err_log"].to_numpy(float),
        "similarity": dwh[MOL_COL].map(sim_to_training).to_numpy(float),
        "cls": dwh[CLASS_COL].astype(str).to_numpy(),
    })
    p = p[np.isfinite(p["error"]) & np.isfinite(p[T_COL])
          & np.isfinite(p["similarity"])].copy()
    if p.empty:
        raise AssertionError("Figure 6d has no finite Cluster-split data points")
    return p


def _kernel_weights(qx, qy, x, y, hx: float, hy: float) -> np.ndarray:
    """Gaussian kernel weight of each data point (columns) at each query
    location (rows)."""
    dx = (np.asarray(qx, float)[:, None] - np.asarray(x, float)[None, :]) / hx
    dy = (np.asarray(qy, float)[:, None] - np.asarray(y, float)[None, :]) / hy
    return np.exp(-0.5 * (dx ** 2 + dy ** 2))


def _loo_predict(points: pd.DataFrame, hx: float, hy: float) -> np.ndarray:
    """Error of each data point predicted by the kernel mean over the data
    points of the other molecules (NaN if there are none in reach)."""
    x = points["similarity"].to_numpy(float)
    y = points[T_COL].to_numpy(float)
    z = points["error"].to_numpy(float)
    mol = points[MOL_COL].astype(str).to_numpy()
    W = _kernel_weights(x, y, x, y, hx, hy) * (mol[:, None] != mol[None, :])
    sw = W.sum(axis=1)
    return np.where(sw > 0, (W @ z) / np.where(sw > 0, sw, 1.0), np.nan)


def _select_bandwidth(points: pd.DataFrame) -> Tuple[float, float, pd.DataFrame]:
    """Kernel widths by leave-one-molecule-out cross-validation.

    The pair with the lowest mean absolute prediction error is selected. Every
    pair is scored on the data points reachable at the narrowest widths."""
    z = points["error"].to_numpy(float)
    loo = lambda hx, hy: _loo_predict(points, hx, hy)
    scored = np.isfinite(loo(FIG6_HX_GRID[0], FIG6_HY_GRID[0]))
    rows = []
    for hx in FIG6_HX_GRID:
        for hy in FIG6_HY_GRID:
            pred = loo(hx, hy)
            rows.append({"h_similarity": float(hx), "h_temperature_K": float(hy),
                         "cv_mae": float(np.mean(np.abs(pred - z)[scored])),
                         "n_scored": int(scored.sum())})
    cv = pd.DataFrame(rows)
    best = cv.loc[cv["cv_mae"].idxmin()]
    cv["selected"] = cv.index == best.name
    hx, hy = float(best.h_similarity), float(best.h_temperature_K)
    flat = cv.loc[np.isclose(cv.h_similarity, FIG6_HX_GRID[-1]), "cv_mae"].min()
    print(f"fig6 self-check, bandwidth by leave-one-molecule-out CV: "
          f"h_similarity = {hx:.3f}, h_T = {hy:.1f} K, CV MAE = {best.cv_mae:.4f} "
          f"({int(scored.sum())} of {len(z)} data points scored); "
          f"best with no similarity dependence = {flat:.4f}")
    if np.isclose(hy, FIG6_HY_GRID[[0, -1]]).any() or np.isclose(hx, FIG6_HX_GRID[0]):
        print("  WARNING: optimum on the edge of the search grid")
    elif np.isclose(hx, FIG6_HX_GRID[-1]):
        print("  note: the widest similarity width wins, i.e. the local error "
              "shows no detectable dependence on similarity")
    return hx, hy, cv


def _fig6_grid_table(dwh: pd.DataFrame, labels: Sequence[str],
                     qcuts: Tuple[float, float]) -> pd.DataFrame:
    """MAE_log, data-point count and molecule count of the model shown, per
    similarity group and temperature range.

    Temperature ranges are `config.TEMPERATURE_BINS`, half-open [lo, hi) in K.
    Empty cells are kept with zero counts."""
    sim_lo = [float("-inf"), qcuts[0], qcuts[1]]
    sim_hi = [qcuts[0], qcuts[1], float("inf")]
    rows = []
    for k, lab in enumerate(labels):
        band = dwh[dwh["support_band"] == lab]
        for tlab, (lo, hi) in config.TEMPERATURE_BINS.items():
            cell = band[(band[T_COL] >= lo) & (band[T_COL] < hi)]
            rows.append({
                "similarity_band": FIG6_BAND_SHORT[k],
                "similarity_above": sim_lo[k],
                "similarity_up_to": sim_hi[k],
                "temperature_range": tlab,
                "T_from_K": lo,
                "T_below_K": hi,
                "mae_log": float(cell["abs_err_log"].mean()) if len(cell) else np.nan,
                "n_points": int(len(cell)),
                "n_molecules": int(cell[MOL_COL].nunique()),
            })
    return pd.DataFrame(rows)


def _fig6_inputs():
    """Inputs of Figure 6: the model shown, its cluster test data points with
    similarity group, the quantile cuts, the panel d points and the kernel
    widths found by cross-validation (printed only)."""
    resid = load_resid(test_only=True)
    wc = resid[resid.split == STRUCT_SPLIT].copy()
    wh = workhorse(resid)
    from viscoatlas import data as vdata
    test_mols = sorted(wc[MOL_COL].unique())
    train_mols = sorted(set(load_df()[MOL_COL]) - set(test_mols))
    sim_to_training = pd.Series(
        vdata.max_tanimoto_to_reference(test_mols, train_mols), index=test_mols)
    dwh = wc[wc.model == wh].copy()
    dwh["support"] = dwh[MOL_COL].map(sim_to_training)
    if dwh["support"].isna().any():
        raise AssertionError(
            f"Figure 6: {dwh.loc[dwh.support.isna(), MOL_COL].nunique()} held-out "
            "molecule(s) have no similarity-to-training value")
    mol_support = dwh[[MOL_COL, "support"]].drop_duplicates().set_index(MOL_COL)["support"]
    bands, labels, qcuts = _support_bands(mol_support)
    dwh["support_band"] = dwh[MOL_COL].map(bands.astype(object).to_dict())
    points = _structural_error_points(dwh, sim_to_training)
    hx, hy, cv = _select_bandwidth(points)
    return wh, dwh, labels, qcuts, points, hx, hy, cv


FIG6_WEIGHTING = "point"
FIG6_H_SIM = 0.10
FIG6_H_T_K = 50.0
FIG6_COLOR_SCALE = "log"
FIG6_N_LEVELS = 24
FIG6_ISO = (0.10, 0.20, 0.30, 0.40)
FIG6_FADE = (1.0, 2.0)
FIG6_LONE_SHARE = 0.5


def _structural_surface_points(points: pd.DataFrame,
                               weighting: str = FIG6_WEIGHTING) -> pd.DataFrame:
    """Panel d points with a kernel weight column (`FIG6_WEIGHTING`)."""
    p = points.copy()
    if weighting == "molecule":
        p["weight"] = 1.0 / p.groupby(MOL_COL)[T_COL].transform("size")
    elif weighting == "point":
        p["weight"] = 1.0
    else:
        raise ValueError(f"unknown FIG6_WEIGHTING {weighting!r}")
    return p


def _draw_support_contour(ax, points: pd.DataFrame, qcuts: Tuple[float, float],
                          hx: float = FIG6_H_SIM, hy: float = FIG6_H_T_K,
                          scale: str = FIG6_COLOR_SCALE, name_lone: bool = True,
                          band_names: bool = True,
                          vrange: Tuple[float, float] | None = None):
    """Draw the Gaussian-kernel error surface, faded where no data point is
    near. `vrange` sets the colour scale."""
    x = points["similarity"].to_numpy(float)
    y = temp_display(points[T_COL].to_numpy(float))
    z = points["error"].to_numpy(float)
    rw = points["weight"].to_numpy(float)
    mols, code = np.unique(points[MOL_COL].astype(str), return_inverse=True)
    agg = np.zeros((len(z), len(mols)))
    agg[np.arange(len(z)), code] = 1.0
    t_min = np.full(len(mols), np.inf)
    np.minimum.at(t_min, code, points[T_COL].to_numpy(float))
    order = np.argsort(t_min)
    lone_mol, t_lone = str(mols[order[0]]), float(t_min[order[1]])
    n_lone = int((points[T_COL].to_numpy(float) < t_lone).sum())
    print(f"fig6 self-check, panel d: below {t_lone:.1f} K every test data point "
          f"({n_lone}) belongs to {lone_mol}")
    loo = _loo_predict(points, hx, hy)
    print(f"fig6 self-check, panel d: h_similarity = {hx}, h_T = {hy} K, "
          f"leave-one-molecule-out MAE {np.nanmean(np.abs(loo - z)):.4f} "
          f"on the {len(z)} data points shown")

    gx = np.linspace(float(x.min()), float(x.max()), 240)
    gy = np.linspace(float(y.min()), float(y.max()), 220)
    Xg, Yg = np.meshgrid(gx, gy)
    Z = np.full(Xg.shape, np.nan)
    DIST = np.zeros(Xg.shape)
    SHARE = np.zeros(Xg.shape)
    WHO = np.zeros(Xg.shape, int)
    for i in range(len(gy)):
        K = _kernel_weights(gx, np.full_like(gx, gy[i]), x, y, hx, hy)
        W = K * rw[None, :]
        sw = W.sum(axis=1)
        ok = sw > 1e-300
        Z[i, ok] = (W @ z)[ok] / sw[ok]
        DIST[i] = np.sqrt(-2.0 * np.log(np.maximum(K.max(axis=1), 1e-300)))
        wm = W @ agg
        WHO[i] = wm.argmax(axis=1)
        SHARE[i, ok] = wm.max(axis=1)[ok] / sw[ok]
    lone = (DIST <= FIG6_FADE[1]) & (SHARE >= FIG6_LONE_SHARE)
    dominant = sorted(set(mols[np.unique(WHO[lone])]))
    print(f"fig6 self-check, panel d: one molecule supplies over "
          f"{100 * FIG6_LONE_SHARE:.0f}% of the local mean on {100 * lone.mean():.1f}% "
          f"of the panel; that molecule is {dominant}")
    if name_lone and dominant != [lone_mol]:
        raise AssertionError(
            f"Figure 6d: the bordered single-molecule region belongs to {dominant}, "
            f"but the lone cold molecule is {lone_mol}")

    zs = Z[DIST <= FIG6_FADE[1]]
    vmax = np.ceil(float(np.nanmax(zs)) * 20) / 20
    if scale == "log":
        vmin = np.floor(float(np.nanmin(zs)) * 100) / 100
        if vrange is not None:
            vmin, vmax = vrange
        levels = np.geomspace(vmin, vmax, FIG6_N_LEVELS + 1)
        norm = matplotlib.colors.LogNorm(vmin, vmax)
    elif scale == "linear":
        vmin = 0.0
        if vrange is not None:
            vmin, vmax = vrange
        levels = np.linspace(vmin, vmax, FIG6_N_LEVELS + 1)
        norm = matplotlib.colors.Normalize(vmin, vmax)
    else:
        raise ValueError(f"unknown FIG6_COLOR_SCALE {scale!r}")
    print(f"fig6 self-check, panel d: {scale} colour scale {vmin:.2f} to {vmax:.2f}, "
          f"local mean {np.nanmin(zs):.3f} to {np.nanmax(zs):.3f}")
    bg = 0.955
    ax.set_facecolor(str(bg))
    cf = ax.contourf(Xg, Yg, np.ma.masked_invalid(Z), levels=levels, norm=norm,
                     cmap=ERROR_CMAP, antialiased=True, zorder=1)
    for c in getattr(cf, "collections", [cf]):
        c.set_edgecolor("face")
    iso = [v for v in FIG6_ISO if vmin < v < vmax]
    if iso:
        cs = ax.contour(Xg, Yg, np.ma.masked_where(DIST > FIG6_FADE[0], Z),
                        levels=iso, colors="white", linewidths=0.6, alpha=0.9,
                        zorder=2)
        ax.clabel(cs, inline=True, fontsize=FS_MIN, fmt="%.2f", colors="white")
    if name_lone:
        cs_lone = ax.contour(Xg, Yg, np.ma.masked_where(DIST > FIG6_FADE[1], SHARE),
                             levels=[FIG6_LONE_SHARE], colors="0.1", linewidths=0.8,
                             linestyles=[(0, (3.5, 2.0))], zorder=2.5)
        j = int(np.argmin(np.abs(gx - (gx[0] + 0.4 * hx))))
        i = int(np.flatnonzero(SHARE[:, j] >= FIG6_LONE_SHARE).max())
        ax.clabel(cs_lone, inline=True, fontsize=FS_MIN, colors="0.1",
                  fmt=lambda v: display_name(molecule_name(load_df(), lone_mol)).lower(),
                  manual=[(float(gx[j]), float(gy[i]))])
    veil = np.full(Xg.shape + (4,), bg)
    veil[..., 3] = np.clip((DIST - FIG6_FADE[0]) / (FIG6_FADE[1] - FIG6_FADE[0]), 0, 1)
    ax.imshow(veil, extent=(gx[0], gx[-1], gy[0], gy[-1]), origin="lower",
              aspect="auto", interpolation="bilinear", zorder=3)
    for q in qcuts:
        ax.axvline(q, color="0.45", lw=0.6, ls=(0, (1.2, 2.2)), zorder=5)
    xl = (float(gx[0]), float(gx[-1]))
    ax.set_xlim(xl)
    ax.set_ylim(float(gy[0]), float(gy[-1]))
    if band_names:
        for left, right, lab in zip([xl[0], *qcuts], [*qcuts, xl[1]], FIG6_BAND_SHORT):
            ax.text((left + right) / 2, 1.02, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=FS_MIN, color="0.38")
    return cf, lone_mol, t_lone


def make_fig6_structural() -> None:
    """Figure 6: cluster test set.

    (a to c) Parity of the model shown for the three similarity groups
    (similarity to the nearest training molecule). (d) Local mean of |error|
    over similarity and temperature."""
    apply_style()
    wh, dwh, labels, qcuts, points, hx, hy, cv = _fig6_inputs()
    slices = [dwh[dwh.support_band == lab] for lab in labels]

    print(f"fig6 self-check, similarity cuts (1/3 and 2/3 quantiles, "
          f"right-inclusive): {qcuts[0]:.4f}, {qcuts[1]:.4f}")
    for short, d in zip(FIG6_BAND_SHORT, slices):
        met = regression_metrics(d)
        print(f"  {short:13s} {met['n_mol']:3d} molecules, {met['n_rows']:3d} "
              f"data points: {MODEL_SHORT[wh]} MAE_log = {met['mae_log']:.3f}, "
              f"AARD = {met['aard']:.1f}%")
    grid_tab = _fig6_grid_table(dwh, labels, qcuts)
    tlabs = list(config.TEMPERATURE_BINS)
    print("  " + " " * 13 + " | ".join(f"{t:>17s}" for t in tlabs))
    for short in FIG6_BAND_SHORT:
        cells = []
        for t in tlabs:
            c = grid_tab[(grid_tab.similarity_band == short)
                         & (grid_tab.temperature_range == t)].iloc[0]
            val = "  n/a" if c.n_points == 0 else f"{c.mae_log:.3f}"
            cells.append(f"{val} ({int(c.n_points):3d} / {int(c.n_molecules):2d})")
        print(f"  {short:13s}" + " | ".join(f"{c:>17s}" for c in cells))

    pts = _structural_surface_points(points, FIG6_WEIGHTING)

    fig = plt.figure(figsize=(DOUBLE_COL, 4.90))
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.985, bottom=0.568,
                          top=0.888, wspace=0.22)
    fig.legend(handles=_class_legend_handles(color=SPLIT_COLOR[STRUCT_SPLIT]),
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.995),
               fontsize=FS_MIN, handletextpad=0.28, columnspacing=0.80)
    lims = _parity_limits(slices)
    for k, (ttl, d) in enumerate(zip(labels, slices)):
        ax = fig.add_subplot(gs[0, k])
        draw_parity(ax, d, color=SPLIT_COLOR[STRUCT_SPLIT], limits=lims,
                    class_markers=True, title=ttl)
        if k:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        else:
            model_note(ax, wh, STRUCT_SPLIT)
        panel_label(ax, chr(97 + k), PANEL_INSET_PT)

    gd = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.022], left=0.085,
                          right=0.915, bottom=0.085, top=0.445, wspace=0.025)
    ax = fig.add_subplot(gd[0, 0])
    mappable, lone_mol, t_lone = _draw_support_contour(ax, pts, qcuts,
                                                       scale=FIG6_COLOR_SCALE)
    ax.set_xlabel("Similarity to the most similar training molecule "
                  "(0 = completely different, 1 = identical)")
    ax.set_ylabel(temp_axis_label())
    panel_label(ax, "d", PANEL_INSET_PT)
    cb = fig.colorbar(mappable, cax=fig.add_subplot(gd[0, 1]))
    if FIG6_COLOR_SCALE == "log":
        lo, hi = mappable.norm.vmin, mappable.norm.vmax
        cb.set_ticks([v for v in (0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
                      if lo <= v <= hi])
        cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        cb.ax.yaxis.set_minor_locator(mticker.NullLocator())
    else:
        cb.ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    cb.set_label(f"{MODEL_SHORT[wh]} {ABS_ERR_LABEL}, local mean")
    save(fig, "fig6_similarity")


# =============================================================================
# Figure 7: external dataset
# =============================================================================


def _external_masks(r: pd.DataFrame) -> Dict[str, pd.Series]:
    """Masks of the three external subsets. Data points outside the
    applicability domain (carbon count outside C4-C20 or a chemical class
    absent from training) belong to no subset; the cold subset (below 273.15 K)
    also requires `in_domain`."""
    return {
        "seen": r.seen & ~r.near_duplicate,
        "new": ~r.seen & r.in_domain,
        "cold": (r[T_COL] < COLD_K) & r.in_domain,
    }


EXTERNAL_MATCH = {
    "seen": INTERP_SPLIT,
    "cold": COLD_SPLIT,
    "new": STRUCT_SPLIT,
}

EXTERNAL_SUBSET_SIZES = {"seen": (146, 59), "cold": (73, 37), "new": (74, 59)}

def _external_subset(r: pd.DataFrame, key: str) -> pd.DataFrame:
    """Data points of one external subset, with the predictions of its split
    model. Without a `scoring_split` column all data points are returned."""
    d = r[_external_masks(r)[key]]
    if "scoring_split" in d.columns:
        d = d[d.scoring_split == EXTERNAL_MATCH[key]]
    return d


FIG7_OPEN_LOW_SIMILARITY = os.environ.get(
    "VISCOATLAS_FIG7_OPEN_LOWSIM", "1").strip().lower() not in {"0", "false", "no", "off"}
FIG7_LOW_SIMILARITY_MAX = 0.45


def _external_low_similarity_mask(d: pd.DataFrame) -> pd.Series:
    """True for data points of external molecules whose highest similarity to
    any internal molecule is at most `FIG7_LOW_SIMILARITY_MAX`.

    Similarities are rounded to six decimals before the comparison."""
    from viscoatlas import data as vdata
    internal = sorted(load_df()[MOL_COL].dropna().unique())
    mols = sorted(d[MOL_COL].dropna().unique())
    sim = pd.Series(vdata.max_tanimoto_to_reference(mols, internal), index=mols)
    if sim.isna().any():
        raise AssertionError(
            f"{int(sim.isna().sum())} external molecule(s) without a fingerprint; "
            "the low-similarity mask would silently leave them filled")
    low = sim.round(6) <= FIG7_LOW_SIMILARITY_MAX
    return d[MOL_COL].map(low).fillna(False).astype(bool)


def make_fig7_external() -> None:
    """Figure 7: external dataset, parity of the three subsets with the model
    of the matching split."""
    apply_style()
    ext = load_external_resid()
    wh = workhorse(load_resid(test_only=True))

    fig = plt.figure(figsize=(DOUBLE_COL, 2.52))
    gs_top = fig.add_gridspec(
        1, 3, left=0.085, right=0.985, bottom=0.195,
        top=0.195 + 0.62 * 2.45 / 2.52, wspace=0.22
    )

    keys = ["seen", "cold", "new"]
    titles = ["Random split model", "Cold split model", "Cluster split model"]
    subs = ["molecules also in the training data",
            "data points below 273.15 K",
            "molecules not in the training data"]
    colors = [SPLIT_COLOR[s] for s in SPLITS]
    slices = [_external_subset(ext[ext.model == wh], k).copy() for k in keys]
    for key, d in zip(keys, slices):
        got = (len(d), int(d[MOL_COL].nunique()))
        print(f"fig7 self-check, {key}: {got[0]} data points, {got[1]} molecules")
        if got != EXTERNAL_SUBSET_SIZES[key]:
            raise AssertionError(
                f"Figure 7 subset {key!r} has {got}; expected "
                f"{EXTERNAL_SUBSET_SIZES[key]} (data points, molecules)")
    lims = _parity_limits(slices)

    open_masks = [None, None, None]
    if FIG7_OPEN_LOW_SIMILARITY:
        low = _external_low_similarity_mask(slices[2])
        open_masks[2] = low
        print(f"fig7 self-check, panel c open markers: {int(low.sum())} data "
              f"points from {slices[2].loc[low, MOL_COL].nunique()} molecules "
              f"with similarity <= {FIG7_LOW_SIMILARITY_MAX:.2f} to every "
              f"internal molecule (of {len(low)} data points, "
              f"{slices[2][MOL_COL].nunique()} molecules)")
    else:
        print("fig7 self-check, panel c open markers: switched off")

    for k, (d, ttl, sub, col) in enumerate(zip(slices, titles, subs, colors)):
        ax = fig.add_subplot(gs_top[0, k])
        draw_parity(
            ax, d, color=col, limits=lims,
            class_markers=True, title=None, open_mask=open_masks[k]
        )
        ax.set_title(ttl, pad=12, color=col)
        ax.text(0.5, 1.015, sub, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=FS_MIN, style="italic", color="0.40")
        if k:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        panel_label(ax, chr(97 + k), PANEL_INSET_PT)

    drawn = pd.concat(slices)[CLASS_COL].astype(str)
    ext_classes = [c for c in ALL_CLASSES if (drawn == c).any()]
    handles = _class_legend_handles(color="0.42", classes=ext_classes)
    if open_masks[2] is not None:
        handles.append(Line2D(
            [], [], marker="o", linestyle="", ms=4.8, markerfacecolor="white",
            markeredgecolor="0.42", markeredgewidth=0.6,
            label=f"open: similarity ≤ {FIG7_LOW_SIMILARITY_MAX:.2f} "
                  "to every internal molecule"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.50, 0.998),
               fontsize=FS_MIN, handletextpad=0.28, columnspacing=0.85)

    save(fig, "fig7_external")


# =============================================================================
# Supporting Information figures
# =============================================================================

SI_WIDTH = 6.5


def _si_style() -> None:
    apply_style()
    plt.rcParams["font.family"] = "DejaVu Sans"


def _si_letter(ax, text: str) -> None:
    ax.text(0.0, 1.03, text, transform=ax.transAxes, fontsize=9.2,
            fontweight="bold", ha="left", va="bottom")


# --- Figure S1: examples of Butina clusters -----------------------------------

SI_INK, SI_FRAME, SI_SHADE = "black", "0.25", "0.90"


def _cluster_table() -> pd.DataFrame:
    """One row per molecule: class, Butina cluster and whether the cluster is
    in the cluster test set, sorted by carbon number and name."""
    df = load_df().reset_index(drop=True)
    with open(_require(config.SPLIT_MANIFEST, "split stage")) as f:
        raw = json.load(f)
    df["cluster_id"] = raw["cluster_ids"]
    held = np.zeros(len(df), dtype=bool)
    held[np.asarray(raw["regimes"][STRUCT_SPLIT]["holdout_idx"], dtype=int)] = True
    df["withheld"] = held
    g = df.groupby(MOL_COL, sort=False)
    mol = pd.DataFrame({
        "cls": g[CLASS_COL].first().astype(str).str.lower(),
        "cluster_id": g["cluster_id"].first(),
        "withheld": g["withheld"].any(),
    }).reset_index()
    mol["n_carbon"] = mol[MOL_COL].map(carbon_count)
    name_col = "IUPAC Name" if "IUPAC Name" in df.columns else MOL_COL
    mol["name"] = mol[MOL_COL].map(g[name_col].first())
    return mol.sort_values(["n_carbon", "name"]).reset_index(drop=True)


def _oriented(smi: str, coordgen: bool):
    """RDKit layout turned to landscape, with branches, rings and multiple
    bonds to the right. Returns the molecule and the width-to-height ratio."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor, rdMolTransforms
    mol = Chem.MolFromSmiles(smi)
    rdDepictor.SetPreferCoordGen(coordgen)
    rdDepictor.Compute2DCoords(mol, canonOrient=not coordgen)
    if not coordgen:
        rdDepictor.StraightenDepiction(mol)
    conf = mol.GetConformer()

    def turn(m2):
        rdMolTransforms.TransformConformer(conf, np.array(
            [[m2[0][0], m2[0][1], 0, 0], [m2[1][0], m2[1][1], 0, 0],
             [0, 0, 1, 0], [0, 0, 0, 1.0]]))

    if np.ptp(conf.GetPositions()[:, 1]) > np.ptp(conf.GetPositions()[:, 0]):
        turn([[0, -1], [1, 0]])
    pos = conf.GetPositions()[:, :2]
    mid = (pos.min(0) + pos.max(0)) / 2
    feat = [a.GetIdx() for a in mol.GetAtoms()
            if a.GetDegree() > 2 or a.IsInRing()
            or any(bd.GetBondTypeAsDouble() > 1 for bd in a.GetBonds())]
    sx = -1 if feat and pos[feat, 0].mean() < mid[0] - 0.05 else 1
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        sy = sx
    else:
        sy = -1 if pos[:, 1].mean() > mid[1] + 0.02 else 1
    if (sx, sy) != (1, 1):
        turn([[sx, 0], [0, sy]])
    pos = conf.GetPositions()
    return mol, np.ptp(pos[:, 0]) / max(np.ptp(pos[:, 1]), 0.5)


def _mol_geometry(smi: str) -> dict:
    """Skeletal structure as line segments in units of one bond length,
    centered on its bounding box (y axis downward). Uses the CoordGen layout
    if its width-to-height ratio is at least 0.98 of that of the standard
    layout and no ring has more than eight atoms; otherwise the standard
    layout."""
    from rdkit.Chem.Draw import rdMolDraw2D
    (mol, a_std), (mol_cg, a_cg) = _oriented(smi, False), _oriented(smi, True)
    if a_cg >= 0.98 * a_std and max(
            (len(r) for r in mol.GetRingInfo().AtomRings()), default=0) <= 8:
        mol = mol_cg
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=True)
    d = rdMolDraw2D.MolDraw2DSVG(3000, 1500)
    o = d.drawOptions()
    o.fixedBondLength = 20
    o.padding = 0.02
    o.multipleBondOffset = 0.2
    d.DrawMolecule(mol)
    d.FinishDrawing()
    xy = np.array([[d.GetDrawCoords(i).x, d.GetDrawCoords(i).y]
                   for i in range(mol.GetNumAtoms())])
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    unit = np.median([np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()])
                      for b in mol.GetBonds()
                      if b.GetBeginAtomIdx() in heavy and b.GetEndAtomIdx() in heavy])
    lines, dashes, wedges = [], [], []
    for path, style in re.findall(
            r"<path class='bond-[^']*' d='([^']+)' style='([^']+)'", d.GetDrawingText()):
        pts = np.array([[float(x), float(y)]
                        for x, y in re.findall(r"(-?[\d.]+),(-?[\d.]+)", path)])
        (wedges if "Z" in path else
         dashes if "stroke-width:1.0px" in style else lines).append(pts)
    hyd = [xy[a.GetIdx()] for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    box = np.vstack(lines + dashes + wedges + [
        h + s for h in hyd
        for s in ((-0.35 * unit, -0.35 * unit), (0.35 * unit, 0.35 * unit))])
    c = (box.min(0) + box.max(0)) / 2
    w, h = (box.max(0) - box.min(0)) / unit

    def norm(p):
        return (np.asarray(p) - c) / unit

    return {"lines": [norm(p) for p in lines], "dashes": [norm(p) for p in dashes],
            "wedges": [norm(p) for p in wedges], "H": [norm(p) for p in hyd],
            "w": w, "h": h}


def _draw_structure(ax, g: dict, cx: float, cy: float, b: float, lw: float = 0.45) -> None:
    """Draw a geometry centered at (cx, cy) with a bond length of b inches."""
    from matplotlib.collections import LineCollection, PolyCollection

    def t(p):
        return p * b + (cx, cy)

    ax.add_collection(LineCollection([t(p) for p in g["lines"]], colors=SI_INK,
                                     linewidths=lw, capstyle="round", zorder=3))
    if g["dashes"]:
        ax.add_collection(LineCollection([t(p) for p in g["dashes"]], colors=SI_INK,
                                         linewidths=0.6 * lw, zorder=3))
    if g["wedges"]:
        ax.add_collection(PolyCollection([t(p) for p in g["wedges"]], facecolors=SI_INK,
                                         edgecolors="none", zorder=3))
    for p in g["H"]:
        ax.text(*t(p), "H", fontsize=40 * b, ha="center", va="center", zorder=3)


def make_figS1_cluster_examples() -> None:
    """Figure S1: examples of Butina clusters. For each chemical class one
    training cluster and one test cluster with at least two molecules: the
    largest with at most five molecules (lowest identifier on ties), or else
    the smallest. A framed, shaded area marks a cluster of the test set."""
    with plt.style.context("default"):
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                             "pdf.fonttype": 42})
        _draw_cluster_examples()


def _draw_cluster_examples() -> None:
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextPath
    from rdkit.Chem import rdDepictor

    W = SI_WIDTH
    B, MOLGAP, ROWGAP, PAD, EDGE, FS = 0.09, 0.13, 0.06, 0.05, 0.02, 6.0
    LINE = 1.3 * FS / 72
    SHELFGAP = 0.09

    def text_w(text: str) -> float:
        return TextPath((0, 0), text, size=FS).get_extents().width / 72

    mol = _cluster_table()
    summary = (mol.groupby("cluster_id")
               .agg(n=(MOL_COL, "size"), cls=("cls", "first"),
                    withheld=("withheld", "first")).reset_index())
    examples = []
    for c in CLASS_ORDER:
        for withheld in (False, True):
            cand = summary[(summary.cls == c) & (summary.withheld == withheld)
                           & (summary.n >= 2)]
            small = cand[cand.n <= 5].sort_values(["n", "cluster_id"],
                                                  ascending=[False, True])
            pick = small if len(small) else cand.sort_values(["n", "cluster_id"])
            if len(pick):
                examples.append(int(pick.cluster_id.iloc[0]))
    print(f"figS1 self-check, example clusters: {examples}")

    try:
        geo = {s: _mol_geometry(s)
               for s in mol.loc[mol.cluster_id.isin(examples), MOL_COL]}
    finally:
        rdDepictor.SetPreferCoordGen(False)

    blocks = []
    for cid in examples:
        sub = mol[mol.cluster_id == cid]
        rows, cur, cur_w = [], [], 0.0
        for s in sub[MOL_COL]:
            w = geo[s]["w"] * B
            if cur and cur_w + MOLGAP + w > W - 2 * (PAD + EDGE):
                rows.append(cur)
                cur, cur_w = [], 0.0
            cur_w += (MOLGAP if cur else 0.0) + w
            cur.append(s)
        rows.append(cur)
        mol_w = max(sum(geo[s]["w"] for s in r) * B + MOLGAP * (len(r) - 1)
                    for r in rows)
        head = [f"Cluster {cid}: {sub.cls.iloc[0]}"]
        row_h = [max(max(geo[s]["h"] for s in r) * B, 0.08) for r in rows]
        blocks.append({
            "rows": rows, "row_h": row_h, "head": head,
            "withheld": bool(sub.withheld.iloc[0]),
            "w": max(mol_w, max(text_w(t) for t in head)),
            "h": len(head) * LINE + sum(row_h) + ROWGAP * len(rows)})
    shelves, x = [[]], PAD + EDGE
    for b in blocks:
        if shelves[-1] and x + b["w"] > W - PAD - EDGE:
            shelves.append([])
            x = PAD + EDGE
        b["x"] = x
        shelves[-1].append(b)
        x += b["w"] + 2 * PAD + 0.14

    height = (sum(max(b["h"] for b in s) for s in shelves)
              + (2 * PAD + SHELFGAP) * len(shelves) - SHELFGAP + 2 * EDGE)
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    y = PAD + EDGE
    for shelf in shelves:
        for b in shelf:
            if b["withheld"]:
                ax.add_patch(Rectangle(
                    (b["x"] - PAD, y - PAD), b["w"] + 2 * PAD, b["h"] + 2 * PAD,
                    facecolor=SI_SHADE, edgecolor=SI_FRAME, linewidth=0.6, zorder=1))
            for k, t in enumerate(b["head"]):
                ax.text(b["x"], y + (k + 0.5) * LINE, t, fontsize=FS,
                        va="center", zorder=3)
            yy = y + len(b["head"]) * LINE + ROWGAP
            for r, rh in zip(b["rows"], b["row_h"]):
                xx = b["x"]
                for s in r:
                    _draw_structure(ax, geo[s], xx + geo[s]["w"] * B / 2,
                                    yy + rh / 2, B)
                    xx += geo[s]["w"] * B + MOLGAP
                yy += rh + ROWGAP
        y += max(b["h"] for b in shelf) + 2 * PAD + SHELFGAP
    save(fig, "figS1_cluster_examples", si=True)


# --- Figure S2: selection of the number of features ---------------------------

def make_figS2_k_sweep() -> None:
    """Figure S2: selection of K for the complete (a, c) and product-free
    (b, d) pools: cross-validation MAE_log of the six models, and the
    normalized error averaged over the models with its standard error."""
    _si_style()
    grey = "0.40"
    pools = {
        "Complete pool": (RES, "", config.K_FINAL),
        "Product-free pool": (config.ABLATION_DIR, "_nocross", config.K_NOCROSS),
    }
    fig, axes = plt.subplots(2, 2, figsize=(SI_WIDTH, 3.5), sharex="col")
    for j, (title, (folder, suffix, k_sel)) in enumerate(pools.items()):
        cv = pd.read_csv(_require(os.path.join(folder, f"K_selection_curve{suffix}.csv"),
                                  "feature-count selection stage"))
        summ = pd.read_csv(_require(os.path.join(folder, f"K_selection_summary{suffix}.csv"),
                                    "feature-count selection stage"))
        ax = axes[0, j]
        pm = cv.groupby(["model", "K"]).macro_mae.mean().reset_index()
        for m in MODEL_ORDER:
            q = pm[pm.model == m].sort_values("K")
            ax.plot(q.K, q.macro_mae, color=grey, lw=0.9, marker=MODEL_MARK[m],
                    ms=6.0 if MODEL_MARK[m] == "*" else 4.4, mfc=grey, mec="white",
                    mew=0.3, label=MODEL_SHORT[m])
        ax.axvline(k_sel, color="0.30", ls="--", lw=0.9, zorder=1)
        ax.set_title(title, pad=3)
        ax.set_ylabel(f"Cross-validation {MAE_LOG_LABEL}", fontsize=FS_MIN)
        ax = axes[1, j]
        ax.errorbar(summ.K, summ["mean"], yerr=summ["se"], color="0.10", marker="o",
                    ms=3.6, lw=1.1, capsize=2)
        threshold = summ["mean"].min() + summ.loc[summ["mean"].idxmin(), "se"]
        ax.axhline(threshold, color="0.45", ls=":", lw=0.9)
        ax.axvline(k_sel, color="0.30", ls="--", lw=0.9, zorder=1)
        ax.text(0.97, 0.95, f"selected $K$ = {k_sel}", transform=ax.transAxes,
                ha="right", va="top", fontsize=FS_MIN)
        ax.set_xlabel("Number of features, $K$")
        ax.set_ylabel("Normalized error,\nmean over models", fontsize=FS_MIN)
        ax.set_xticks([10, 20, 30, 40, 50, 70, 100])
        ax.set_xticks([25, 35, 45], minor=True)
    for ax, text in zip(axes.flat, "abcd"):
        _si_letter(ax, text)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6, w_pad=1.0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=6, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), fontsize=FS_MIN, handletextpad=0.4,
               columnspacing=1.4)
    save(fig, "figS2_selection_of_K", si=True)


# --- Figures S3 and S4: predicted versus measured, all six models -------------

def _si_parity_grid(row_data, row_labels, row_colors, limits, yticks,
                    height: float, open_masks=None):
    """Three rows of six parity panels on shared axes, one column per model.
    `row_data[i][j]` holds the data points of row i and model j. The value in
    each panel is MAE_log."""
    fig, axes = plt.subplots(3, 6, figsize=(SI_WIDTH, height), sharex=True, sharey=True)
    for i in range(3):
        for j, m in enumerate(MODEL_ORDER):
            ax, d = axes[i, j], row_data[i][j]
            draw_parity(ax, d, color=row_colors[i], limits=limits, class_markers=True,
                        metric_box=False, size=7.0,
                        open_mask=None if open_masks is None else open_masks[i][j])
            ax.text(0.06, 0.94, f"{d.abs_err_log.mean():.3f}", transform=ax.transAxes,
                    va="top", fontsize=FS_MIN)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([0.1, 1, 10])
            ax.set_yticks(yticks)
            ax.tick_params(length=2, pad=1.5, labelsize=FS_MIN)
            ax.tick_params(which="minor", length=1.2)
            if i == 0:
                ax.set_title(MODEL_SHORT[m], pad=3)
            if j == 0:
                ax.set_ylabel(f"{row_labels[i]}\n$n$ = {len(d)}", fontsize=FS_MIN,
                              color=row_colors[i])
    fig.supxlabel(r"Measured viscosity, $\eta$ (mPa$\cdot$s)", fontsize=8, y=0.012)
    fig.supylabel(r"Predicted viscosity, $\eta$ (mPa$\cdot$s)", fontsize=8, x=0.005)
    return fig


def make_figS3_parity() -> None:
    """Predicted versus measured viscosity for the six models on the random,
    cold and cluster test sets."""
    _si_style()
    resid = load_resid(test_only=True)
    data = [[resid[(resid.split == sp) & (resid.model == m)] for m in MODEL_ORDER]
            for sp in SPLITS]
    fig = _si_parity_grid(data, [REGIME_LABEL[sp] for sp in SPLITS],
                          [SPLIT_COLOR[sp] for sp in SPLITS],
                          limits=_parity_limits([resid]), yticks=[0.1, 1, 10, 100],
                          height=4.0)
    fig.legend(handles=_class_legend_handles(color="0.42"), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.0), fontsize=FS_MIN, handletextpad=0.28,
               columnspacing=0.85)
    fig.subplots_adjust(left=0.12, right=0.995, top=0.90, bottom=0.095, wspace=0.10,
                        hspace=0.12)
    save(fig, "figS3_parity_all_models", si=True)


def make_figS4_external() -> None:
    """Predicted versus measured viscosity on the external dataset for the
    six models. Rows: shared molecules, data points below 273.15 K and unseen
    molecules, predicted by the random-, cold- and cluster-split models. Open
    markers are molecules with low similarity to every internal molecule."""
    _si_style()
    ext = load_external_resid()
    keys = ["seen", "cold", "new"]
    labels = ["Shared molecules\n(random-split models)",
              "Below 273.15 K\n(cold-split models)",
              "Unseen molecules\n(cluster-split models)"]
    data = [[_external_subset(ext[ext.model == m], k) for m in MODEL_ORDER]
            for k in keys]
    opened = [[None] * len(MODEL_ORDER) for _ in keys]
    opened[2] = [_external_low_similarity_mask(d) for d in data[2]]
    print(f"figS4 self-check, unseen molecules: {int(opened[2][0].sum())} of "
          f"{len(data[2][0])} data points drawn open "
          f"(similarity <= {FIG7_LOW_SIMILARITY_MAX})")
    fig = _si_parity_grid(data, labels, [SPLIT_COLOR[EXTERNAL_MATCH[k]] for k in keys],
                          limits=(0.08, 60), yticks=[0.1, 1, 10], height=4.4,
                          open_masks=opened)
    drawn = set(pd.concat([d for row in data for d in row])[CLASS_COL].astype(str))
    handles = _class_legend_handles(color="0.42",
                                    classes=[c for c in CLASS_ORDER if c in drawn])
    open_key = Line2D([], [], marker="o", linestyle="", ms=4.8, markerfacecolor="white",
                      markeredgecolor="0.42", markeredgewidth=0.6,
                      label=f"open: similarity ≤ {FIG7_LOW_SIMILARITY_MAX:.2f} "
                            "to every internal molecule")
    kw = dict(loc="upper center", fontsize=FS_MIN, handletextpad=0.28, columnspacing=0.85)
    fig.legend(handles=handles, ncol=len(handles), bbox_to_anchor=(0.5, 1.0), **kw)
    fig.legend(handles=[open_key], ncol=1, bbox_to_anchor=(0.5, 0.955), **kw)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.865, bottom=0.10, wspace=0.10,
                        hspace=0.12)
    save(fig, "figS4_external_all_models", si=True)


# =============================================================================
# CLI
# =============================================================================

TASKS = {
    "fig2": make_fig2_overview,
    "fig3": make_fig3_performance,
    "fig4": make_fig4_ablation,
    "fig5": make_fig5_depth,
    "fig6": make_fig6_structural,
    "fig7": make_fig7_external,
    "figS1": make_figS1_cluster_examples,
    "figS2": make_figS2_k_sweep,
    "figS3": make_figS3_parity,
    "figS4": make_figS4_external,
}


def main(argv: Sequence[str] | None = None) -> None:
    """Draw the tasks named on the command line; without a name, all tasks."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", help=f"one or more of: {', '.join(TASKS)}")
    args = parser.parse_args(argv)
    for t in args.tasks or list(TASKS):
        if t not in TASKS:
            raise SystemExit(f"Unknown task {t!r}; choose from {sorted(TASKS)}")
        print(f"== {t} ==")
        TASKS[t]()


if __name__ == "__main__":
    main()
