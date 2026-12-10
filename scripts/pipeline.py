"""The ViscoAtlas pipeline. One command per stage.

    python scripts/pipeline.py prepare      # 1  checks of the table and the features
    python scripts/pipeline.py splits       # 2  the three test sets and the development pool
    python scripts/pipeline.py select       # 3  feature selection and the selection of K
    python scripts/pipeline.py tune         # 4  hyperparameter search
    python scripts/pipeline.py evaluate     # 5  final fits and test metrics
    python scripts/pipeline.py figures      # 6  figures

The results of stages 3 and 4 are stored in this repository, so repeating the
evaluation of the paper means running prepare, splits, evaluate and figures.
The reference methods and the external evaluation are separate scripts:
scripts/reference_methods.py and scripts/external_chew.py.

Run `python scripts/pipeline.py STAGE --help` for the options of one stage.
"""
from __future__ import annotations

import argparse
import json
import os

from viscoatlas import config
from viscoatlas import setup_logging


# --- Stage 1: prepare -------------------------------------------------------
def stage_prepare(args) -> int:
    """Run the checks of the table, then compute the features, or load the
    cache if it is valid."""
    from viscoatlas import data, splits
    rc = splits.run_sanity_checks()
    if rc or args.check_only:
        return rc
    data.precompute_or_load(force=args.force)
    return 0


# --- Stage 2: splits --------------------------------------------------------
def stage_splits(args) -> int:
    """Store the three test sets, then check that test and training data are
    separate. Returns nonzero if the check fails."""
    from viscoatlas import splits
    splits.build_and_freeze()
    return splits.run_leakage_check()


# --- Stage 3: select --------------------------------------------------------
def stage_select(args) -> int:
    """Select the features, store them, then select K.

    `--half select` filters and ranks the features. `--half k` scores the
    candidate values of K: all of them, or one per call with `--k` or
    `--k-index`; `--reduce` then selects K from the stored scores.
    """
    from viscoatlas import evaluation, selection

    if args.half in (None, "select"):
        if args.nocross:
            # Product-free comparison: build its own pool and rank on it.
            evaluation.run_ablation_arm(n_jobs=args.jobs, fs_reps=args.reps,
                                        stage="prep")
        else:
            selection.run_selection(n_reps=args.reps, n_jobs=args.jobs)
            _freeze_feature_lists()

    if args.half in (None, "k"):
        selection.run_k_selection(k=args.k, k_index=args.k_index,
                                  reduce_only=args.reduce, nocross=args.nocross)
    return 0


def _freeze_feature_lists() -> None:
    """Write the selected features of each K to `config.FEATURE_LISTS_JSON`."""
    src = os.path.join(config.RESULTS_DIR, "FEATURES_K_2d.json")
    with open(src) as f:
        selected = json.load(f)
    out = {}
    for k in sorted(int(kk) for kk in selected):
        feats = selected.get(str(k))
        if feats is None:
            continue
        if len(feats) != k:
            raise ValueError(f"{src}: K={k} holds {len(feats)} features")
        out[str(k)] = feats
    with open(config.FEATURE_LISTS_JSON, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Wrote {config.FEATURE_LISTS_JSON}")


# --- Stage 4: tune ----------------------------------------------------------
def stage_tune(args) -> int:
    """Optuna search, one study per model.

    Each study writes its own files under results/hpo/. `--collect` merges
    them into results/hyperparameters.json, which the later stages read.
    """
    from viscoatlas import models, splits
    if args.collect:
        models.collect_frozen_params()
        return 0
    K = config.K_FINAL if args.k is None else args.k
    dev = splits.load_dev_pool()
    for name in args.models or config.MODEL_PANEL:
        models.optimize_model_k(name, K=K, dev=dev, n_trials=args.trials)
    models.collect_frozen_params()
    return 0


# --- Stage 5: evaluate ------------------------------------------------------
def stage_evaluate(args) -> int:
    """Fit the models of each split (ten fits are averaged) and score the test
    sets.

    The product-free comparison runs at each K in `config.ABLATION_KS`.
    """
    from viscoatlas import evaluation
    if args.arm in ("main", "both"):
        evaluation.run_main_arm(model_names=args.models, n_members=args.members,
                                force=args.force, save_models=args.save_models)
    if args.arm in ("nocross", "both"):
        for K in config.ABLATION_KS:
            evaluation.run_ablation_arm(model_names=args.models, K=K,
                                        n_members=args.members,
                                        save_models=args.save_models)
    return 0


# --- Stage 6: figures -------------------------------------------------------
def stage_figures(args) -> int:
    """Draw the figures. The stage fails if a figure cannot be drawn, unless
    `--allow-missing` is given."""
    from viscoatlas import figures
    tasks = args.figs or list(figures.TASKS)
    unknown = [t for t in tasks if t not in figures.TASKS]
    if unknown:
        raise SystemExit(f"Unknown figure task(s) {unknown}; "
                         f"choose from {sorted(figures.TASKS)}")
    unbuilt = []
    for t in tasks:
        print(f"== {t} ==")
        try:
            figures.TASKS[t]()
        except Exception as e:
            print(f"UNBUILT {t}: {e}")
            unbuilt.append(t)
    return 1 if (unbuilt and not args.allow_missing) else 0


# --- Entry point ------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """The command-line parser, one subcommand per stage."""
    ap = argparse.ArgumentParser(
        prog="pipeline.py",
        description="The ViscoAtlas pipeline, one subcommand per stage.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True, metavar="STAGE")

    p = sub.add_parser("prepare", help="stage 1: checks of the table and the features")
    p.add_argument("--force", action="store_true",
                   help="compute the features again and replace the cache")
    p.add_argument("--check-only", action="store_true",
                   help="run the checks and stop, without computing the "
                        "features")
    p.set_defaults(run=stage_prepare)

    p = sub.add_parser("splits", help="stage 2: the three test sets and the development pool")
    p.set_defaults(run=stage_splits)

    p = sub.add_parser("select", help="stage 3: feature selection and the selection of K")
    p.add_argument("--half", choices=["select", "k"], default=None,
                   help="run one half only: select filters and ranks the "
                        "features, k selects K")
    p.add_argument("--reps", type=int, default=config.FS_N_SUBAGG_REPS,
                   help="number of subsamples of the molecules for the ranking")
    p.add_argument("--jobs", type=int, default=-1,
                   help="number of parallel processes; -1 uses all cores")
    p.add_argument("--k", type=int, default=None, help="evaluate a single K")
    p.add_argument("--k-index", type=int, default=None,
                   help="evaluate the K at this position of K_GRID, for one "
                        "task of a job array")
    p.add_argument("--reduce", action="store_true",
                   help="select K from the stored results of the single K")
    p.add_argument("--nocross", action="store_true",
                   help="product-free comparison: use the feature pool "
                        "without the descriptor-temperature products")
    p.set_defaults(run=stage_select)

    p = sub.add_parser("tune", help="stage 4: hyperparameter search")
    p.add_argument("--models", nargs="*", default=None,
                   help="models to tune; default is all six")
    p.add_argument("--k", type=int, default=None,
                   help="number of features; default is the selected K")
    p.add_argument("--trials", type=int, default=None,
                   help="number of trials per model; default is HP_TRIALS "
                        "of config.py")
    p.add_argument("--collect", action="store_true",
                   help="only merge the searches in results/hpo/ into "
                        "results/hyperparameters.json")
    p.set_defaults(run=stage_tune)

    p = sub.add_parser("evaluate", help="stage 5: final fits and test metrics")
    p.add_argument("--arm", choices=["main", "nocross", "both"], default="both",
                   help="main: with the descriptor-temperature products; "
                        "nocross: the product-free comparison; default is both")
    p.add_argument("--models", nargs="*", default=None,
                   help="models to fit; default is all six")
    p.add_argument("--members", type=int, default=config.N_ENSEMBLE_MEMBERS,
                   help="number of fits that are averaged for one model")
    p.add_argument("--force", action="store_true",
                   help="replace existing metrics and predictions")
    p.add_argument("--save-models", action="store_true",
                   help="save the fits of every model to results/models/ and, "
                        "for the product-free comparison, to "
                        "results/ablation/models_K<K>/. Several GB")
    p.set_defaults(run=stage_evaluate)

    p = sub.add_parser("figures", help="stage 6: figures")
    p.add_argument("--figs", nargs="*", default=None,
                   help="figures to draw, from fig2 to fig7 and figS1 to figS4; "
                        "default is all")
    p.add_argument("--allow-missing", action="store_true",
                   help="exit with status 0 even when a figure could not be "
                        "drawn")
    p.set_defaults(run=stage_figures)
    return ap


def main() -> None:
    """Run the stage named on the command line."""
    args = build_parser().parse_args()
    setup_logging()
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
