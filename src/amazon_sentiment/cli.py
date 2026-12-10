"""Command-line entry point: ``amazon-sentiment <command>`` (or ``python -m amazon_sentiment``).

Typical order::

    amazon-sentiment download-nltk
    amazon-sentiment make-splits
    amazon-sentiment reproduce-original     # coursework protocol, for reference only
    amazon-sentiment reproduce-original-llm # coursework Flan-T5 protocol (GPU recommended)
    amazon-sentiment baselines              # CV on train; dev scores as a check
    amazon-sentiment llm-select             # GPU recommended; selects on dev only
    amazon-sentiment final-eval --system revised_lr   # each system once, on the holdout
    amazon-sentiment compare
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from . import config

SYSTEMS = ("majority", "coursework_lr", "revised_lr", "flan_t5")
REPORTED_COURSEWORK_VAL_F1 = 0.8285  # from the April 2026 report, for comparison only
# Flan-T5 figures from the April 2026 report (macro-F1, accuracy), for comparison only
REPORTED_COURSEWORK_LLM_SIZES = {"google/flan-t5-small": 0.8667, "google/flan-t5-base": 0.8567, "google/flan-t5-large": 0.9646}
REPORTED_COURSEWORK_LLM_PROMPTS = {
    "Prompt_1": (0.9311, 0.9543),
    "Prompt_2": (0.9291, 0.9529),
    "Prompt_3": (0.9331, 0.9557),
    "Prompt_4": (0.9291, 0.9529),
    "Prompt_5": (0.9291, 0.9529),
}
# The coursework seeded everything with the author's registration number; reusing it is
# the only way to draw the same 100-review subset for model-size selection.
COURSEWORK_SEED = 2501385


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _command() -> str:
    return "amazon-sentiment " + " ".join(sys.argv[1:])


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    data_dir = Path(args.data_dir)
    return data_dir / "train.csv", data_dir / "valid.csv", Path(args.splits_dir), Path(args.results_dir)


def _load_splits(args: argparse.Namespace) -> Any:
    from .data import load_splits

    train_path, dev_path, splits_dir, _ = _paths(args)
    if not (splits_dir / "manifest.json").exists():
        raise SystemExit(f"No splits in {splits_dir}. Run `amazon-sentiment make-splits` first.")
    return load_splits(train_path, dev_path, splits_dir)


def _provenance(args: argparse.Namespace) -> dict[str, Any]:
    from .io_utils import environment_info, file_sha256

    _, _, splits_dir, _ = _paths(args)
    manifest = splits_dir / "manifest.json"
    return {
        "command": _command(),
        "created_utc": _now(),
        "seed": args.seed,
        "split_manifest_sha256": file_sha256(manifest) if manifest.exists() else None,
        "environment": environment_info(),
    }


# --------------------------------------------------------------------------- commands


def cmd_download_nltk(args: argparse.Namespace) -> None:
    from .preprocessing import download_nltk_resources, missing_nltk_resources

    fetched = download_nltk_resources()
    still_missing = missing_nltk_resources()
    print(f"downloaded: {fetched or 'nothing (already installed)'}; missing: {still_missing or 'none'}")
    if still_missing:
        raise SystemExit(1)


def cmd_make_splits(args: argparse.Namespace) -> None:
    from .data import create_and_save_splits

    train_path, dev_path, splits_dir, _ = _paths(args)
    splits = create_and_save_splits(train_path, dev_path, splits_dir, seed=args.seed, holdout_fraction=args.holdout_fraction)
    print(f"train={len(splits.train)} dev={len(splits.dev)} holdout={len(splits.holdout)} -> {splits_dir}")


def cmd_reproduce_original(args: argparse.Namespace) -> None:
    import pandas as pd

    from .baselines import reproduce_original_grid
    from .io_utils import write_csv, write_json
    from .preprocessing import missing_nltk_resources

    if missing_nltk_resources():
        raise SystemExit("NLTK resources missing. Run `amazon-sentiment download-nltk` first.")
    train_path, dev_path, _, results_dir = _paths(args)
    # The coursework read the files as they are (3 empty training texts became "").
    train, valid = pd.read_csv(train_path), pd.read_csv(dev_path)
    started = time.perf_counter()
    table = reproduce_original_grid(train, valid, seed=args.seed)
    out_dir = results_dir / "original_protocol"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(table, out_dir / "lr_grid.csv", float_format="%.6f")

    best_score = float(table["val_macro_f1"].max())
    best_rows = table[table["val_macro_f1"] == best_score]
    first_best = best_rows.iloc[0].to_dict()  # the coursework kept the first maximum
    write_json(
        out_dir / "summary.json",
        {
            "protocol": (
                "Coursework protocol: 60 configurations fitted on train.csv and ranked by "
                "macro-F1 on valid.csv; the best validation score is also the reported score, "
                "so it is optimistically biased."
            ),
            "n_configurations": int(len(table)),
            "selected_configuration": first_best,
            "best_val_macro_f1": best_score,
            "n_configurations_tied_at_best": int(len(best_rows)),
            "tied_configurations": best_rows.drop(columns=["train_macro_f1"]).to_dict("records"),
            "reported_in_coursework_val_macro_f1": REPORTED_COURSEWORK_VAL_F1,
            "runtime_seconds": round(time.perf_counter() - started, 1),
            **_provenance(args),
        },
    )
    print(f"best validation macro-F1 {best_score:.4f} ({len(best_rows)} tied) -> {out_dir}")


def cmd_reproduce_original_llm(args: argparse.Namespace) -> None:
    import pandas as pd

    from . import llm
    from .evaluation import classification_metrics
    from .io_utils import write_csv, write_json

    _, dev_path, _, results_dir = _paths(args)
    out_dir = results_dir / "original_protocol"
    valid = pd.read_csv(dev_path)  # as the coursework read it (700 rows, blank text included)
    subset = valid.sample(n=min(100, len(valid)), random_state=COURSEWORK_SEED).reset_index(drop=True)
    device = llm.resolve_device(args.device)
    llm.set_seed(COURSEWORK_SEED)
    started = time.perf_counter()

    size_rows = []
    for model_name in args.models:
        tokenizer, model = llm.load_model(model_name, device)
        run = llm.legacy_classify(model, tokenizer, subset["text"].tolist(), "Prompt_1", device, args.batch_size)
        metrics = classification_metrics(subset["sentiment"], run["predictions"], config.LABELS)
        size_rows.append(
            {
                "model": model_name,
                "subset_macro_f1": metrics["macro_f1"],
                "subset_accuracy": metrics["accuracy"],
                "n_strict_invalid": run["n_strict_invalid"],
                "reported_macro_f1": REPORTED_COURSEWORK_LLM_SIZES.get(model_name),
            }
        )
        print(f"{model_name:24s} 100-review subset macro-F1 {metrics['macro_f1']:.4f}")
        llm.release(model, device)
    sizes = pd.DataFrame(size_rows)
    best_model = str(sizes.loc[sizes["subset_macro_f1"].idxmax(), "model"])  # first maximum, as in the coursework

    tokenizer, model = llm.load_model(best_model, device)
    prompt_rows = []
    for prompt_name in llm.PROMPTS:
        run = llm.legacy_classify(model, tokenizer, valid["text"].tolist(), prompt_name, device, args.batch_size)
        metrics = classification_metrics(valid["sentiment"], run["predictions"], config.LABELS)
        write_json(out_dir / "llm_runs" / f"{best_model.split('/')[-1]}__{prompt_name}.json", {"metrics": metrics, **run})
        reported_f1, reported_acc = REPORTED_COURSEWORK_LLM_PROMPTS[prompt_name]
        prompt_rows.append(
            {
                "prompt": prompt_name,
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
                "n_strict_invalid": run["n_strict_invalid"],
                "reported_macro_f1": reported_f1,
                "reported_accuracy": reported_acc,
            }
        )
        print(f"{prompt_name}: valid macro-F1 {metrics['macro_f1']:.4f} (reported {reported_f1:.4f})")
    llm.release(model, device)
    prompts = pd.DataFrame(prompt_rows)
    write_csv(sizes, out_dir / "llm_model_sizes.csv", float_format="%.6f")
    write_csv(prompts, out_dir / "llm_prompts.csv", float_format="%.6f")
    write_json(
        out_dir / "llm_summary.json",
        {
            "protocol": (
                "Coursework protocol: Flan-T5 size chosen with Prompt 1 on 100 random valid.csv "
                "reviews, then all five prompts scored on valid.csv; reviews cut to 400 characters; "
                "10 generated tokens; lenient parser that defaults to 'positive'. Selection and "
                "reporting share valid.csv, so the best score is optimistic."
            ),
            "selected_model": best_model,
            "best_prompt": str(prompts.loc[prompts["val_macro_f1"].idxmax(), "prompt"]),
            "best_val_macro_f1": float(prompts["val_macro_f1"].max()),
            "reported_in_coursework_best_val_macro_f1": max(f for f, _ in REPORTED_COURSEWORK_LLM_PROMPTS.values()),
            "device": device,
            "runtime_seconds": round(time.perf_counter() - started, 1),
            **_provenance(args),
        },
    )
    print(f"model {best_model}; results -> {out_dir}")


def cmd_baselines(args: argparse.Namespace) -> None:
    from .baselines import (
        MajorityBaseline,
        build_lr_pipeline,
        build_original_pipeline,
        select_lr_by_cv,
    )
    from .evaluation import classification_metrics
    from .io_utils import read_json, write_csv, write_json

    _, _, _, results_dir = _paths(args)
    original_summary = results_dir / "original_protocol" / "summary.json"
    if not original_summary.exists():
        raise SystemExit("Run `amazon-sentiment reproduce-original` first (it fixes the coursework configuration).")
    coursework_config = {
        k: read_json(original_summary)["selected_configuration"][k] for k in ("config_name", "vectorizer", "ngram", "C")
    }
    coursework_config["ngram"] = tuple(int(x) for x in str(coursework_config["ngram"]).strip("()").split(","))

    splits = _load_splits(args)
    train_x, train_y = splits.train["text"].tolist(), splits.train["sentiment"]
    dev_x, dev_y = splits.dev["text"].tolist(), splits.dev["sentiment"]

    started = time.perf_counter()
    best, table = select_lr_by_cv(splits.train, seed=args.seed, n_folds=config.CV_FOLDS, n_jobs=args.n_jobs)
    out_dir = results_dir / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(table, out_dir / "cv_grid.csv", float_format="%.6f")

    models = {
        "majority": MajorityBaseline().fit(train_x, train_y),
        "coursework_lr": build_original_pipeline(coursework_config, args.seed).fit(train_x, train_y),
        "revised_lr": build_lr_pipeline(best, args.seed).fit(train_x, train_y),
    }
    dev_scores = {
        name: classification_metrics(dev_y, model.predict(dev_x), config.LABELS) for name, model in models.items()
    }
    best_row = table[table["name"] == best["name"]].iloc[0].to_dict()
    write_json(
        out_dir / "selection.json",
        {
            "protocol": (
                "All systems are fitted on the training split only. The revised configuration is "
                f"chosen by {config.CV_FOLDS}-fold StratifiedGroupKFold cross-validation on the "
                "training split (macro-F1). Development-set scores are reported as a check and "
                "were not used to choose the revised configuration. The coursework configuration "
                "is the one the coursework picked on valid.csv (= the development set)."
            ),
            "systems": {
                "majority": {"label": models["majority"].label_},
                "coursework_lr": {"config": coursework_config},
                "revised_lr": {"config": best, "cv": best_row},
            },
            "dev_metrics": dev_scores,
            "runtime_seconds": round(time.perf_counter() - started, 1),
            **_provenance(args),
        },
    )
    for name, metrics in dev_scores.items():
        print(f"{name:14s} dev macro-F1 {metrics['macro_f1']:.4f}")
    print(f"revised_lr selected: {best['name']} (CV macro-F1 {best_row['cv_macro_f1_mean']:.4f})")


def cmd_llm_select(args: argparse.Namespace) -> None:
    import pandas as pd

    from . import llm
    from .evaluation import classification_metrics
    from .io_utils import write_csv, write_json

    splits = _load_splits(args)
    _, _, _, results_dir = _paths(args)
    smoke = args.limit is not None
    out_dir = Path(args.out_dir) if args.out_dir else (Path("outputs/llm_smoke") if smoke else results_dir / "llm")
    dev = splits.dev.head(args.limit) if smoke else splits.dev
    unknown = sorted(set(args.prompts) - set(llm.PROMPTS))
    if unknown:
        raise SystemExit(f"unknown prompt(s) {unknown}; choose from {sorted(llm.PROMPTS)}")
    device = llm.resolve_device(args.device)
    llm.set_seed(args.seed)
    rows = []
    for model_name in args.models:
        tokenizer, model = llm.load_model(model_name, device)
        for prompt_name in args.prompts:
            for method in args.methods:
                run = llm.classify(
                    model, tokenizer, dev["text"].tolist(), prompt_name, method, device, batch_size=args.batch_size
                )
                metrics = classification_metrics(dev["sentiment"], run["predictions"], config.LABELS)
                tag = f"{model_name.split('/')[-1]}__{prompt_name}__{method}"
                write_json(
                    out_dir / "dev_runs" / f"{tag}.json",
                    {"model": model_name, "metrics": metrics, "source_rows": dev["source_row"].tolist(), **run},
                )
                rows.append(
                    {
                        "model": model_name,
                        "prompt": prompt_name,
                        "method": method,
                        "dev_macro_f1": metrics["macro_f1"],
                        "dev_accuracy": metrics["accuracy"],
                        "n_invalid": run["n_invalid"],
                        "n_truncated": run["n_truncated"],
                        "seconds": run["seconds"],
                    }
                )
                print(f"{tag:45s} macro-F1 {metrics['macro_f1']:.4f} invalid {run['n_invalid']}")
        llm.release(model, device)

    table = pd.DataFrame(rows)
    write_csv(table, out_dir / "dev_scores.csv", float_format="%.6f")
    # Highest dev macro-F1; ties go to label scoring, then the smaller model, then the lower prompt number.
    order = {m: i for i, m in enumerate(config.LLM_MODELS)}
    ranked = table.assign(
        _method=(table["method"] != "scoring").astype(int), _size=table["model"].map(lambda m: order.get(m, 99))
    ).sort_values(["dev_macro_f1", "_method", "_size", "prompt"], ascending=[False, True, True, True])
    choice = ranked.iloc[0][["model", "prompt", "method", "dev_macro_f1"]].to_dict()
    write_json(
        out_dir / "selection.json",
        {
            "selected": choice,
            "selection_rule": "highest development-set macro-F1 over model x prompt x method",
            "n_candidates": int(len(table)),
            "n_dev": int(len(dev)),
            "limit": args.limit,
            "device": device,
            **_provenance(args),
        },
    )
    print(f"selected {choice} -> {out_dir}")


def _fit_lr_system(name: str, splits: Any, selection: dict[str, Any], seed: int) -> Any:
    from .baselines import MajorityBaseline, build_lr_pipeline, build_original_pipeline

    train_x, train_y = splits.train["text"].tolist(), splits.train["sentiment"]
    if name == "majority":
        return MajorityBaseline().fit(train_x, train_y)
    if name == "coursework_lr":
        cfg = dict(selection["systems"]["coursework_lr"]["config"])
        return build_original_pipeline(cfg, seed).fit(train_x, train_y)
    return build_lr_pipeline(selection["systems"]["revised_lr"]["config"], seed).fit(train_x, train_y)


def cmd_final_eval(args: argparse.Namespace) -> None:
    from .evaluation import bootstrap_ci, classification_metrics
    from .io_utils import read_json, write_json

    splits = _load_splits(args)
    _, _, _, results_dir = _paths(args)
    out_path = results_dir / "final" / f"{args.system}.json"
    if out_path.exists():
        raise SystemExit(
            f"{out_path} exists: the holdout has already been used for {args.system}. "
            "Each system is evaluated on the holdout once; delete the file only if you "
            "deliberately want to discard that result."
        )

    holdout = splits.holdout
    details: dict[str, Any] = {}
    if args.system == "flan_t5":
        from . import llm

        selection_path = results_dir / "llm" / "selection.json"
        if not selection_path.exists():
            raise SystemExit("Run `amazon-sentiment llm-select` first.")
        selection = read_json(selection_path)
        if selection.get("limit") is not None:
            raise SystemExit("The LLM selection was a smoke run (--limit); run the full selection first.")
        chosen = selection["selected"]
        device = llm.resolve_device(args.device)
        llm.set_seed(args.seed)
        tokenizer, model = llm.load_model(chosen["model"], device)
        run = llm.classify(
            model, tokenizer, holdout["text"].tolist(), chosen["prompt"], chosen["method"], device, args.batch_size
        )
        predictions = run.pop("predictions")
        details = {"selected_on_dev": chosen, "device": device, **run}
    else:
        selection_path = results_dir / "baselines" / "selection.json"
        if not selection_path.exists():
            raise SystemExit("Run `amazon-sentiment baselines` first.")
        selection = read_json(selection_path)
        model = _fit_lr_system(args.system, splits, selection, args.seed)
        predictions = [str(p) for p in model.predict(holdout["text"].tolist())]
        details = {"configuration": selection["systems"][args.system]}

    metrics = classification_metrics(holdout["sentiment"], predictions, config.LABELS)
    metrics["macro_f1_ci95"] = bootstrap_ci(
        holdout["sentiment"], predictions, config.LABELS, n_boot=config.BOOTSTRAP_RESAMPLES, seed=args.seed
    )
    write_json(
        out_path,
        {
            "system": args.system,
            "evaluated_on": "internal holdout (used once per system)",
            "metrics": metrics,
            "details": details,
            "source_rows": holdout["source_row"].tolist(),
            "predictions": predictions,
            **_provenance(args),
        },
    )
    ci = metrics["macro_f1_ci95"]
    print(f"{args.system}: holdout macro-F1 {metrics['macro_f1']:.4f} (95% CI {ci['low']:.4f}-{ci['high']:.4f})")


def cmd_compare(args: argparse.Namespace) -> None:
    import pandas as pd

    from .evaluation import mcnemar, paired_bootstrap_difference
    from .io_utils import read_json, write_csv, write_json

    splits = _load_splits(args)
    _, _, _, results_dir = _paths(args)
    final_dir = results_dir / "final"
    runs = {s: read_json(final_dir / f"{s}.json") for s in SYSTEMS if (final_dir / f"{s}.json").exists()}
    if not runs:
        raise SystemExit("No final results yet. Run `amazon-sentiment final-eval --system ...` first.")
    expected_rows = splits.holdout["source_row"].tolist()
    for name, run in runs.items():
        if run["source_rows"] != expected_rows:
            raise SystemExit(f"{name}: predictions are not aligned with the current holdout")

    y_true = splits.holdout["sentiment"].tolist()
    table = pd.DataFrame(
        [
            {
                "system": name,
                "macro_f1": run["metrics"]["macro_f1"],
                "macro_f1_ci_low": run["metrics"]["macro_f1_ci95"]["low"],
                "macro_f1_ci_high": run["metrics"]["macro_f1_ci95"]["high"],
                "accuracy": run["metrics"]["accuracy"],
                "balanced_accuracy": run["metrics"]["balanced_accuracy"],
                "negative_f1": run["metrics"]["per_class"]["negative"]["f1"],
                "positive_f1": run["metrics"]["per_class"]["positive"]["f1"],
                "n_invalid": run["metrics"]["n_invalid"],
                "n": run["metrics"]["n"],
            }
            for name, run in runs.items()
        ]
    )
    write_csv(table, final_dir / "summary.csv", float_format="%.4f")
    pairs = []
    for a, b in combinations(runs, 2):
        pa, pb = runs[a]["predictions"], runs[b]["predictions"]
        pairs.append(
            {
                "a": a,
                "b": b,
                "mcnemar": mcnemar(y_true, pa, pb),
                "macro_f1_difference": paired_bootstrap_difference(
                    y_true, pa, pb, config.LABELS, n_boot=config.BOOTSTRAP_RESAMPLES, seed=args.seed
                ),
            }
        )
    write_json(final_dir / "comparison.json", {"pairs": pairs, **_provenance(args)})
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amazon-sentiment", description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", default=str(config.DATA_DIR))
    parser.add_argument("--splits-dir", default=str(config.SPLITS_DIR))
    parser.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=config.SEED)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download-nltk", help="download the NLTK corpora used by preprocessing").set_defaults(
        func=cmd_download_nltk
    )
    p = sub.add_parser("make-splits", help="create the train / dev / holdout split files")
    p.add_argument("--holdout-fraction", type=float, default=config.HOLDOUT_FRACTION)
    p.set_defaults(func=cmd_make_splits)

    sub.add_parser("reproduce-original", help="rerun the 60-configuration coursework grid").set_defaults(
        func=cmd_reproduce_original
    )
    p = sub.add_parser("reproduce-original-llm", help="rerun the coursework Flan-T5 protocol (GPU recommended)")
    p.add_argument("--models", nargs="+", default=list(config.LLM_MODELS))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=config.LLM_BATCH_SIZE)
    p.set_defaults(func=cmd_reproduce_original_llm)

    p = sub.add_parser("baselines", help="majority, coursework and CV-selected LR baselines")
    p.add_argument("--n-jobs", type=int, default=None)
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("llm-select", help="score Flan-T5 sizes x prompts x methods on the dev set")
    p.add_argument("--models", nargs="+", default=list(config.LLM_MODELS))
    p.add_argument("--prompts", nargs="+", default=[f"Prompt_{i}" for i in range(1, 6)])
    p.add_argument("--methods", nargs="+", default=["scoring", "generate"], choices=["scoring", "generate"])
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=config.LLM_BATCH_SIZE)
    p.add_argument("--limit", type=int, default=None, help="smoke test on the first N dev reviews (not for reporting)")
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_llm_select)

    p = sub.add_parser("final-eval", help="evaluate one system on the holdout (once)")
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=config.LLM_BATCH_SIZE)
    p.set_defaults(func=cmd_final_eval)

    sub.add_parser("compare", help="table, McNemar tests and paired bootstrap on holdout results").set_defaults(
        func=cmd_compare
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
