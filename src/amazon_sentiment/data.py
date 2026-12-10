"""Loading, validating and splitting the labelled review files.

Split design
------------
* ``dev``     - the original ``valid.csv`` (700 reviews), used for LLM model/prompt
                selection and as a secondary check for the TF-IDF models.
* ``holdout`` - about 20 % of the original ``train.csv``, stratified by label and
                grouped by normalised text so that duplicate reviews never sit on both
                sides of a split. Used once per system, for the final comparison.
* ``train``   - the rest of ``train.csv``; Logistic Regression is fitted and
                cross-validated here only.

Training rows whose normalised text also appears in ``dev`` are removed, so neither
evaluation set shares a review text with the training data. The official
``test.csv`` has no labels and is not used for evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import LABELS
from .io_utils import file_sha256, read_json, write_csv, write_json

REQUIRED_COLUMNS = ("sentiment", "text")
ASSIGNMENTS_FILE = "assignments.csv"
MANIFEST_FILE = "manifest.json"

_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    dev: pd.DataFrame
    holdout: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)


def normalise_text(text: object) -> str:
    """Key used to detect duplicate reviews: lower case, no HTML tags, single spaces."""
    text = _HTML_TAG.sub(" ", str(text).lower())
    return _WHITESPACE.sub(" ", text).strip()


def load_labelled(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Read a labelled CSV, drop reviews with empty text and validate the labels.

    Returns the cleaned frame (columns ``source_row``, ``sentiment``, ``text``) and
    the number of rows dropped because their text was missing or blank.
    """
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing}; expected {REQUIRED_COLUMNS}")

    frame = frame.assign(source_row=range(len(frame)))
    text = frame["text"]
    empty = text.isna() | text.astype(str).str.strip().eq("")
    frame = frame.loc[~empty, ["source_row", "sentiment", "text"]].reset_index(drop=True)
    frame["text"] = frame["text"].astype(str)

    unknown = sorted(set(frame["sentiment"].astype(str)) - set(LABELS))
    if unknown:
        raise ValueError(f"{path}: unexpected label(s) {unknown}; expected {LABELS}")
    return frame, int(empty.sum())


def _with_source_row(frame: pd.DataFrame) -> pd.DataFrame:
    if "source_row" in frame.columns:
        return frame.reset_index(drop=True)
    return frame.reset_index(drop=True).assign(source_row=range(len(frame)))


def _class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["sentiment"].value_counts()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def make_splits(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    seed: int,
    holdout_fraction: float = 0.2,
) -> Splits:
    """Carve a grouped, stratified holdout out of ``train``; keep ``dev`` unchanged."""
    if not 0.0 < holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be in (0, 0.5)")
    n_folds = round(1.0 / holdout_fraction)

    train = _with_source_row(train)
    dev = _with_source_row(dev)
    keys = train["text"].map(normalise_text)
    dev_keys = set(dev["text"].map(normalise_text))

    overlap = keys.isin(dev_keys)
    kept = train.loc[~overlap].reset_index(drop=True)
    kept_keys = keys.loc[~overlap].reset_index(drop=True)
    groups, _ = pd.factorize(kept_keys)

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_idx, holdout_idx = next(splitter.split(kept, kept["sentiment"], groups))

    labels_per_group = kept.groupby(kept_keys)["sentiment"].nunique()
    group_sizes = kept_keys.value_counts()
    report = {
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "method": (
            f"First fold of StratifiedGroupKFold(n_splits={n_folds}, shuffle=True) on the "
            "original training file; groups are normalised review texts."
        ),
        "n_train_input": int(len(train)),
        "n_removed_dev_overlap": int(overlap.sum()),
        "n_duplicate_groups": int((group_sizes > 1).sum()),
        "n_rows_in_duplicate_groups": int(group_sizes[group_sizes > 1].sum()),
        "n_conflicting_label_groups": int((labels_per_group > 1).sum()),
        "sizes": {"train": len(train_idx), "dev": int(len(dev)), "holdout": len(holdout_idx)},
        "class_counts": {
            "train": _class_counts(kept.iloc[train_idx]),
            "dev": _class_counts(dev),
            "holdout": _class_counts(kept.iloc[holdout_idx]),
        },
    }
    return Splits(
        train=kept.iloc[train_idx].reset_index(drop=True),
        dev=dev,
        holdout=kept.iloc[holdout_idx].reset_index(drop=True),
        report=report,
    )


def create_and_save_splits(
    train_path: str | Path,
    dev_path: str | Path,
    out_dir: str | Path,
    seed: int,
    holdout_fraction: float = 0.2,
) -> Splits:
    """Build the splits and write ``assignments.csv`` plus ``manifest.json``."""
    out_dir = Path(out_dir)
    train, n_empty_train = load_labelled(train_path)
    dev, n_empty_dev = load_labelled(dev_path)
    splits = make_splits(train, dev, seed=seed, holdout_fraction=holdout_fraction)

    assignments = pd.concat(
        [
            pd.DataFrame({"source_file": "train", "source_row": splits.train["source_row"], "split": "train"}),
            pd.DataFrame({"source_file": "train", "source_row": splits.holdout["source_row"], "split": "holdout"}),
            pd.DataFrame({"source_file": "dev", "source_row": splits.dev["source_row"], "split": "dev"}),
        ],
        ignore_index=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(assignments, out_dir / ASSIGNMENTS_FILE)

    report = dict(splits.report)
    report["n_dropped_empty_text"] = {"train": n_empty_train, "dev": n_empty_dev}
    write_json(
        out_dir / MANIFEST_FILE,
        {
            "sources": {
                "train": {"path": str(train_path), "sha256": file_sha256(train_path)},
                "dev": {"path": str(dev_path), "sha256": file_sha256(dev_path)},
            },
            "report": report,
        },
    )
    return Splits(splits.train, splits.dev, splits.holdout, report)


def load_splits(train_path: str | Path, dev_path: str | Path, splits_dir: str | Path) -> Splits:
    """Rebuild the saved splits, refusing to run if a source file has changed."""
    splits_dir = Path(splits_dir)
    manifest = read_json(splits_dir / MANIFEST_FILE)
    for name, path in (("train", train_path), ("dev", dev_path)):
        expected = manifest["sources"][name]["sha256"]
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(
                f"SHA-256 of {path} ({actual[:12]}...) does not match the split manifest "
                f"({expected[:12]}...). Re-create the splits or restore the original file."
            )

    train, _ = load_labelled(train_path)
    dev, _ = load_labelled(dev_path)
    assignments = pd.read_csv(splits_dir / ASSIGNMENTS_FILE)

    def select(frame: pd.DataFrame, source: str, split: str) -> pd.DataFrame:
        rows = assignments.loc[
            (assignments["source_file"] == source) & (assignments["split"] == split), "source_row"
        ]
        chosen = frame.loc[frame["source_row"].isin(set(rows))]
        if len(chosen) != len(rows):
            raise ValueError(f"split '{split}': {len(rows)} rows assigned but {len(chosen)} found")
        return chosen.sort_values("source_row").reset_index(drop=True)

    return Splits(
        train=select(train, "train", "train"),
        dev=select(dev, "dev", "dev"),
        holdout=select(train, "train", "holdout"),
        report=manifest["report"],
    )
