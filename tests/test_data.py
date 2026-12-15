from pathlib import Path

import pandas as pd
import pytest

from amazon_sentiment import data


def _frame(rows):
    return pd.DataFrame(rows, columns=["sentiment", "text"])


def _synthetic_train(n_groups=200, seed=0):
    """Reviews in duplicate groups of size 1-3, roughly 80 % positive."""
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        label = "positive" if rng.random() < 0.8 else "negative"
        for _ in range(int(rng.integers(1, 4))):
            rows.append((label, f"Review number {g} is {label.upper()}  <br/> "))
    return _frame(rows)


def test_normalise_text_lowercases_strips_html_and_collapses_whitespace():
    assert data.normalise_text("  Great <br/>PRODUCT\n\n works ") == "great product works"


def test_load_labelled_drops_empty_text_and_counts_it(tmp_path):
    path = tmp_path / "train.csv"
    _frame([("positive", "good"), ("negative", None), ("positive", "   "), ("negative", "bad")]).to_csv(
        path, index=False
    )
    frame, n_dropped = data.load_labelled(path)
    assert n_dropped == 2
    assert frame["text"].tolist() == ["good", "bad"]
    assert frame["source_row"].tolist() == [0, 3]


def test_load_labelled_rejects_unknown_labels(tmp_path):
    path = tmp_path / "train.csv"
    _frame([("positive", "good"), ("neutral", "meh")]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="neutral"):
        data.load_labelled(path)


def test_load_labelled_rejects_missing_columns(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"label": ["positive"], "review": ["good"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="sentiment"):
        data.load_labelled(path)


def test_make_splits_groups_never_cross_splits():
    train = _synthetic_train()
    dev = _frame([("positive", "something else entirely")])
    splits = data.make_splits(train, dev, seed=0)
    train_keys = set(splits.train["text"].map(data.normalise_text))
    holdout_keys = set(splits.holdout["text"].map(data.normalise_text))
    assert train_keys.isdisjoint(holdout_keys)
    assert len(splits.train) + len(splits.holdout) == len(train)


def test_make_splits_removes_training_rows_that_duplicate_dev():
    train = _synthetic_train()
    dev = _frame([("positive", "review number 3 is positive"), ("negative", "unrelated")])
    expected_removed = int((train["text"].map(data.normalise_text) == "review number 3 is positive").sum())
    splits = data.make_splits(train, dev, seed=0)
    dev_keys = set(dev["text"].map(data.normalise_text))
    for part in (splits.train, splits.holdout):
        assert dev_keys.isdisjoint(set(part["text"].map(data.normalise_text)))
    assert splits.report["n_removed_dev_overlap"] == expected_removed


def test_make_splits_is_stratified_and_about_the_requested_size():
    train = _synthetic_train(n_groups=600)
    splits = data.make_splits(train, _frame([("positive", "x")]), seed=0, holdout_fraction=0.2)
    share = len(splits.holdout) / len(train)
    assert 0.15 <= share <= 0.25
    pos_train = (splits.train["sentiment"] == "positive").mean()
    pos_holdout = (splits.holdout["sentiment"] == "positive").mean()
    assert abs(pos_train - pos_holdout) < 0.03


def test_make_splits_is_deterministic():
    train = _synthetic_train()
    dev = _frame([("positive", "x")])
    a = data.make_splits(train, dev, seed=7)
    b = data.make_splits(train, dev, seed=7)
    assert a.holdout["source_row"].tolist() == b.holdout["source_row"].tolist()


def test_make_splits_reports_conflicting_label_groups():
    train = _frame(
        [("positive", "ok"), ("negative", "OK"), ("positive", "great"), ("negative", "awful")] * 5
        + [("positive", f"unique {i}") for i in range(40)]
        + [("negative", f"unique neg {i}") for i in range(10)]
    )
    splits = data.make_splits(train, _frame([("positive", "x")]), seed=0)
    assert splits.report["n_conflicting_label_groups"] == 1
    ok_rows = pd.concat([splits.train, splits.holdout])
    ok_rows = ok_rows[ok_rows["text"].map(data.normalise_text) == "ok"]
    in_train = ok_rows["source_row"].isin(splits.train["source_row"])
    assert in_train.all() or (~in_train).all()


def test_assignments_round_trip(tmp_path):
    train_path, dev_path = tmp_path / "train.csv", tmp_path / "valid.csv"
    train = _synthetic_train()
    train.to_csv(train_path, index=False)
    _frame([("positive", "dev review"), ("negative", "another dev review")]).to_csv(dev_path, index=False)

    out_dir = tmp_path / "splits"
    created = data.create_and_save_splits(train_path, dev_path, out_dir, seed=0)
    loaded = data.load_splits(train_path, dev_path, out_dir)

    for name in ("train", "dev", "holdout"):
        assert getattr(loaded, name)["text"].tolist() == getattr(created, name)["text"].tolist()
    assert (out_dir / "manifest.json").exists()


def test_load_splits_detects_changed_source_file(tmp_path):
    train_path, dev_path = tmp_path / "train.csv", tmp_path / "valid.csv"
    _synthetic_train().to_csv(train_path, index=False)
    _frame([("positive", "dev review")]).to_csv(dev_path, index=False)
    data.create_and_save_splits(train_path, dev_path, tmp_path / "splits", seed=0)

    with train_path.open("a") as handle:
        handle.write("positive,an extra row\n")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_splits(train_path, dev_path, tmp_path / "splits")


def test_committed_split_manifest_has_lf_line_endings():
    """Results record the manifest's SHA-256, so a checkout must not convert its line endings."""
    manifest = Path(__file__).resolve().parents[1] / "data" / "splits" / "manifest.json"
    assert b"\r\n" not in manifest.read_bytes()
