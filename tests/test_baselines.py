import numpy as np
import pandas as pd

from amazon_sentiment import baselines


def _toy_reviews(n=160, seed=0):
    rng = np.random.default_rng(seed)
    pos_words = ["great", "love", "excellent", "perfect", "works"]
    neg_words = ["broke", "awful", "refund", "terrible", "useless"]
    rows = []
    for i in range(n):
        label = "positive" if rng.random() < 0.7 else "negative"
        words = rng.choice(pos_words if label == "positive" else neg_words, size=3)
        rows.append((label, f"item {i} " + " ".join(words)))
    return pd.DataFrame(rows, columns=["sentiment", "text"])


def test_majority_baseline_predicts_training_majority():
    train = _toy_reviews()
    model = baselines.MajorityBaseline().fit(train["text"], train["sentiment"])
    assert set(model.predict(["anything", "else"])) == {"positive"}


def test_revised_grid_is_small_and_explicit():
    grid = baselines.lr_grid()
    assert len(grid) == 16
    assert {g["features"] for g in grid} == {"word", "word+char"}
    assert {g["class_weight"] for g in grid} == {None, "balanced"}


def test_cv_selection_is_deterministic_and_reports_every_candidate():
    train = _toy_reviews()
    grid = baselines.lr_grid()[:3]
    best_a, table_a = baselines.select_lr_by_cv(train, seed=0, grid=grid, n_folds=3)
    best_b, table_b = baselines.select_lr_by_cv(train, seed=0, grid=grid, n_folds=3)
    assert best_a == best_b
    assert len(table_a) == 3
    assert {"cv_macro_f1_mean", "cv_macro_f1_std", "train_macro_f1"} <= set(table_a.columns)
    assert table_a.equals(table_b)


def test_fitted_pipeline_separates_toy_classes():
    train = _toy_reviews()
    config = next(g for g in baselines.lr_grid() if g["name"] == "word_C10_unweighted")
    model = baselines.build_lr_pipeline(config, seed=0).fit(train["text"], train["sentiment"])
    assert list(model.predict(["love it great", "awful refund"])) == ["positive", "negative"]


def test_original_grid_has_sixty_configurations_and_labels_its_protocol():
    train, valid = _toy_reviews(120, seed=1), _toy_reviews(40, seed=2)
    table = baselines.reproduce_original_grid(train, valid, configs=("raw", "basic"))
    assert len(table) == 2 * 2 * 2 * 3
    assert len(baselines.original_grid()) == 60
    assert {"val_macro_f1", "val_accuracy", "train_macro_f1"} <= set(table.columns)
