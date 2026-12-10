import numpy as np
import pytest

from amazon_sentiment import evaluation

LABELS = ("negative", "positive")


def test_classification_metrics_against_hand_computed_values():
    y_true = ["positive"] * 6 + ["negative"] * 4
    y_pred = ["positive"] * 5 + ["negative"] + ["negative"] * 3 + ["positive"]
    m = evaluation.classification_metrics(y_true, y_pred, LABELS)
    # positive: tp=5 fp=1 fn=1 -> p=r=f1=5/6 ; negative: tp=3 fp=1 fn=1 -> 3/4
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["per_class"]["positive"]["f1"] == pytest.approx(5 / 6)
    assert m["per_class"]["negative"]["f1"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx((5 / 6 + 0.75) / 2)
    assert m["confusion_matrix"] == {"labels": list(LABELS), "matrix": [[3, 1], [1, 5]]}
    assert m["n"] == 10
    assert m["n_invalid"] == 0


def test_invalid_predictions_count_as_errors_not_as_a_class():
    y_true = ["positive", "positive", "negative", "negative"]
    y_pred = ["positive", "invalid", "negative", "invalid"]
    m = evaluation.classification_metrics(y_true, y_pred, LABELS)
    assert m["n_invalid"] == 2
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["per_class"]["positive"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["positive"]["precision"] == pytest.approx(1.0)
    assert m["confusion_matrix"]["matrix"] == [[1, 0], [0, 1]]


def test_bootstrap_ci_brackets_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y_true = rng.choice(LABELS, size=300, p=[0.2, 0.8])
    y_pred = np.where(rng.random(300) < 0.85, y_true, np.where(y_true == "positive", "negative", "positive"))
    a = evaluation.bootstrap_ci(y_true, y_pred, LABELS, n_boot=300, seed=1)
    b = evaluation.bootstrap_ci(y_true, y_pred, LABELS, n_boot=300, seed=1)
    point = evaluation.classification_metrics(y_true, y_pred, LABELS)["macro_f1"]
    assert a == b
    assert a["low"] <= point <= a["high"]


def test_mcnemar_exact_test():
    y_true = ["positive"] * 20
    a = ["positive"] * 20
    b = ["positive"] * 10 + ["negative"] * 10
    result = evaluation.mcnemar(y_true, a, b)
    assert result["only_a_correct"] == 10 and result["only_b_correct"] == 0
    assert result["p_value"] == pytest.approx(2 * 0.5**10)
    swapped = evaluation.mcnemar(y_true, b, a)
    assert swapped["p_value"] == pytest.approx(result["p_value"])


def test_mcnemar_identical_predictions_gives_p_one():
    result = evaluation.mcnemar(["positive", "negative"], ["positive"] * 2, ["positive"] * 2)
    assert result["p_value"] == 1.0


def test_paired_bootstrap_difference_sign():
    rng = np.random.default_rng(3)
    y_true = rng.choice(LABELS, size=400, p=[0.3, 0.7])
    good = np.where(rng.random(400) < 0.95, y_true, "negative")
    bad = np.where(rng.random(400) < 0.70, y_true, "negative")
    diff = evaluation.paired_bootstrap_difference(y_true, good, bad, LABELS, n_boot=300, seed=0)
    assert diff["delta"] > 0 and diff["low"] > 0
