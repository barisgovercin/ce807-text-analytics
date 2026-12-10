"""Metrics, bootstrap confidence intervals and paired significance tests.

Predictions outside the label set (for example ``"invalid"`` from the strict LLM
parser) are scored as errors: they count against the true class's recall and are not
credited to any class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _as_array(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    return np.asarray(list(values), dtype=object)


def _encode(values: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    codes = np.full(len(values), -1, dtype=np.int64)
    for code, label in enumerate(labels):
        codes[values == label] = code
    return codes


def _macro_f1_codes(true: np.ndarray, pred: np.ndarray, n_labels: int) -> float:
    scores = []
    for code in range(n_labels):
        tp = np.sum((pred == code) & (true == code))
        fp = np.sum((pred == code) & (true != code))
        fn = np.sum((pred != code) & (true == code))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores))


def classification_metrics(y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[str]) -> dict[str, Any]:
    true, pred = _as_array(y_true), _as_array(y_pred)
    labels = list(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, average=None, zero_division=0
    )
    matrix = confusion_matrix(true, pred, labels=labels)
    return {
        "n": int(len(true)),
        "accuracy": float(np.mean(true == pred)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": {"labels": labels, "matrix": matrix.tolist()},
        "n_invalid": int(np.sum(~np.isin(pred, labels))),
    }


def bootstrap_ci(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Percentile bootstrap interval for macro-F1."""
    true = _encode(_as_array(y_true), labels)
    pred = _encode(_as_array(y_pred), labels)
    rng = np.random.default_rng(seed)
    n = len(true)
    scores = [
        _macro_f1_codes(true[idx], pred[idx], len(labels))
        for idx in (rng.integers(0, n, n) for _ in range(n_boot))
    ]
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return {
        "metric": "macro_f1",
        "low": float(low),
        "high": float(high),
        "confidence": 1 - alpha,
        "n_boot": n_boot,
        "seed": seed,
        "method": "percentile bootstrap over reviews",
    }


def paired_bootstrap_difference(
    y_true: Sequence[Any],
    pred_a: Sequence[Any],
    pred_b: Sequence[Any],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Macro-F1(a) - macro-F1(b) with a paired percentile bootstrap interval."""
    true = _encode(_as_array(y_true), labels)
    a = _encode(_as_array(pred_a), labels)
    b = _encode(_as_array(pred_b), labels)
    k = len(labels)
    rng = np.random.default_rng(seed)
    n = len(true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas.append(_macro_f1_codes(true[idx], a[idx], k) - _macro_f1_codes(true[idx], b[idx], k))
    low, high = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {
        "delta": _macro_f1_codes(true, a, k) - _macro_f1_codes(true, b, k),
        "low": float(low),
        "high": float(high),
        "confidence": 1 - alpha,
        "n_boot": n_boot,
        "seed": seed,
    }


def mcnemar(y_true: Sequence[Any], pred_a: Sequence[Any], pred_b: Sequence[Any]) -> dict[str, Any]:
    """Exact (binomial) two-sided McNemar test on per-review correctness."""
    true = _as_array(y_true)
    a_ok = _as_array(pred_a) == true
    b_ok = _as_array(pred_b) == true
    only_a = int(np.sum(a_ok & ~b_ok))
    only_b = int(np.sum(~a_ok & b_ok))
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else float(binomtest(min(only_a, only_b), discordant, 0.5).pvalue)
    return {
        "test": "exact McNemar (two-sided binomial on discordant pairs)",
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_correct": int(np.sum(a_ok & b_ok)),
        "both_wrong": int(np.sum(~a_ok & ~b_ok)),
        "p_value": min(1.0, p_value),
    }
