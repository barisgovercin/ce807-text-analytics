"""Majority, coursework-grid and revised TF-IDF + Logistic Regression baselines.

scikit-learn 1.10 deprecates ``LogisticRegression(C=...)`` in favour of ``alpha``;
``alpha = 1 / C`` gives identical models, so configurations are still written in terms
of C for comparability with the coursework.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .data import normalise_text
from .preprocessing import PREPROCESSING_CONFIGS, clean_for_tfidf, preprocess_many

REVISED_C_VALUES = (0.1, 1.0, 10.0, 100.0)
ORIGINAL_C_VALUES = (0.1, 1.0, 10.0)


class MajorityBaseline:
    """Always predicts the most frequent training label."""

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> MajorityBaseline:
        counts = pd.Series(list(labels)).value_counts()
        self.label_ = str(sorted(counts[counts == counts.max()].index)[0])
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return np.full(len(texts), self.label_, dtype=object)


def lr_grid() -> list[dict[str, Any]]:
    """16 revised configurations: 2 feature sets x 4 C values x 2 class weightings."""
    grid = []
    for features, class_weight, c in product(("word", "word+char"), (None, "balanced"), REVISED_C_VALUES):
        grid.append(
            {
                "name": f"{features}_C{c:g}_{class_weight or 'unweighted'}",
                "features": features,
                "C": c,
                "class_weight": class_weight,
            }
        )
    return grid


def _logistic(c: float, seed: int, class_weight: str | None = None, max_iter: int = 1000) -> LogisticRegression:
    return LogisticRegression(
        alpha=1.0 / c, solver="lbfgs", max_iter=max_iter, class_weight=class_weight, random_state=seed
    )


def build_lr_pipeline(config: dict[str, Any], seed: int) -> Pipeline:
    word = TfidfVectorizer(preprocessor=clean_for_tfidf, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if config["features"] == "word":
        features: Any = word
    elif config["features"] == "word+char":
        char = TfidfVectorizer(
            preprocessor=clean_for_tfidf, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
        )
        features = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(f"unknown feature set {config['features']!r}")
    return Pipeline(
        [("features", features), ("clf", _logistic(config["C"], seed, config["class_weight"], max_iter=5000))]
    )


def select_lr_by_cv(
    train: pd.DataFrame,
    seed: int,
    grid: list[dict[str, Any]] | None = None,
    n_folds: int = 5,
    n_jobs: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Grouped, stratified k-fold CV on the training split only; macro-F1 decides.

    Ties are broken by grid order (simpler feature set and smaller C come first).
    """
    grid = lr_grid() if grid is None else grid
    texts = train["text"].tolist()
    labels = train["sentiment"].to_numpy()
    groups = pd.factorize(train["text"].map(normalise_text))[0]
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    rows = []
    for config in grid:
        scores = cross_validate(
            build_lr_pipeline(config, seed),
            texts,
            labels,
            groups=groups,
            cv=cv,
            scoring="f1_macro",
            return_train_score=True,
            n_jobs=n_jobs,
        )
        rows.append(
            {
                "name": config["name"],
                "features": config["features"],
                "C": config["C"],
                "class_weight": config["class_weight"] or "none",
                "cv_macro_f1_mean": float(np.mean(scores["test_score"])),
                "cv_macro_f1_std": float(np.std(scores["test_score"])),
                "train_macro_f1": float(np.mean(scores["train_score"])),
                "n_folds": n_folds,
            }
        )
    table = pd.DataFrame(rows)
    best_position = int(np.argmax(table["cv_macro_f1_mean"].to_numpy()))
    return grid[best_position], table


def original_grid() -> list[dict[str, Any]]:
    """The 60 coursework configurations, in the coursework's loop order."""
    return [
        {"config_name": name, "vectorizer": vec, "ngram": ngram, "C": c}
        for name in PREPROCESSING_CONFIGS
        for vec in ("count", "tfidf")
        for ngram in ((1, 1), (1, 2))
        for c in ORIGINAL_C_VALUES
    ]


def build_original_pipeline(config: dict[str, Any], seed: int) -> Pipeline:
    """Coursework pipeline: clean -> vectoriser (defaults, 50k features) -> LR(lbfgs)."""
    vectorizer_cls = CountVectorizer if config["vectorizer"] == "count" else TfidfVectorizer
    return Pipeline(
        [
            ("clean", FunctionTransformer(partial(preprocess_many, config_name=config["config_name"]))),
            ("vectorizer", vectorizer_cls(ngram_range=tuple(config["ngram"]), max_features=50000)),
            ("clf", _logistic(config["C"], seed)),
        ]
    )


def reproduce_original_grid(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    configs: Sequence[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Coursework protocol: fit on the training file, score every configuration on the
    validation file. Selecting the best row of this table *and* reporting its score is
    what the coursework did, so the best score is optimistically biased."""
    wanted = set(configs) if configs is not None else set(PREPROCESSING_CONFIGS)
    rows = []
    for config in original_grid():
        if config["config_name"] not in wanted:
            continue
        model = build_original_pipeline(config, seed).fit(train["text"].tolist(), train["sentiment"])
        train_pred = model.predict(train["text"].tolist())
        val_pred = model.predict(valid["text"].tolist())
        rows.append(
            {
                **{k: (str(v) if k == "ngram" else v) for k, v in config.items()},
                "train_macro_f1": float(f1_score(train["sentiment"], train_pred, average="macro")),
                "val_macro_f1": float(f1_score(valid["sentiment"], val_pred, average="macro")),
                "val_accuracy": float(accuracy_score(valid["sentiment"], val_pred)),
            }
        )
    return pd.DataFrame(rows)
