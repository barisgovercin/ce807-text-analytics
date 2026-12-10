"""Text cleaning.

``preprocess_text`` and ``PREPROCESSING_CONFIGS`` reproduce the coursework rules
exactly. NLTK resources are loaded lazily, the first time a configuration that needs
them is used. Nothing is downloaded at import time; run
``amazon-sentiment download-nltk`` once (or ``python -m nltk.downloader stopwords
wordnet omw-1.4``) before using the stop-word or lemmatisation configurations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from typing import Any

NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}

PREPROCESSING_CONFIGS: dict[str, dict[str, bool]] = {
    "raw": {"lowercase": False, "remove_html": False, "remove_punct": False},
    "basic": {"lowercase": True, "remove_html": True, "remove_punct": True},
    "stopwords": {"lowercase": True, "remove_html": True, "remove_punct": True, "remove_stopwords": True},
    "stemming": {
        "lowercase": True,
        "remove_html": True,
        "remove_punct": True,
        "remove_stopwords": True,
        "use_stemming": True,
    },
    "lemmatization": {
        "lowercase": True,
        "remove_html": True,
        "remove_punct": True,
        "remove_stopwords": True,
        "use_lemmatization": True,
    },
}

_HTML_TAG = re.compile(r"<[^>]+>")
_PUNCT = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")


def missing_nltk_resources() -> list[str]:
    import nltk

    missing = []
    for name, resource in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            try:
                nltk.data.find(resource + ".zip")
            except LookupError:
                missing.append(name)
    return missing


def download_nltk_resources() -> list[str]:
    """Download the NLTK corpora used by the stop-word and lemmatisation configurations."""
    import nltk

    missing = missing_nltk_resources()
    for name in missing:
        nltk.download(name, quiet=True)
    return missing


@cache
def _stop_words() -> frozenset[str]:
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError as exc:  # pragma: no cover - depends on the machine
        raise LookupError(
            "NLTK stop words are not installed. Run `amazon-sentiment download-nltk`."
        ) from exc


@cache
def _stemmer() -> Any:
    from nltk.stem import PorterStemmer

    return PorterStemmer()


@cache
def _lemmatizer() -> Any:
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


def preprocess_text(
    text: object,
    lowercase: bool = True,
    remove_html: bool = True,
    remove_punct: bool = True,
    remove_stopwords: bool = False,
    use_stemming: bool = False,
    use_lemmatization: bool = False,
) -> str:
    """The coursework cleaning function (behaviour unchanged)."""
    if not isinstance(text, str):
        return ""
    if remove_html:
        text = _HTML_TAG.sub(" ", text)
    if lowercase:
        text = text.lower()
    if remove_punct:
        text = _PUNCT.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    if remove_stopwords or use_stemming or use_lemmatization:
        words = text.split()
        if remove_stopwords:
            stop = _stop_words()
            words = [w for w in words if w not in stop]
        if use_stemming:
            words = [_stemmer().stem(w) for w in words]
        if use_lemmatization:
            try:
                words = [_lemmatizer().lemmatize(w) for w in words]
            except LookupError as exc:  # pragma: no cover - depends on the machine
                raise LookupError(
                    "NLTK WordNet is not installed. Run `amazon-sentiment download-nltk`."
                ) from exc
        text = " ".join(words)
    return text


def preprocess_many(texts: Iterable[object], config_name: str) -> list[str]:
    config = PREPROCESSING_CONFIGS[config_name]
    return [preprocess_text(t, **config) for t in texts]


def clean_for_tfidf(text: object) -> str:
    """Cleaning for the revised baselines: HTML removed and lower-cased, punctuation kept
    (character n-grams can use '!!' or ':('; the word tokenizer ignores it anyway)."""
    return preprocess_text(text, lowercase=True, remove_html=True, remove_punct=False)
