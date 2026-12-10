import subprocess
import sys

from amazon_sentiment import preprocessing


def test_basic_cleaning_matches_original_coursework_rules():
    text = "Great <b>value</b>!!  Works,   as described."
    assert preprocessing.preprocess_text(text) == "great value works as described"


def test_raw_configuration_leaves_text_untouched_apart_from_whitespace():
    config = preprocessing.PREPROCESSING_CONFIGS["raw"]
    assert preprocessing.preprocess_text("Great <b>Value</b>!!", **config) == "Great <b>Value</b>!!"


def test_non_string_input_becomes_empty_string():
    assert preprocessing.preprocess_text(None) == ""
    assert preprocessing.preprocess_text(float("nan")) == ""


def test_stopword_removal_and_stemming():
    config = preprocessing.PREPROCESSING_CONFIGS["stemming"]
    assert preprocessing.preprocess_text("The batteries are working", **config) == "batteri work"


def test_tfidf_cleaning_keeps_punctuation_for_character_features():
    assert preprocessing.clean_for_tfidf("NOT good <br/>at all!!") == "not good at all!!"


def test_importing_the_package_downloads_nothing_and_creates_no_directories(tmp_path):
    code = (
        "import nltk, sys\n"
        "calls = []\n"
        "nltk.download = lambda *a, **k: calls.append(a)\n"
        "import amazon_sentiment.preprocessing, amazon_sentiment.data, amazon_sentiment.cli\n"
        "sys.exit(len(calls))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []


def test_result_files_use_utf8_and_unix_line_endings(tmp_path):
    import pandas as pd

    from amazon_sentiment.io_utils import read_json, write_csv, write_json

    write_json(tmp_path / "a.json", {"text": "café ’quote’"})
    write_csv(pd.DataFrame({"x": ["é", "b"]}), tmp_path / "a.csv")
    assert b"\r\n" not in (tmp_path / "a.json").read_bytes()
    assert (tmp_path / "a.csv").read_bytes() == "x\né\nb\n".encode()
    assert read_json(tmp_path / "a.json")["text"] == "café ’quote’"
