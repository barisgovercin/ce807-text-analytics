import json

import numpy as np
import pandas as pd
import pytest

from amazon_sentiment import cli
from amazon_sentiment.preprocessing import missing_nltk_resources


def _reviews(n, seed):
    rng = np.random.default_rng(seed)
    pos = ["great", "love", "excellent", "perfect", "sturdy", "works"]
    neg = ["broke", "awful", "refund", "terrible", "useless", "returned"]
    rows = []
    for i in range(n):
        label = "positive" if rng.random() < 0.75 else "negative"
        words = " ".join(rng.choice(pos if label == "positive" else neg, size=4))
        rows.append((label, f"Item {seed}-{i}: {words}", 67))
    return pd.DataFrame(rows, columns=["sentiment", "text", "data_id"])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    data_dir = tmp_path / "data" / "67"
    data_dir.mkdir(parents=True)
    _reviews(300, 1).to_csv(data_dir / "train.csv", index=False)
    _reviews(60, 2).to_csv(data_dir / "valid.csv", index=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _fake_original_summary(root):
    path = root / "results" / "original_protocol" / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"selected_configuration": {"config_name": "basic", "vectorizer": "tfidf", "ngram": "(1, 1)", "C": 10.0}})
    )


def test_full_cpu_pipeline_and_single_use_holdout(workspace, capsys):
    cli.main(["make-splits"])
    _fake_original_summary(workspace)
    cli.main(["baselines"])
    selection = json.loads((workspace / "results/baselines/selection.json").read_text())
    assert set(selection["dev_metrics"]) == {"majority", "coursework_lr", "revised_lr"}
    assert len(pd.read_csv(workspace / "results/baselines/cv_grid.csv")) == 16

    for system in ("majority", "coursework_lr", "revised_lr"):
        cli.main(["final-eval", "--system", system])
    with pytest.raises(SystemExit, match="already been used"):
        cli.main(["final-eval", "--system", "revised_lr"])

    cli.main(["compare"])
    summary = pd.read_csv(workspace / "results/final/summary.csv")
    assert set(summary["system"]) == {"majority", "coursework_lr", "revised_lr"}
    comparison = json.loads((workspace / "results/final/comparison.json").read_text())
    assert len(comparison["pairs"]) == 3
    result = json.loads((workspace / "results/final/revised_lr.json").read_text())
    assert result["metrics"]["macro_f1"] > 0.9
    assert result["environment"]["packages"]["scikit-learn"]


def test_final_eval_for_the_llm_requires_a_full_dev_selection(workspace):
    cli.main(["make-splits"])
    with pytest.raises(SystemExit, match="llm-select"):
        cli.main(["final-eval", "--system", "flan_t5"])
    smoke = workspace / "results/llm/selection.json"
    smoke.parent.mkdir(parents=True)
    smoke.write_text(json.dumps({"selected": {}, "limit": 20}))
    with pytest.raises(SystemExit, match="smoke"):
        cli.main(["final-eval", "--system", "flan_t5"])


def test_commands_explain_missing_prerequisites(workspace):
    with pytest.raises(SystemExit, match="make-splits"):
        cli.main(["compare"])
    cli.main(["make-splits"])
    with pytest.raises(SystemExit, match="reproduce-original"):
        cli.main(["baselines"])
    with pytest.raises(SystemExit, match="No final results"):
        cli.main(["compare"])


@pytest.mark.skipif(bool(missing_nltk_resources()), reason="NLTK corpora not installed")
def test_reproduce_original_writes_sixty_rows(workspace):
    cli.main(["reproduce-original"])
    table = pd.read_csv(workspace / "results/original_protocol/lr_grid.csv")
    summary = json.loads((workspace / "results/original_protocol/summary.json").read_text())
    assert len(table) == 60
    assert summary["best_val_macro_f1"] == pytest.approx(table["val_macro_f1"].max())
    assert summary["selected_configuration"]["config_name"] in {"raw", "basic", "stopwords", "stemming", "lemmatization"}


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace model loading and inference with a keyword rule; no torch needed."""
    from fakes import FakeTokenizer

    from amazon_sentiment import llm

    positive_words = ("great", "love", "excellent", "perfect", "sturdy", "works")

    def score(model, tokenizer, prompts, label_ids, device, batch_size=8):
        review = [p.split("Review: ")[-1] for p in prompts]
        pos = np.array([any(w in r for w in positive_words) for r in review], dtype=float)
        return np.stack([-pos, pos - 1], axis=1)  # columns follow LABELS = (negative, positive)

    def generate(model, tokenizer, prompts, device, batch_size=8, max_new_tokens=10, truncate_to=None):
        return ["Positive." if s[1] > s[0] else "it is negative" for s in score(None, None, prompts, None, None)]

    monkeypatch.setattr(llm, "load_model", lambda name, device: (FakeTokenizer(), object()))
    monkeypatch.setattr(llm, "score_labels", score)
    monkeypatch.setattr(llm, "generate_outputs", generate)
    monkeypatch.setattr(llm, "set_seed", lambda seed: None)
    return llm


def test_llm_selection_uses_dev_only_and_final_eval_uses_the_choice(workspace, fake_llm):
    cli.main(["make-splits"])
    cli.main(["llm-select", "--models", "google/flan-t5-small", "--prompts", "Prompt_1", "Prompt_5", "--device", "cpu"])
    scores = pd.read_csv(workspace / "results/llm/dev_scores.csv")
    assert len(scores) == 4
    generated = scores[scores["method"] == "generate"]
    assert (generated["n_invalid"] > 0).all()  # "it is negative" is rejected by the strict parser
    selection = json.loads((workspace / "results/llm/selection.json").read_text())
    assert selection["selected"]["method"] == "scoring"
    assert selection["selected"]["prompt"] == "Prompt_1"  # tie on dev -> lower prompt number
    assert selection["n_dev"] == 60

    cli.main(["final-eval", "--system", "flan_t5", "--device", "cpu"])
    result = json.loads((workspace / "results/final/flan_t5.json").read_text())
    assert result["details"]["selected_on_dev"]["prompt"] == "Prompt_1"
    assert result["metrics"]["n"] == len(result["predictions"])


def test_llm_select_rejects_unknown_prompts(workspace, fake_llm):
    cli.main(["make-splits"])
    with pytest.raises(SystemExit, match="unknown prompt"):
        cli.main(["llm-select", "--prompts", "Prompt_9", "--device", "cpu"])


def test_smoke_selection_goes_to_outputs_not_results(workspace, fake_llm):
    cli.main(["make-splits"])
    cli.main(["llm-select", "--models", "google/flan-t5-small", "--prompts", "Prompt_1", "--limit", "5", "--device", "cpu"])
    assert (workspace / "outputs/llm_smoke/selection.json").exists()
    assert not (workspace / "results/llm").exists()


def test_reproduce_original_llm_follows_the_coursework_protocol(workspace, fake_llm):
    cli.main(["reproduce-original-llm", "--models", "google/flan-t5-small", "google/flan-t5-base", "--device", "cpu"])
    out = workspace / "results/original_protocol"
    sizes = pd.read_csv(out / "llm_model_sizes.csv")
    prompts = pd.read_csv(out / "llm_prompts.csv")
    summary = json.loads((out / "llm_summary.json").read_text())
    assert list(sizes["model"]) == ["google/flan-t5-small", "google/flan-t5-base"]
    assert len(prompts) == 5 and prompts["reported_macro_f1"].max() == pytest.approx(0.9331)
    assert summary["selected_model"] == "google/flan-t5-small"  # tie -> first, as in the coursework
    run = json.loads((out / "llm_runs/flan-t5-small__Prompt_3.json").read_text())
    assert run["n"] == 60  # the full valid.csv, read as the coursework read it
    assert set(run["predictions"]) <= {"positive", "negative"}  # lenient parser never abstains
    assert run["n_strict_invalid"] > 0  # "it is negative" would be invalid under the strict parser
