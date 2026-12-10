import numpy as np
import pytest
from fakes import FakeTokenizer

from amazon_sentiment import llm


def test_original_prompts_are_kept_verbatim():
    assert set(llm.PROMPTS) == {f"Prompt_{i}" for i in range(1, 6)}
    assert llm.PROMPTS["Prompt_1"].endswith("Review: {text} Sentiment:")
    assert llm.PROMPTS["Prompt_5"].endswith("Review: {text}\nLabel:")
    assert set(llm.PROMPT_NOTES) == set(llm.PROMPTS)


@pytest.mark.parametrize(
    ("raw", "label"),
    [("positive", "positive"), (" Negative.\n", "negative"), ("'positive'", "positive"), ("POSITIVE!", "positive")],
)
def test_parser_accepts_exact_labels(raw, label):
    result = llm.parse_label(raw)
    assert result.label == label and result.status == "valid"


@pytest.mark.parametrize(
    "raw",
    ["", "positive review", "positive or negative", "pos", "good", "The sentiment is negative", "neutral"],
)
def test_parser_rejects_everything_else_without_a_default_class(raw):
    result = llm.parse_label(raw)
    assert result.status == "invalid"
    assert result.label == llm.INVALID


def test_short_review_is_not_truncated():
    tok = FakeTokenizer()
    built = llm.build_prompt("Review: {text} Sentiment:", "works well", tok, max_input_tokens=20)
    assert built.text == "Review: works well Sentiment:"
    assert not built.truncated


def test_long_review_is_cut_by_tokens_and_the_prompt_suffix_survives():
    tok = FakeTokenizer()
    review = " ".join(f"w{i}" for i in range(100))
    built = llm.build_prompt("Review: {text} Sentiment:", review, tok, max_input_tokens=20)
    assert built.truncated
    assert built.text.endswith("Sentiment:")
    assert built.text.startswith("Review: w0 w1")
    assert len(tok.encode(built.text)) <= 20


def test_template_longer_than_budget_raises():
    tok = FakeTokenizer()
    with pytest.raises(ValueError, match="template"):
        llm.build_prompt("a b c d e f g h {text}", "review", tok, max_input_tokens=5)


def test_label_token_ids_require_single_distinct_tokens():
    tok = FakeTokenizer()
    assert llm.label_token_ids(tok, ("positive", "negative")) == [10, 11]
    with pytest.raises(ValueError, match="2 tokens"):
        llm.label_token_ids(tok, ("positive", "two tokens"))


def test_scores_to_labels_uses_argmax_over_label_order():
    scores = np.array([[-0.1, -2.0], [-3.0, -0.2]])
    assert llm.scores_to_labels(scores, ("negative", "positive")) == ["negative", "positive"]


def test_resolve_device_explicit_choice_is_returned_unchanged():
    assert llm.resolve_device("cpu") == "cpu"


def test_score_labels_with_a_tiny_torch_model():
    torch = pytest.importorskip("torch")

    class TinySeq2Seq(torch.nn.Module):
        class config:  # noqa: N801 - mimics the Hugging Face attribute
            decoder_start_token_id = 0

        def forward(self, input_ids, attention_mask, decoder_input_ids):
            logits = torch.zeros(input_ids.shape[0], 1, 200)
            # favour token 10 ("positive") when the prompt contains token id 999
            has_marker = (input_ids == 999).any(dim=1)
            logits[has_marker, 0, 10] = 5.0
            logits[~has_marker, 0, 11] = 5.0

            class Out:
                pass

            out = Out()
            out.logits = logits
            return out

    class BatchTokenizer(FakeTokenizer):
        pad_token_id = 0

        def __call__(self, texts, return_tensors, padding, truncation):
            rows = [self.encode(t) for t in texts]
            width = max(map(len, rows))
            ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])

            class Enc(dict):
                def to(self, device):
                    return self

            return Enc(input_ids=ids, attention_mask=mask)

    tok = BatchTokenizer()
    tok.vocab["great"] = 999
    tok.inverse[999] = "great"
    scores = llm.score_labels(
        TinySeq2Seq(), tok, ["Review: great", "Review: broke"], [11, 10], device="cpu", batch_size=1
    )
    assert scores.shape == (2, 2)
    assert llm.scores_to_labels(scores, ("negative", "positive")) == ["positive", "negative"]


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        ("positive", "positive"),
        ("neg", "negative"),
        ("This is great", "positive"),
        ("awful", "negative"),
        ("", "positive"),
        ("positive or negative", "positive"),
        ("negative, not positive, negative", "negative"),
    ],
)
def test_legacy_parser_reproduces_the_coursework_rules(raw, label):
    assert llm.legacy_parse(raw) == label
