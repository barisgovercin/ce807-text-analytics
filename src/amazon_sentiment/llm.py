"""Zero-/few-shot sentiment classification with Flan-T5.

Two ways to turn the model into a classifier:

* ``scoring`` (recommended): one forward pass per review; the label whose first
  decoder token has the higher log-probability wins. Every review gets a valid label,
  so no parser or fallback is involved.
* ``generate``: greedy decoding (``max_new_tokens=10``, as in the coursework) followed
  by a strict parser. Outputs that are not exactly one label are kept as ``"invalid"``,
  counted, and scored as errors. They are never mapped to a default class.

Reviews are truncated by tokens, not characters, and only the review is shortened:
the instruction and the closing cue (``Sentiment:``, ``Label:``) always fit within the
model's 512-token input limit. torch and transformers are imported lazily so that the
rest of the package works without them.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import LABELS, MAX_INPUT_TOKENS

INVALID = "invalid"

PROMPTS: dict[str, str] = {
    "Prompt_1": (
        "Classify the sentiment of this product review as 'positive' or 'negative'. "
        "Review: {text} Sentiment:"
    ),
    "Prompt_2": (
        "You are a sentiment analysis expert. Read the following product review and "
        "determine if the customer's overall experience was positive or negative. "
        "Review: {text} The sentiment is:"
    ),
    "Prompt_3": (
        "Examples:\n"
        "Review: This product works great and I love it! Sentiment: positive\n"
        "Review: Terrible quality, broke after one week. Sentiment: negative\n"
        "Review: Good value for the price, works as expected. Sentiment: positive\n\n"
        "Review: {text} Sentiment:"
    ),
    "Prompt_4": (
        "Analyze this product review step by step. Consider the key words, the overall "
        "tone, and whether the reviewer recommends the product. Then classify the "
        "sentiment as 'positive' or 'negative'. Review: {text} Classification:"
    ),
    "Prompt_5": (
        "Task: Sentiment Classification\n"
        "Labels: positive, negative\n"
        "Instructions: Read the product review and output only the sentiment label.\n"
        "Review: {text}\nLabel:"
    ),
}

PROMPT_NOTES: dict[str, str] = {
    "Prompt_1": "zero-shot, direct instruction",
    "Prompt_2": "zero-shot, expert role",
    "Prompt_3": "three-shot (two positive, one negative example)",
    "Prompt_4": (
        "zero-shot instruction that mentions step-by-step analysis; with a 10-token output "
        "limit (or label scoring) the model cannot write out reasoning, so this is not "
        "chain-of-thought prompting"
    ),
    "Prompt_5": "zero-shot, structured task description, label-only output",
}

_STRIP_CHARS = " \t\r\n'\"`.,;:!?()[]{}"


@dataclass(frozen=True)
class ParseResult:
    label: str
    status: str  # "valid" or "invalid"
    raw: str


@dataclass(frozen=True)
class BuiltPrompt:
    text: str
    n_review_tokens: int
    truncated: bool


def parse_label(raw: str, labels: Sequence[str] = LABELS) -> ParseResult:
    """Strict parser: after trimming whitespace, quotes and punctuation and lower-casing,
    the output must be exactly one label."""
    candidate = re.sub(r"\s+", " ", raw).strip(_STRIP_CHARS).lower()
    if candidate in labels:
        return ParseResult(candidate, "valid", raw)
    return ParseResult(INVALID, "invalid", raw)


def build_prompt(template: str, review: str, tokenizer: Any, max_input_tokens: int = MAX_INPUT_TOKENS) -> BuiltPrompt:
    """Insert ``review`` into ``template``, shortening only the review if needed."""
    review = str(review)
    review_ids = tokenizer.encode(review, add_special_tokens=False)
    full = template.format(text=review)
    if len(tokenizer.encode(full)) <= max_input_tokens:
        return BuiltPrompt(full, len(review_ids), False)

    budget = max_input_tokens - len(tokenizer.encode(template.format(text="")))
    if budget <= 0:
        raise ValueError(f"the prompt template alone needs more than {max_input_tokens} tokens")
    while budget > 0:
        cut = tokenizer.decode(review_ids[:budget], skip_special_tokens=True)
        full = template.format(text=cut)
        if len(tokenizer.encode(full)) <= max_input_tokens:
            return BuiltPrompt(full, budget, True)
        budget -= 8  # re-tokenisation at the cut can add a few tokens; back off and retry
    raise ValueError(f"could not fit the review into {max_input_tokens} tokens")  # pragma: no cover


def label_token_ids(tokenizer: Any, labels: Sequence[str] = LABELS) -> list[int]:
    """Token id of each label; scoring needs every label to be a single, distinct token."""
    ids = []
    for label in labels:
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"label {label!r} tokenises to {len(tokens)} tokens; scoring needs exactly 1")
        ids.append(tokens[0])
    if len(set(ids)) != len(ids):
        raise ValueError("labels map to the same token id")
    return ids


def scores_to_labels(scores: np.ndarray, labels: Sequence[str] = LABELS) -> list[str]:
    return [labels[i] for i in np.argmax(scores, axis=1)]


def resolve_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)


def release(model: Any, device: str) -> None:
    del model
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def load_model(model_name: str, device: str) -> tuple[Any, Any]:
    """Load tokenizer and model in float32 (T5 is numerically unstable in float16)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    model.eval()
    return tokenizer, model


def score_labels(
    model: Any, tokenizer: Any, prompts: Sequence[str], label_ids: Sequence[int], device: str, batch_size: int = 8
) -> np.ndarray:
    """Log-probability of each label's token at the first decoder step, shape (n, k)."""
    import torch

    start = model.config.decoder_start_token_id
    rows = []
    for i in range(0, len(prompts), batch_size):
        batch = list(prompts[i : i + batch_size])
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=False).to(device)
        decoder_input_ids = torch.full((len(batch), 1), start, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                decoder_input_ids=decoder_input_ids,
            ).logits[:, 0, :]
        log_probs = torch.log_softmax(logits.float(), dim=-1)[:, list(label_ids)]
        rows.append(log_probs.cpu().numpy())
    return np.concatenate(rows, axis=0)


def generate_outputs(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str,
    batch_size: int = 8,
    max_new_tokens: int = 10,
    truncate_to: int | None = None,
) -> list[str]:
    """Greedy decoding, as in the coursework. ``truncate_to`` reproduces the coursework's
    tokenizer-level truncation; the revised pipeline truncates the review beforehand."""
    import torch

    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = list(prompts[i : i + batch_size])
        if truncate_to is None:
            encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=False).to(device)
        else:
            encoded = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=truncate_to
            ).to(device)
        with torch.no_grad():
            generated = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def classify(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    prompt_name: str,
    method: str,
    device: str,
    batch_size: int = 8,
    max_input_tokens: int = MAX_INPUT_TOKENS,
    max_new_tokens: int = 10,
) -> dict[str, Any]:
    """Classify ``texts`` with one prompt; returns predictions plus diagnostics."""
    if method not in ("scoring", "generate"):
        raise ValueError("method must be 'scoring' or 'generate'")
    template = PROMPTS[prompt_name]
    built = [build_prompt(template, t, tokenizer, max_input_tokens) for t in texts]
    prompts = [b.text for b in built]
    started = time.perf_counter()
    result: dict[str, Any] = {
        "prompt": prompt_name,
        "method": method,
        "n": len(texts),
        "n_truncated": sum(b.truncated for b in built),
        "max_input_tokens": max_input_tokens,
    }
    if method == "scoring":
        scores = score_labels(model, tokenizer, prompts, label_token_ids(tokenizer), device, batch_size)
        result["predictions"] = scores_to_labels(scores)
        result["label_log_probs"] = scores.round(6).tolist()
        result["n_invalid"] = 0
    else:
        raw = generate_outputs(model, tokenizer, prompts, device, batch_size, max_new_tokens)
        parsed = [parse_label(r) for r in raw]
        result["predictions"] = [p.label for p in parsed]
        result["raw_outputs"] = raw
        result["n_invalid"] = sum(p.status == "invalid" for p in parsed)
        result["max_new_tokens"] = max_new_tokens
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


# --------------------------------------------------------------------------- coursework reproduction

LEGACY_CHAR_LIMIT = 400
_LEGACY_POSITIVE_WORDS = {"good", "great", "love", "excellent", "best", "amazing", "wonderful"}
_LEGACY_NEGATIVE_WORDS = {"bad", "terrible", "hate", "worst", "awful", "horrible", "poor"}


def legacy_parse(pred_text: str) -> str:
    """The coursework's post-processing, unchanged: lenient keyword matching that falls
    back to ``positive``. Used only to reproduce the coursework numbers."""
    pred_text = pred_text.strip().lower()
    pos_score = pred_text.count("positive")
    neg_score = pred_text.count("negative")
    if pos_score > neg_score:
        return "positive"
    if neg_score > pos_score:
        return "negative"
    if pred_text == "pos":
        return "positive"
    if pred_text == "neg":
        return "negative"
    words = set(pred_text.split())
    if words & _LEGACY_POSITIVE_WORDS:
        return "positive"
    if words & _LEGACY_NEGATIVE_WORDS:
        return "negative"
    return "positive"


def legacy_classify(
    model: Any, tokenizer: Any, texts: Sequence[object], prompt_name: str, device: str, batch_size: int = 8
) -> dict[str, Any]:
    """Coursework inference: first 400 characters, tokenizer truncation at 512 tokens,
    10 generated tokens, lenient parser."""
    prompts = [PROMPTS[prompt_name].format(text=str(t)[:LEGACY_CHAR_LIMIT]) for t in texts]
    started = time.perf_counter()
    raw = generate_outputs(model, tokenizer, prompts, device, batch_size, max_new_tokens=10, truncate_to=512)
    return {
        "prompt": prompt_name,
        "method": "coursework_generate",
        "n": len(prompts),
        "predictions": [legacy_parse(r) for r in raw],
        "raw_outputs": raw,
        "n_strict_invalid": sum(parse_label(r).status == "invalid" for r in raw),
        "n_char_truncated": sum(len(str(t)) > LEGACY_CHAR_LIMIT for t in texts),
        "seconds": round(time.perf_counter() - started, 2),
    }
