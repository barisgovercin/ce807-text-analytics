"""Optional end-to-end check with a real model. Run with RUN_LLM_SMOKE=1 (downloads
google/flan-t5-small, about 300 MB, if it is not cached). Checks the code path only."""

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LLM_SMOKE") != "1", reason="set RUN_LLM_SMOKE=1")


@pytest.mark.parametrize("method", ["scoring", "generate"])
def test_flan_t5_small_end_to_end(method):
    from amazon_sentiment import llm

    device = llm.resolve_device(os.environ.get("LLM_DEVICE", "cpu"))
    tokenizer, model = llm.load_model("google/flan-t5-small", device)
    texts = ["Absolutely love it, works perfectly.", "Broke after two days. Waste of money.", "word " * 2000]
    run = llm.classify(model, tokenizer, texts, "Prompt_1", method, device, batch_size=2)
    assert len(run["predictions"]) == 3
    assert set(run["predictions"]) <= {"positive", "negative", llm.INVALID}
    assert run["n_truncated"] == 1
