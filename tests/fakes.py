"""Test doubles shared by the LLM and CLI tests."""


class FakeTokenizer:
    """Whitespace tokenizer with the subset of the Hugging Face API used by llm.py."""

    eos_token_id = 1

    def __init__(self):
        self.vocab = {"positive": 10, "negative": 11, "pos itive": 99}
        self.inverse = {v: k for k, v in self.vocab.items()}

    def _id(self, word):
        if word not in self.vocab:
            self.vocab[word] = len(self.vocab) + 100
            self.inverse[self.vocab[word]] = word
        return self.vocab[word]

    def encode(self, text, add_special_tokens=True):
        if text == "two tokens":
            ids = [5, 6]
        else:
            ids = [self._id(w) for w in text.split()]
        return ids + ([self.eos_token_id] if add_special_tokens else [])

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.inverse[i] for i in ids if i != self.eos_token_id)
