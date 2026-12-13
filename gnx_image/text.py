"""Our own text tower: a word tokenizer built from our captions plus a small
transformer encoder with learned embeddings. No pretrained CLIP, T5 or BERT.
"""

import re

import torch
import torch.nn as nn

PAD_ID = 0
NULL_ID = 1
UNK_ID = 2

_WORD = re.compile(r"[a-z]+|[0-9]+|[^\sa-z0-9]")


def clean_caption(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list:
    return _WORD.findall(clean_caption(text))


class WordTokenizer:
    """A plain word-level vocab. Built once from the training captions."""

    def __init__(self, itos: list, max_tokens: int = 48):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, captions, max_vocab: int = 8192, max_tokens: int = 48) -> "WordTokenizer":
        counts = {}
        for cap in captions:
            for w in tokenize(cap):
                counts[w] = counts.get(w, 0) + 1
        words = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        words = [w for w, c in words if c >= 2][: max(0, max_vocab - 3)]
        return cls(["<pad>", "<null>", "<unk>"] + words, max_tokens=max_tokens)

    def encode(self, text: str) -> list:
        ids = [self.stoi.get(w, UNK_ID) for w in tokenize(text)]
        ids = ids[: self.max_tokens]
        return ids + [PAD_ID] * (self.max_tokens - len(ids))

    def encode_batch(self, texts) -> torch.Tensor:
        return torch.tensor([self.encode(t) for t in texts], dtype=torch.long)

    def null_batch(self, n: int) -> torch.Tensor:
        """The unconditional caption used for classifier-free guidance."""
        ids = torch.full((n, self.max_tokens), PAD_ID, dtype=torch.long)
        ids[:, 0] = NULL_ID
        return ids

    def to_dict(self) -> dict:
        return {"itos": self.itos, "max_tokens": self.max_tokens}

    @staticmethod
    def from_dict(d: dict) -> "WordTokenizer":
        return WordTokenizer(d["itos"], max_tokens=d.get("max_tokens", 48))


class TextEncoder(nn.Module):
    """Learned token + position embeddings, then a few transformer layers."""

    def __init__(self, vocab_size: int, dim: int = 256, layers: int = 4, heads: int = 4,
                 max_tokens: int = 48, ff_mult: int = 4):
        super().__init__()
        self.dim = dim
        self.max_tokens = max_tokens
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.01)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * ff_mult,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) + self.pos[:, : ids.shape[1]]
        x = self.encoder(x)
        return self.norm(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
