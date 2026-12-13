"""The GNX Image model bundle: our U-Net plus our text tower."""

import torch
import torch.nn as nn

from .config import ModelConfig
from .text import TextEncoder, WordTokenizer
from .unet import UNet


class GNXImage(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.unet = UNet(
            res=cfg.res,
            base=cfg.base,
            mults=cfg.mults,
            attn_res=cfg.attn_res,
            text_dim=cfg.text_dim,
            in_ch=cfg.channels,
            out_ch=cfg.channels,
        )
        self.text = TextEncoder(
            vocab_size=cfg.vocab_size,
            dim=cfg.text_dim,
            layers=cfg.text_layers,
            heads=cfg.text_heads,
            max_tokens=cfg.max_tokens,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.unet(x, t, self.text(ids))

    def encode_text(self, tokenizer: WordTokenizer, texts) -> torch.Tensor:
        return self.text(tokenizer.encode_batch(texts))

    def encode_null(self, tokenizer: WordTokenizer, n: int) -> torch.Tensor:
        return self.text(tokenizer.null_batch(n))

    def count_params(self) -> dict:
        return {
            "unet": self.unet.count_params(),
            "text": self.text.count_params(),
            "total": sum(p.numel() for p in self.parameters()),
        }
