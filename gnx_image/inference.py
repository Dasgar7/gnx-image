"""Load exported GNX Image weights and make PNGs. Torch only, CPU friendly."""

import io
import json
import os

import torch
from PIL import Image
from safetensors.torch import load_file

from .config import ModelConfig
from .model import GNXImage
from .sampler import sample_images, to_uint8
from .text import WordTokenizer


class GNXImagePipeline:
    def __init__(self, weights_dir: str = "weights", device: str = "cpu"):
        self.device = device
        st = os.path.join(weights_dir, "gnx-image-1.0.safetensors")
        meta = os.path.join(weights_dir, "gnx-image-1.0.json")
        if not os.path.exists(st):
            raise FileNotFoundError(f"missing {st}")
        sidecar = json.load(open(meta))
        self.cfg = ModelConfig.from_dict(sidecar["model_config"])
        self.tokenizer = WordTokenizer.from_dict(sidecar["tokenizer"])
        self.model = GNXImage(self.cfg)
        self.model.load_state_dict(load_file(st), strict=False)
        self.model.to(device).eval()
        self.step = sidecar.get("step", 0)

    @torch.no_grad()
    def generate(self, prompt: str, steps: int = 30, guidance: float = 3.0, seed: int = 0,
                 sampler: str = "ddim") -> Image.Image:
        cond = self.model.encode_text(self.tokenizer, [prompt]).to(self.device)
        null = self.model.encode_null(self.tokenizer, 1).to(self.device)
        imgs = sample_images(
            self.model.unet, cond, null, steps=steps, guidance=guidance,
            shape=(3, self.cfg.res, self.cfg.res), seed=seed, sampler=sampler, device=self.device,
        )
        arr = to_uint8(imgs)[0].cpu().numpy()
        return Image.fromarray(arr)

    def png_bytes(self, prompt: str, steps: int = 30, guidance: float = 3.0, seed: int = 0,
                  sampler: str = "ddim") -> bytes:
        buf = io.BytesIO()
        self.generate(prompt, steps, guidance, seed, sampler).save(buf, format="PNG")
        return buf.getvalue()
