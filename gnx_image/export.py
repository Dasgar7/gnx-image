"""Export the EMA weights of a GNX Image run to safetensors + a sidecar."""

import argparse
import json
import os

import torch
from safetensors.torch import save_file

from .config import ModelConfig
from .model import GNXImage
from .text import WordTokenizer


def export(run_dir: str, out_dir: str, step: int = None) -> dict:
    ckpts = sorted(n for n in os.listdir(run_dir) if n.startswith("ckpt_") and n.endswith(".pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {run_dir}")
    if step is None:
        ckpt = os.path.join(run_dir, ckpts[-1])
        step = int(ckpts[-1][len("ckpt_"): -3])
    else:
        ckpt = os.path.join(run_dir, f"ckpt_{step:07d}.pt")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(state["model_config"])
    model = GNXImage(mcfg)
    weights = {k: v.float() for k, v in state["ema"].items()}
    unexpected = model.load_state_dict(weights, strict=False).unexpected_keys
    if unexpected:
        raise RuntimeError(f"unexpected keys: {unexpected[:5]}")

    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "gnx-image-1.0.safetensors")
    meta = {
        "name": "GNX Image 1.0",
        "family": "Pal",
        "company": "Genex",
        "step": str(step),
        "resolution": str(mcfg.res),
        "trained_from_scratch": "true",
        "format": "gnx-image-1.0",
    }
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, st_path, metadata=meta)

    tok = WordTokenizer.from_dict(json.load(open(os.path.join(run_dir, "tokenizer.json"))))
    sidecar = {
        "model_config": mcfg.to_dict(),
        "tokenizer": tok.to_dict(),
        "step": step,
        "name": "GNX Image 1.0",
        "company": "Genex",
        "trained_from_scratch": True,
    }
    with open(os.path.join(out_dir, "gnx-image-1.0.json"), "w") as f:
        json.dump(sidecar, f, indent=2)
    size = os.path.getsize(st_path) / 1e6
    print(f"[gnx] exported {st_path} ({size:.1f} MB) step {step}")
    return {"safetensors": st_path, "config": os.path.join(out_dir, "gnx-image-1.0.json"), "step": step}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--step", type=int, default=None)
    a = ap.parse_args()
    export(a.run_dir, a.out_dir, a.step)
