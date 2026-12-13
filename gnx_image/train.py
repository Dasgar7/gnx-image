"""Training loop for GNX Image 1.0.

Features: mixed precision, EMA weights, cosine LR with warmup, gradient
clipping, batch size that auto-fits T4 memory, checkpoint + resume to Drive,
sample grids during training, and a CSV loss log.
"""

import argparse
import csv
import json
import math
import os
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .data import CaptionDataset, build_cache
from .diffusion import diffusion_loss
from .model import GNXImage
from .sampler import sample_images, to_uint8
from .text import WordTokenizer

SAMPLE_PROMPTS = [
    "a dog running on grass",
    "a red bus on a city street",
    "a plate of food on a table",
    "two people on a beach",
    "a cat sitting on a bed",
    "a train on a bridge",
    "a bowl of fruit",
    "a bird in a tree",
]


def log(msg: str) -> None:
    print(f"[gnx] {msg}", flush=True)


def cosine_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    p = min(max(p, 0.0), 1.0)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def copy_to(self, model: torch.nn.Module) -> None:
        target = model.state_dict()
        model.load_state_dict({k: v.to(target[k].dtype) for k, v in self.shadow.items()}, strict=True)


def save_checkpoint(path: str, step: int, model, ema: EMA, opt, scaler, mcfg: ModelConfig,
                    tcfg: TrainConfig, losses: list) -> None:
    tmp = path + ".tmp"
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "ema": ema.shadow,
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "model_config": mcfg.to_dict(),
            "train_config": tcfg.to_dict(),
            "losses": losses[-200:],
        },
        tmp,
    )
    os.replace(tmp, path)
    log(f"saved {path} at step {step}")


def find_latest_ckpt(out_dir: str):
    if not os.path.isdir(out_dir):
        return None
    best = None
    for name in os.listdir(out_dir):
        if name.startswith("ckpt_") and name.endswith(".pt"):
            try:
                step = int(name[len("ckpt_"): -3])
            except ValueError:
                continue
            if best is None or step > best[0]:
                best = (step, os.path.join(out_dir, name))
    return best[1] if best else None


def save_grid(images: torch.Tensor, prompts, path: str, cols: int = 4) -> None:
    imgs = to_uint8(images).numpy()
    n, h, w, _ = imgs.shape
    rows = (n + cols - 1) // cols
    pad = 2
    canvas = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), (24, 24, 28))
    for i in range(n):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(imgs[i]), (pad + c * (w + pad), pad + r * (h + pad)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train GNX Image 1.0 from scratch")
    ap.add_argument("--out-dir", default="runs/gnx64")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dataset", default="coco", choices=["coco", "pokemon", "synthetic"])
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--dataset-cache", default=None, help="use an existing npz cache")
    ap.add_argument("--preset", default="gnx64", choices=["gnx64", "gnx128", "smoke"])
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--steps", type=int, default=90000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt-every", type=int, default=300)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    args = ap.parse_args(argv)

    tcfg = TrainConfig(
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        ckpt_every=args.ckpt_every,
        sample_every=args.sample_every,
        log_every=args.log_every,
        amp=not args.no_amp,
    )
    if args.preset == "gnx128":
        mcfg = ModelConfig.gnx128()
    elif args.preset == "smoke":
        mcfg = ModelConfig.smoke()
    else:
        mcfg = ModelConfig.gnx64()
    if args.res:
        mcfg.res = args.res

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} preset={args.preset} res={mcfg.res} steps={tcfg.steps}")

    os.makedirs(tcfg.out_dir, exist_ok=True)
    cache = args.dataset_cache or build_cache(
        args.data_dir, args.dataset, args.limit, mcfg.res, log=log
    )
    ds = CaptionDataset(cache)
    log(f"dataset size {len(ds)}")

    tok_path = os.path.join(tcfg.out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = WordTokenizer.from_dict(json.load(open(tok_path)))
    else:
        tok = WordTokenizer.build(ds.captions, max_vocab=mcfg.vocab_size, max_tokens=mcfg.max_tokens)
        with open(os.path.join(tcfg.out_dir, "tokenizer.json"), "w") as f:
            json.dump(tok.to_dict(), f)
        log(f"built tokenizer vocab={len(tok)}")
    mcfg.vocab_size = max(mcfg.vocab_size, len(tok))

    model = GNXImage(mcfg).to(device)
    p = model.count_params()
    log(f"params unet={p['unet']/1e6:.1f}M text={p['text']/1e6:.1f}M total={p['total']/1e6:.1f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg.amp and device == "cuda")
    ema = EMA(model, tcfg.ema_decay)

    start_step = 0
    losses = []
    ckpt = None if args.fresh else find_latest_ckpt(tcfg.out_dir)
    if ckpt:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        ema.shadow = {k: v.to(device) for k, v in state["ema"].items()}
        start_step = state["step"]
        losses = state.get("losses", [])
        log(f"resumed from {ckpt} at step {start_step}")

    batch = tcfg.batch_size
    loader = None
    while True:
        try:
            loader = DataLoader(
                ds, batch_size=batch, shuffle=True, drop_last=True,
                num_workers=2 if device == "cuda" else 0, pin_memory=device == "cuda",
                persistent_workers=False,
            )
            if device == "cuda":
                probe = next(iter(loader))
                del probe
            break
        except torch.cuda.OutOfMemoryError:
            batch = max(1, batch // 2)
            log(f"CUDA OOM, batch size -> {batch}")
            torch.cuda.empty_cache()
    tcfg.batch_size = batch
    log(f"batch size {batch}")

    log_path = os.path.join(tcfg.out_dir, "loss.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "lr", "seconds"])
    csv_f = open(log_path, "a", newline="")

    def infinite():
        while True:
            for item in loader:
                yield item

    it = infinite()
    t0 = time.time()
    run_loss = None
    step = start_step
    model.train()
    while step < tcfg.steps:
        x0, caps = next(it)
        x0 = x0.to(device, non_blocking=True)
        ids = tok.encode_batch(list(caps)).to(device)
        null_ids = tok.null_batch(x0.shape[0]).to(device)

        lr = cosine_lr(step, tcfg)
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            text = model.text(ids)
            null = model.text(null_ids)
            loss = diffusion_loss(model.unet, x0, text, null, tcfg.cfg_dropout)

        opt.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
        ema.update(model)

        lv = loss.item()
        run_loss = lv if run_loss is None else 0.98 * run_loss + 0.02 * lv
        wins = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        step += 1
        losses.append(lv)

        if step % tcfg.log_every == 0:
            dt = time.time() - t0
            log(f"step {step}/{tcfg.steps} loss {lv:.4f} avg {run_loss:.4f} lr {lr:.2e} "
                f"{dt/tcfg.log_every:.2f}s/step gpu {wins:.1f}GB")
            csv_f.write(f"{step},{lv:.6f},{lr:.8f},{dt:.2f}\n")
            csv_f.flush()
            t0 = time.time()

        if step % tcfg.sample_every == 0 or step == tcfg.steps:
            model.eval()
            with torch.no_grad():
                cond = model.encode_text(tok, SAMPLE_PROMPTS).to(device)
                null = model.encode_null(tok, len(SAMPLE_PROMPTS)).to(device)
                imgs = sample_images(model.unet, cond, null, steps=30, guidance=3.0,
                                     shape=(3, mcfg.res, mcfg.res), seed=1234,
                                     sampler="ddim", device=device)
            save_grid(imgs, SAMPLE_PROMPTS, os.path.join(tcfg.out_dir, "samples", f"step_{step:07d}.png"))
            log(f"sample grid at step {step}")
            model.train()

        if step % tcfg.ckpt_every == 0 or step == tcfg.steps:
            save_checkpoint(os.path.join(tcfg.out_dir, f"ckpt_{step:07d}.pt"), step, model, ema,
                            opt, scaler, mcfg, tcfg, losses)
            olds = sorted(n for n in os.listdir(tcfg.out_dir) if n.startswith("ckpt_"))
            for name in olds[: -tcfg.keep_ckpts]:
                try:
                    os.remove(os.path.join(tcfg.out_dir, name))
                except OSError:
                    pass

    csv_f.close()
    log("training finished")


if __name__ == "__main__":
    main()
