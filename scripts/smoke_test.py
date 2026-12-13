"""Short smoke run: prove the pipeline trains, samples and exports.

Usage:
  python -m scripts.smoke_test --dataset synthetic --steps 400
  python -m scripts.smoke_test --dataset coco --limit 750 --steps 300

It writes loss numbers, a sample grid and an exported safetensors file under
`smoke_out/`, and prints a short summary.
"""

import argparse
import glob
import json
import os
import time

from gnx_image.export import export
from gnx_image.train import main as train_main


def read_losses(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        next(f, None)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                try:
                    rows.append((int(float(parts[0])), float(parts[1])))
                except ValueError:
                    pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic", choices=["coco", "pokemon", "synthetic"])
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--sample-every", type=int, default=200)
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--out", default="smoke_out")
    a = ap.parse_args()

    run_dir = os.path.join(a.out, f"run_{a.dataset}")
    t0 = time.time()
    train_main([
        "--out-dir", run_dir,
        "--data-dir", os.path.join(a.out, "data"),
        "--dataset", a.dataset,
        "--limit", str(a.limit),
        "--preset", "smoke",
        "--res", str(a.res),
        "--steps", str(a.steps),
        "--batch-size", str(a.batch_size),
        "--lr", "6e-4",
        "--ckpt-every", str(max(100, a.steps // 2)),
        "--sample-every", str(a.sample_every),
        "--log-every", str(a.log_every),
        "--no-amp",
        "--fresh",
    ])
    losses = read_losses(os.path.join(run_dir, "loss.csv"))
    if len(losses) >= 4:
        q = max(1, len(losses) // 4)
        head = sum(l for _, l in losses[:q]) / q
        tail = sum(l for _, l in losses[-q:]) / q
        print(f"[smoke] loss first quarter {head:.4f} -> last quarter {tail:.4f} "
              f"({100 * (tail - head) / head:+.1f}%)")
    exported = export(run_dir, os.path.join(a.out, "weights"))
    grids = sorted(glob.glob(os.path.join(run_dir, "samples", "*.png")))
    print(json.dumps({
        "dataset": a.dataset,
        "steps": a.steps,
        "seconds": round(time.time() - t0, 1),
        "loss_points": len(losses),
        "first_loss": losses[0][1] if losses else None,
        "last_loss": losses[-1][1] if losses else None,
        "grids": grids,
        "weights": exported["safetensors"],
        "weights_mb": round(os.path.getsize(exported["safetensors"]) / 1e6, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
