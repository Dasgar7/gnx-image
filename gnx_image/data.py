"""Data for GNX Image 1.0.

Default dataset: COCO 2014 captions (CC BY annotations, images from Flickr).
We take 5k images with 5 captions each, resize once to the training resolution
and cache the result as a single .npz so later sessions start in seconds.

`--dataset pokemon` is a debug path (833 Pokemon images, cc-by-nc-sa).
`--dataset synthetic` needs no download and is only for pipeline tests.
"""

import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CAPTION_KEYS = ("caption", "captions", "text", "sentences", "sentence", "alt_text")


def _pick_caption(row: dict) -> str:
    for k in CAPTION_KEYS:
        if k in row and row[k]:
            v = row[k]
            if isinstance(v, str):
                return v
            if isinstance(v, (list, tuple)) and v:
                first = v[0]
                if isinstance(first, str):
                    return first
                if isinstance(first, dict):
                    for kk in ("raw", "caption", "text"):
                        if kk in first:
                            return first[kk]
    return ""


def _pick_image(row: dict):
    for k in ("image", "img", "jpg", "png"):
        if k in row and row[k] is not None:
            v = row[k]
            if isinstance(v, Image.Image):
                return v
            if isinstance(v, dict) and "bytes" in v:
                from io import BytesIO

                return Image.open(BytesIO(v["bytes"]))
    return None


def _centre_crop_square(img: Image.Image, res: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((res, res), Image.BICUBIC)


COCO_REPO = "nlphuji/mscoco_2014_5k_test_image_text_retrieval"
COCO_ZIP = "images_mscoco_2014_5k_test.zip"
COCO_CSV = "test_5k_mscoco_2014.csv"


def _read_coco_captions(csv_path: str) -> dict:
    """filename -> list of 5 captions. Handles the CSV layouts we have seen."""
    import csv as csvmod

    out = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csvmod.DictReader(f)
        fields = reader.fieldnames or []
        cap_col = next((c for c in ("raw", "captions", "caption", "sentences") if c in fields), None)
        name_col = next((c for c in ("filename", "file_name", "image", "img") if c in fields), None)
        if cap_col is None or name_col is None:
            raise RuntimeError(f"cannot read COCO captions csv, fields={fields}")
        for row in reader:
            raw = row[cap_col]
            try:
                caps = json.loads(raw) if raw.strip().startswith("[") else [raw]
            except json.JSONDecodeError:
                caps = [raw]
            caps = [c if isinstance(c, str) else c.get("raw", "") for c in caps]
            caps = [c for c in caps if c.strip()]
            if caps:
                out[os.path.basename(row[name_col])] = caps
    return out


def _stream_coco(limit: int, res: int, log=print):
    """COCO 2014 captions from the Hub, with no dataset scripts.

    We download the 5k COCO image zip and its caption CSV once, then build
    (image, caption) pairs: 5 captions per image.
    """
    import zipfile

    from huggingface_hub import hf_hub_download

    log(f"[data] downloading {COCO_REPO}")
    csv_path = hf_hub_download(COCO_REPO, COCO_CSV, repo_type="dataset")
    zip_path = hf_hub_download(COCO_REPO, COCO_ZIP, repo_type="dataset")
    caps = _read_coco_captions(csv_path)
    log(f"[data] captions for {len(caps)} images")

    pairs = []
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        for name in names:
            images_caps = caps.get(os.path.basename(name))
            if not images_caps:
                continue
            with zf.open(name) as fh:
                img = Image.open(fh)
                img.load()
            img = _centre_crop_square(img, res)
            for cap in images_caps:
                pairs.append((img, cap))
                if len(pairs) >= limit:
                    break
            if len(pairs) >= limit:
                break
    if not pairs:
        raise RuntimeError("COCO download gave no pairs")
    log(f"[data] got {len(pairs)} COCO pairs from {len(names)} images")
    return pairs


def _load_pokemon(limit: int, res: int, log=print):
    from datasets import load_dataset

    ds = load_dataset("lambdalabs/pokemon-blip-captions", split="train")
    pairs = []
    for row in ds:
        pairs.append((_centre_crop_square(row["image"], res), row["text"]))
        if len(pairs) >= limit:
            break
    log(f"[data] got {len(pairs)} Pokemon pairs")
    return pairs


SYNTH_COLORS = {
    "red": (200, 40, 40),
    "green": (40, 160, 60),
    "blue": (50, 70, 190),
    "yellow": (220, 200, 50),
    "purple": (130, 60, 170),
}
SYNTH_SHAPES = ("circle", "square", "triangle")


def _synthetic(limit: int, res: int, log=print):
    """Procedural shapes with exact captions. Pipeline test only."""
    pairs = []
    rng = random.Random(0)
    for _ in range(limit):
        bg = rng.choice(list(SYNTH_COLORS))
        fg = rng.choice([c for c in SYNTH_COLORS if c != bg])
        shape = rng.choice(SYNTH_SHAPES)
        img = Image.new("RGB", (res, res), SYNTH_COLORS[bg])
        px = np.array(img)
        yy, xx = np.mgrid[0:res, 0:res]
        cy, cx = rng.uniform(0.35, 0.65) * res, rng.uniform(0.35, 0.65) * res
        r = rng.uniform(0.15, 0.3) * res
        if shape == "circle":
            m = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        elif shape == "square":
            m = (abs(xx - cx) < r) & (abs(yy - cy) < r)
        else:
            m = (yy > cy - r) & (yy < cy + r) & (abs(xx - cx) < (yy - (cy - r)) * 0.9)
        px[m] = SYNTH_COLORS[fg]
        pairs.append((Image.fromarray(px), f"a {fg} {shape} on a {bg} background"))
    log(f"[data] built {len(pairs)} synthetic pairs")
    return pairs


def build_cache(out_dir: str, dataset: str = "coco", limit: int = 25000, res: int = 64,
                log=print) -> str:
    """Resize the dataset once and write images.npz + captions.json."""
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, f"{dataset}_{limit}_{res}.npz")
    cap_path = os.path.join(out_dir, f"{dataset}_{limit}_{res}.captions.json")
    if os.path.exists(img_path) and os.path.exists(cap_path):
        log(f"[data] cache hit {img_path}")
        return img_path

    if dataset == "coco":
        pairs = _stream_coco(limit, res, log)
    elif dataset == "pokemon":
        pairs = _load_pokemon(limit, res, log)
    elif dataset == "synthetic":
        pairs = _synthetic(limit, res, log)
    else:
        raise ValueError(f"unknown dataset {dataset}")

    arr = np.stack([np.array(img, dtype=np.uint8) for img, _ in pairs])
    np.savez_compressed(img_path, images=arr)
    with open(cap_path, "w") as f:
        json.dump([cap for _, cap in pairs], f)
    log(f"[data] wrote {img_path} shape={arr.shape}")
    return img_path


class CaptionDataset(Dataset):
    def __init__(self, npz_path: str):
        self.images = np.load(npz_path)["images"]
        with open(npz_path.replace(".npz", ".captions.json")) as f:
            self.captions = json.load(f)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 127.5 - 1.0
        return x, self.captions[i]
