# GNX Image 1.0

A small **text-to-image diffusion model trained fully from scratch** by Genex.
Part of the **Pal** family.

No pretrained weights. No borrowed U-Net. No CLIP, T5, VAE or image API.
The denoiser, the text tower, the noise schedule, the guidance and the samplers
here are ours, and the weights come from our own training run.

* 64x64 RGB, pixel-space diffusion
* 54.0M parameter U-Net + 5.3M parameter text tower (59.2M total)
* Trains on a free Colab Tesla T4, checkpoints to Drive, resumes after a crash
* One exported `.safetensors` file, a model card, and a small FastAPI server

## What is in the box

| Path | What it is |
| --- | --- |
| `gnx_image/unet.py` | Our U-Net: ResBlocks, self-attention, text cross-attention |
| `gnx_image/text.py` | Our word tokenizer + transformer text tower |
| `gnx_image/diffusion.py` | Our cosine schedule, v-prediction, training loss |
| `gnx_image/sampler.py` | Our DDIM and second-order Heun samplers, with guidance |
| `gnx_image/data.py` | Dataset download, centre crop, resize, cache |
| `gnx_image/train.py` | AMP, EMA, cosine LR, grad clip, auto batch fit, resume, sample grids |
| `gnx_image/export.py` | EMA weights -> `gnx-image-1.0.safetensors` |
| `gnx_image/inference.py` | Load weights, make a PNG |
| `gnx_image/server.py` | FastAPI `POST /v1/images` -> base64 PNG |
| `notebooks/gnx_image_colab.ipynb` | Colab notebook: install, Drive, data, train, sample, export |
| `scripts/smoke_test.py` | Short run that proves the pipeline works |
| `RESULTS.md` | Numbers and samples from our own short run |

## Dataset

**COCO 2014 captions** from `nlphuji/mscoco_2014_5k_test_image_text_retrieval`
on the Hugging Face Hub: 5k photos, 5 captions each, about 25k pairs, 823 MB,
downloaded inside the notebook.

Why this one:

* Captions are **CC BY 4.0**, so it is safe for a company. Flickr30k is
  non-commercial research only and the Pokemon captions are cc-by-nc-sa.
* It needs **no dataset script**, so it works with current `datasets`.
* Real photos with 80 object classes give a useful spread of prompts.

`--dataset pokemon` (833 images, non-commercial) is only a debug path.
`--dataset synthetic` (coloured shapes) needs no download and is used for tests.

## Quick start

```bash
git clone https://github.com/Dasgar7/gnx-image
cd gnx-image
pip install -e .

# short CPU check: ~1M params, writes samples and an export
python -m scripts.smoke_test --dataset synthetic --steps 400

# real training (GPU)
python -m gnx_image.train --dataset coco --limit 25000 --steps 90000 \
       --out-dir runs/gnx64 --batch-size 32
```

## Colab

Open [`notebooks/gnx_image_colab.ipynb`](notebooks/gnx_image_colab.ipynb) in
Colab, set **Runtime -> T4 GPU**, run top to bottom.

* Step 2 mounts Drive. Everything that must survive a crash goes there.
* Step 4 trains and writes `ckpt_XXXXXXX.pt` to Drive every 300 steps, plus a
  sample grid every 500 steps. **If the tab dies, run the same cell again.**
  It finds the newest checkpoint and continues from that step.
* Step 6 exports the EMA weights.

Checkpoint contents: model, EMA, optimizer, AMP scaler, step, both configs,
recent losses. A dead session costs at most 300 steps.

One T4 trains this version. Two T4s are not used yet (no DDP in v1.0).

## API

```bash
pip install fastapi uvicorn
GNX_WEIGHTS=weights uvicorn gnx_image.server:app --host 0.0.0.0 --port 8000
```

```bash
curl -s localhost:8000/v1/images -H 'content-type: application/json' \
  -d '{"prompt":"a red bus on a city street","steps":25,"guidance":3.0,"seed":7}'
```

```json
{"image": "<base64 png>", "mime": "image/png", "prompt": "...", "steps": 25,
 "guidance": 3.0, "seed": 7, "model": "gnx-image-1.0"}
```

`GET /v1/image.png?prompt=...` returns a raw PNG. CPU inference at 64x64 takes a
few seconds per image at 25 steps.

## Quality, honestly

`RESULTS.md` has the numbers. Short version: the pipeline trains, the loss
falls and the sampler writes real PNGs, but 300-400 steps on a 1M model gives
coloured blobs, not pictures. A full 12 hour T4 run (~90k steps at 64x64) gives
coarse, prompt-following pictures: right layout and colours, wrong detail.
Good 128x128 output needs a few hundred thousand steps and tens of GPU hours.

## Licence

Code and weights: Apache-2.0. Dataset: see above.

Built by Genex. Not a wrapper around any other model or image service.
