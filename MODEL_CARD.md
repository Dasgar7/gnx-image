# GNX Image 1.0 - Model Card

**Name:** GNX Image 1.0. **Family:** Pal. **Maker:** Genex.
**Type:** text-to-image diffusion, trained from scratch.
**Weights:** `gnx-image-1.0.safetensors` (EMA) + `gnx-image-1.0.json`.
**Licence:** Apache-2.0.

## What it is

A small pixel-space diffusion model. A prompt goes into our word tokenizer and
text transformer; the embedding conditions a 54.0M parameter U-Net that predicts
the v-target of a noisy 64x64 image. Sampling uses our DDIM or second-order
Heun solver with classifier-free guidance.

Nothing comes from another model. No Stable Diffusion, SDXL, CLIP, T5 or
pretrained VAE. Torch and standard ops only.

## Model details

* Modality: text -> 64x64 RGB
* U-Net: 54.0M params, channels 128/256/256/512, attention at 16
* Text tower: 4 layers, width 256, word vocab from our captions, 5.3M params
* Total: 59.2M params
* v-prediction, cosine schedule (offset 0.008, zero signal at t=1)
* Classifier-free guidance, 10% caption dropout, learned `<null>` token
* fp16 autocast with GradScaler on T4, fp32 on CPU

## Training

* Dataset: COCO 2014 captions, 5k images x 5 captions, CC BY annotations
* Batch 32 (auto-halved on out of memory)
* AdamW, lr 3e-4 cosine with 500 step warmup, weight decay 0.01
* EMA 0.9999, gradient clip 1.0
* One free Colab Tesla T4, checkpoints to Drive every 300 steps
* Step count: see `RESULTS.md` and the export metadata

## Intended use

Internal Genex demos: small, stylised 64x64 images from short English prompts.
A pipeline step for the Pal family, not a product image engine.

## Limits

* 64x64 only. Faces, text and fine detail do not survive at this size.
* Coarse prompt following: scene type, colours, big shapes.
* Trained on COCO photos, so it leans to natural scenes and common objects.
* English prompts only, vocab built from COCO captions.

## Data and attribution

MS COCO 2014 via `nlphuji/mscoco_2014_5k_test_image_text_retrieval`. Caption
annotations are CC BY 4.0; the photos come from Flickr and keep their own
licences. COCO paper: Lin et al. 2014, Microsoft COCO: Common Objects in Context.

The weights are a statistical fit of that data. Do not use them to reproduce a
specific photo.

## Run it

```python
from gnx_image.inference import GNXImagePipeline
pipe = GNXImagePipeline("weights", device="cpu")
pipe.generate("a dog running on grass", steps=40, guidance=4.0, seed=1).save("out.png")
```

Built from scratch by Genex.
