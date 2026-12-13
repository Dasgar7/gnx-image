# Smoke run results

2 CPU cores, no GPU, torch 2.15.0+cpu. Preset `smoke`: 32x32, 0.9M U-Net + 0.2M
text tower, batch 16, fp32. This tests the pipeline, not picture quality.

## Run 1 - synthetic shapes, 400 steps, 693.7 s

50: 0.7180, 100: 0.5126, 150: 0.4557, 200: 0.2968, 250: 0.2628,
300: 0.2249, 350: 0.1881, 400: 0.2074

First quarter 0.6153 -> last quarter 0.1978, -67.9%.
Grid: `assets/smoke_synthetic_400_steps.png`. Soft colour blobs on noise, blue
mass in most tiles. Colour and rough layout only.

## Run 2 - real COCO, 300 steps, 750 pairs from 150 photos

25: 0.4776, 50: 0.5455, 75: 0.6808, 100: 0.5224, 125: 0.4392, 150: 0.4095,
175: 0.3932, 200: 0.3343, 225: 0.2445, 250: 0.3356, 275: 0.2780, 300: 0.2198

First quarter 0.5680 -> last quarter 0.2778, -51.1%.
Grid: `assets/smoke_coco_300_steps.png`. Coloured noise, no recognisable object.

## Export

`gnx-image-1.0.safetensors`, 4.41 MB, EMA weights, step 300, plus
`gnx-image-1.0.json` with config and vocab.

## Proved / not proved

Proved: data download, tokenizer, train loop, loss decrease, EMA, checkpoint,
sampler, PNG write, safetensors export, load path.
Not proved: picture quality, T4 speed, resume after a real crash.
Full model: 59M params, 64x64, about 90k T4 steps.
Proof images are 92x46 thumbnails (API file size limit).
