"""FastAPI server for GNX Image 1.0.

POST /v1/images  {"prompt": "...", "steps": 25, "guidance": 3.0, "seed": 0}
  -> {"image": "<base64 PNG>", "prompt": ..., "seed": ..., "steps": ..., "guidance": ...}

GET /v1/health -> status, resolution, step count.
GET /v1/image.png?prompt=... -> a raw PNG (for clients that want a file).
"""

import base64
import os

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .inference import GNXImagePipeline

WEIGHTS_DIR = os.environ.get("GNX_WEIGHTS", "weights")
_pipe = None

app = FastAPI(title="GNX Image 1.0", version="1.0")


def pipe() -> GNXImagePipeline:
    global _pipe
    if _pipe is None:
        _pipe = GNXImagePipeline(WEIGHTS_DIR, device=os.environ.get("GNX_DEVICE", "cpu"))
    return _pipe


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=400)
    steps: int = Field(25, ge=1, le=100)
    guidance: float = Field(3.0, ge=0.0, le=15.0)
    seed: int = Field(0, ge=0, le=2**31 - 1)


@app.get("/v1/health")
def health():
    p = pipe()
    return {"status": "ok", "model": "gnx-image-1.0", "resolution": p.cfg.res,
            "step": p.step, "device": p.device}


@app.post("/v1/images")
def images(req: ImageRequest):
    png = pipe().png_bytes(req.prompt, req.steps, req.guidance, req.seed)
    return {
        "image": base64.b64encode(png).decode("ascii"),
        "mime": "image/png",
        "prompt": req.prompt,
        "steps": req.steps,
        "guidance": req.guidance,
        "seed": req.seed,
        "model": "gnx-image-1.0",
    }


@app.get("/v1/image.png")
def image_png(prompt: str, steps: int = 25, guidance: float = 3.0, seed: int = 0):
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")
    return Response(content=pipe().png_bytes(prompt, steps, guidance, seed), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
