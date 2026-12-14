# GNX Image 1.0 server for a free Render web service (512 MB RAM, 0.1 CPU).
# Code and weights both live on Hugging Face, so this file alone can build.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    GNX_WEIGHTS=/app/weights \
    HF_WEIGHTS_REPO=genex-zen/gnx-image-1.0 \
    PORT=7860

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

# CPU wheels only: no CUDA, image stays small.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi "uvicorn[standard]" pillow safetensors huggingface_hub numpy

# Code: our own package, public on Hugging Face.
RUN curl -fsSL "https://huggingface.co/${HF_WEIGHTS_REPO}/resolve/main/code/gnx-src.tar.gz" -o /tmp/src.tgz \
 && tar xzf /tmp/src.tgz -C /app --no-same-owner \
 && rm /tmp/src.tgz \
 && ls /app

# Small model in RAM: one thread, few steps, one picture in about 30 s.
ENV GNX_THREADS=1 \
    GNX_MAX_STEPS=12 \
    GNX_DEFAULT_STEPS=8 \
    GNX_DEFAULT_SIZE=256

EXPOSE 7860

RUN useradd -m -u 1000 user && mkdir -p /app/weights && chown -R user:user /app
USER user

# Weights are fetched at start, not baked in, so a restart serves the newest ones.
CMD ["sh", "-c", "python deploy/fetch_weights.py && exec uvicorn gnx_image.server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
