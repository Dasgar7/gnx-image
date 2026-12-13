"""GNX Image 1.0 — a small text-to-image diffusion model, written by Genex.

Everything here is trained from scratch on our own training run:
the U-Net denoiser, the word text tower, the noise schedule,
the classifier-free guidance and the samplers. No pretrained weights.
"""

from .config import ModelConfig, TrainConfig
from .unet import UNet
from .text import TextEncoder, WordTokenizer
from .diffusion import alpha_bar, sigma_of_t, predict_x0
from .sampler import sample_images

__version__ = "1.0.0"
__all__ = [
    "ModelConfig",
    "TrainConfig",
    "UNet",
    "TextEncoder",
    "WordTokenizer",
    "alpha_bar",
    "sigma_of_t",
    "predict_x0",
    "sample_images",
    "__version__",
]
