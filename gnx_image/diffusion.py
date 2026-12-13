"""Our own noise schedule and diffusion maths.

Continuous time t in [0, 1]. Cosine schedule with a small offset, which also
gives zero signal at t=1 (so the sampler starts from pure noise).
We train with v-prediction, which is stable at both ends of the schedule.
"""

import math

import torch

OFFSET = 0.008


def alpha_bar(t: torch.Tensor) -> torch.Tensor:
    """Signal strength, from 1 at t=0 to 0 at t=1."""
    return torch.cos((t + OFFSET) / (1.0 + OFFSET) * (math.pi / 2)).pow(2)


def sigma_of_t(t: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(1.0 - alpha_bar(t), min=1e-8))


def alpha_of_t(t: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(alpha_bar(t), min=1e-8))


def predict_x0(v: torch.Tensor, x_t: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """v-prediction -> clean image estimate x0."""
    ab = ab[:, None, None, None]
    return torch.sqrt(ab) * x_t - torch.sqrt(1.0 - ab) * v


def predict_eps(v: torch.Tensor, x_t: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    ab = ab[:, None, None, None]
    return torch.sqrt(ab) * v + torch.sqrt(1.0 - ab) * x_t


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
    ab = alpha_bar(t)[:, None, None, None]
    x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
    return x_t


def v_target(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    ab = alpha_bar(t)[:, None, None, None]
    return torch.sqrt(ab) * noise - torch.sqrt(1.0 - ab) * x0


def diffusion_loss(model, x0: torch.Tensor, text: torch.Tensor, text_null: torch.Tensor,
                   cfg_dropout: float = 0.1, generator: torch.Generator = None) -> torch.Tensor:
    """One training step of the denoiser. Returns the v-prediction MSE."""
    b = x0.shape[0]
    dev = x0.device
    t = torch.rand(b, device=dev, generator=generator)
    noise = torch.randn(x0.shape, device=dev, generator=generator)
    x_t = q_sample(x0, t, noise)
    target = v_target(x0, t, noise)
    if cfg_dropout > 0:
        drop = torch.rand(b, device=dev, generator=generator) < cfg_dropout
        if drop.any():
            text = torch.where(drop[:, None, None], text_null, text)
    pred = model(x_t, t, text)
    return torch.nn.functional.mse_loss(pred.float(), target.float())
