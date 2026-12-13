"""Our own samplers: deterministic DDIM and a second-order Heun solver in
sigma space. Both work from the same v-prediction model and support
classifier-free guidance.
"""

import torch

from .diffusion import alpha_of_t, alpha_bar, sigma_of_t


def _cfg_forward(model, x, t, text_cond, text_null, guidance: float):
    """One guided model call: run conditional and unconditional as one batch."""
    b = x.shape[0]
    xt = torch.cat([x, x], dim=0)
    tt = torch.cat([t, t], dim=0)
    txt = torch.cat([text_cond, text_null], dim=0)
    v = model(xt, tt, txt)
    v_c, v_u = v[:b], v[b:]
    return v_u + guidance * (v_c - v_u)


def _t_grid(steps: int, device, t_start: float = 1.0, t_end: float = 0.0):
    return torch.linspace(t_start, t_end, steps + 1, device=device)


@torch.no_grad()
def ddim_sample(model, text_cond, text_null, steps: int = 50, guidance: float = 3.0,
                shape=(3, 64, 64), seed: int = None, device=None, generator=None):
    """Deterministic DDIM. One model call per step."""
    dev = device or text_cond.device
    g = generator
    if g is None and seed is not None:
        g = torch.Generator(device=dev).manual_seed(seed)
    b = text_cond.shape[0]
    x = torch.randn((b, *shape), device=dev, generator=g)
    ts = _t_grid(steps, dev)
    for i in range(steps):
        t = ts[i].repeat(b)
        v = _cfg_forward(model, x, t, text_cond, text_null, guidance)
        ab = alpha_bar(ts[i])
        x0 = torch.sqrt(ab) * x - torch.sqrt(1.0 - ab) * v
        eps = torch.sqrt(ab) * v + torch.sqrt(1.0 - ab) * x
        ab_next = alpha_bar(ts[i + 1])
        x = torch.sqrt(ab_next) * x0 + torch.sqrt(1.0 - ab_next) * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def heun_sample(model, text_cond, text_null, steps: int = 25, guidance: float = 3.0,
                shape=(3, 64, 64), seed: int = None, device=None, generator=None):
    """Second-order Heun solver on the probability-flow ODE dx/dsigma.

    Two model calls per step, so steps=25 costs about the same as DDIM 50.
    """
    dev = device or text_cond.device
    g = generator
    if g is None and seed is not None:
        g = torch.Generator(device=dev).manual_seed(seed)
    b = text_cond.shape[0]
    x = torch.randn((b, *shape), device=dev, generator=g)
    ts = _t_grid(steps, dev)
    B = b

    def x0_of(xv, t):
        tt = t.repeat(B)
        v = _cfg_forward(model, xv, tt, text_cond, text_null, guidance)
        ab = alpha_bar(t)
        return torch.sqrt(ab) * xv - torch.sqrt(1.0 - ab) * v

    for i in range(steps):
        t = ts[i]
        t_n = ts[i + 1]
        s = sigma_of_t(t).item()
        s_n = sigma_of_t(t_n).item()
        a = alpha_of_t(t).item()
        h = s_n - s

        x0 = x0_of(x, t)
        f1 = (x - a * x0) / max(s, 1e-6)
        x_euler = x + h * f1
        if i < steps - 1:
            x0b = x0_of(x_euler, t_n)
            a_n = alpha_of_t(t_n).item()
            f2 = (x_euler - a_n * x0b) / max(s_n, 1e-6)
            x = x + 0.5 * h * (f1 + f2)
        else:
            x = x_euler
    ab = alpha_bar(torch.zeros((), device=dev))
    v = _cfg_forward(model, x, torch.zeros(B, device=dev), text_cond, text_null, guidance)
    x = torch.sqrt(ab) * x - torch.sqrt(1.0 - ab) * v
    return x.clamp(-1, 1)


def sample_images(model, text_cond, text_null, steps: int = 50, guidance: float = 3.0,
                  shape=(3, 64, 64), seed: int = None, sampler: str = "ddim", device=None):
    if sampler == "heun":
        return heun_sample(model, text_cond, text_null, steps, guidance, shape, seed, device)
    return ddim_sample(model, text_cond, text_null, steps, guidance, shape, seed, device)


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] float images -> (N, H, W, 3) uint8."""
    x = ((x.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1)
