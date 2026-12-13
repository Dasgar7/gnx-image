"""Our own U-Net denoiser for pixel-space diffusion at 64x64 (and 128x128).

ResNet blocks, self-attention, cross-attention to our text embeddings,
sinusoidal time features and a small mid block. 54.0M parameters in the
64x64 preset.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 1):
        if channels % g == 0:
            return g
    return 1


class TimeEmbedding(nn.Module):
    """Sinusoidal features of the continuous time step, then a small MLP."""

    def __init__(self, dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t is in [0, 1]
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb_dim, cout)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        out = F.scaled_dot_product_attention(
            q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        )
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    """Image tokens attend to our text tokens."""

    def __init__(self, channels: int, text_dim: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.to_q = nn.Conv2d(channels, channels, 1)
        self.to_k = nn.Linear(text_dim, channels)
        self.to_v = nn.Linear(text_dim, channels)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.to_q(self.norm(x)).reshape(b, self.heads, c // self.heads, h * w).transpose(-1, -2)
        k = self.to_k(text).reshape(b, -1, self.heads, c // self.heads).transpose(1, 2)
        v = self.to_v(text).reshape(b, -1, self.heads, c // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Level(nn.Module):
    """Two ResBlocks, plus attention when this resolution asks for it."""

    def __init__(self, cin: int, cout: int, temb_dim: int, text_dim: int, heads: int,
                 use_attn: bool, dropout: float = 0.0):
        super().__init__()
        self.b1 = ResBlock(cin, cout, temb_dim, dropout)
        self.b2 = ResBlock(cout, cout, temb_dim, dropout)
        self.self_attn = SelfAttention(cout, heads) if use_attn else None
        self.cross_attn = CrossAttention(cout, text_dim, heads) if use_attn else None

    def forward(self, x: torch.Tensor, temb: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        x = self.b2(self.b1(x, temb), temb)
        if self.self_attn is not None:
            x = self.self_attn(x)
            x = self.cross_attn(x, text)
        return x


def downsample(c: int) -> nn.Module:
    return nn.Conv2d(c, c, 3, stride=2, padding=1)


def upsample(c: int) -> nn.Module:
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1))


class UNet(nn.Module):
    def __init__(self, res: int = 64, base: int = 128, mults=(1, 2, 2, 4), attn_res=(16,),
                 text_dim: int = 256, in_ch: int = 3, out_ch: int = 3, heads: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.res = res
        self.in_ch = in_ch
        self.out_ch = out_ch
        chans = [base * m for m in mults]
        temb_dim = base * 4

        self.time = TimeEmbedding(temb_dim)
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        r = res
        self.downs = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cin = base
        for i, cout in enumerate(chans):
            self.downs.append(Level(cin, cout, temb_dim, text_dim, heads, r in attn_res, dropout))
            self.downsamples.append(downsample(cout) if i < len(chans) - 1 else nn.Identity())
            cin = cout
            r //= 2

        self.mid = Level(chans[-1], chans[-1], temb_dim, text_dim, heads, True, dropout)

        self.ups = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        cin = chans[-1]
        for i in reversed(range(len(chans))):
            cout = chans[i]
            self.ups.append(Level(cin + cout, cout, temb_dim, text_dim, heads, (res >> (len(chans) - 1 - i)) in attn_res, dropout))
            self.upsamples.append(upsample(cout) if i > 0 else nn.Identity())
            cin = cout

        self.out_norm = nn.GroupNorm(_groups(chans[0]), chans[0])
        self.out_conv = nn.Conv2d(chans[0], out_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        temb = self.time(t)
        h = self.in_conv(x)
        skips = []
        for level, down in zip(self.downs, self.downsamples):
            h = level(h, temb, text)
            skips.append(h)
            h = down(h)
        h = self.mid(h, temb, text)
        for level, up in zip(self.ups, self.upsamples):
            h = torch.cat([h, skips.pop()], dim=1)
            h = level(h, temb, text)
            h = up(h)
        return self.out_conv(F.silu(self.out_norm(h)))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
