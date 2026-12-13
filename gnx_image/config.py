"""Model and training configs for GNX Image 1.0."""

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    """Shape of the denoiser and the text tower."""

    res: int = 64            # image resolution, square
    base: int = 128          # channels at the highest resolution
    mults: tuple = (1, 2, 2, 4)
    attn_res: tuple = (16,)  # resolutions that get self + cross attention
    text_dim: int = 256
    text_layers: int = 4
    text_heads: int = 4
    vocab_size: int = 8192
    max_tokens: int = 48
    channels: int = 3

    @staticmethod
    def gnx64() -> "ModelConfig":
        return ModelConfig()

    @staticmethod
    def gnx128() -> "ModelConfig":
        # Same code path, one more level of resolution and attention at 32 and 16.
        return ModelConfig(res=128, base=128, mults=(1, 2, 2, 2, 4), attn_res=(32, 16))

    @staticmethod
    def smoke() -> "ModelConfig":
        # Tiny shape used only to test the pipeline on CPU.
        return ModelConfig(
            res=32,
            base=32,
            mults=(1, 1, 2),
            attn_res=(8,),
            text_dim=64,
            text_layers=1,
            text_heads=2,
            vocab_size=2048,
            max_tokens=16,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mults"] = list(self.mults)
        d["attn_res"] = list(self.attn_res)
        return d

    @staticmethod
    def from_dict(d: dict) -> "ModelConfig":
        d = dict(d)
        d["mults"] = tuple(d.get("mults", (1, 2, 2, 4)))
        d["attn_res"] = tuple(d.get("attn_res", (16,)))
        known = {f for f in ModelConfig.__dataclass_fields__}
        return ModelConfig(**{k: v for k, v in d.items() if k in known})


@dataclass
class TrainConfig:
    """Training loop settings tuned for a free Colab T4."""

    out_dir: str = "runs/gnx64"
    steps: int = 90000
    batch_size: int = 32
    lr: float = 3e-4
    warmup: int = 500
    min_lr_ratio: float = 0.05
    ema_decay: float = 0.9999
    grad_clip: float = 1.0
    cfg_dropout: float = 0.10
    ckpt_every: int = 300
    sample_every: int = 500
    log_every: int = 20
    amp: bool = True
    seed: int = 0
    keep_ckpts: int = 2

    def to_dict(self) -> dict:
        return asdict(self)
