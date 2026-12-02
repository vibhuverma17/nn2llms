"""Typed experiment configuration loaded from YAML, with `section.key=value` overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import yaml


@dataclass
class ModelConfig:
    arch: str = "alexnet"         # "alexnet", or "lenet5": the pre-AlexNet baseline (LeCun et al., 1998)
    num_classes: int = 1000
    conv_channels: list[int] = field(default_factory=lambda: [96, 256, 384, 384, 256])
    groups: int = 2               # Sec. 3.2: conv2/4/5 only see kernel maps on their own GPU
    use_lrn: bool = True          # Sec. 3.3
    pool_kernel: int = 3          # Sec. 3.4: overlapping pooling z=3, s=2 (z=2 is the ablation)
    dropout: float = 0.5          # Sec. 4.2
    conv1_padding: int = 2        # 224 input + pad 2 gives the 55x55 conv1 maps of Fig. 2
    init: str = "paper"           # Sec. 5, or "kaiming"


@dataclass
class DataConfig:
    dataset: str = "imagefolder"  # "imagefolder" or "fake" (synthetic, for smoke tests)
    root: str = "data/imagenet"
    train_dir: str = "train"
    val_dir: str = "val"
    resize: int = 256             # Sec. 2
    crop: int = 224               # Sec. 4.1
    pca_std: float = 0.1          # Sec. 4.1
    normalization: str = "paper"  # "paper": 0-255 minus mean; "standard": (x-mean)/std
    stats_file: str | None = None # mean image + RGB PCA, from `run.py stats`
    num_workers: int = 8
    fake_size: int = 512


@dataclass
class OptimConfig:
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "plateau"    # "plateau" (Sec. 5) or "step"
    plateau_patience: int = 5
    step_milestones: list[int] = field(default_factory=lambda: [30, 60, 80])
    lr_factor: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = 90
    batch_size: int = 128
    device: str = "auto"
    amp: bool = False             # bfloat16 autocast on MPS/CPU, float16 on CUDA
    channels_last: bool = False
    seed: int = 0
    log_every: int = 50
    max_steps_per_epoch: int | None = None
    output_dir: str = "runs/alexnet"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _set(cfg: Config, dotted: str, value) -> None:
    section, _, key = dotted.partition(".")
    sub = getattr(cfg, section, None)
    if sub is None or not key or not hasattr(sub, key):
        raise KeyError(f"Unknown config key: {dotted!r}")
    setattr(sub, key, value)


def config_from_dict(raw: dict, overrides: Iterable[str] = ()) -> Config:
    cfg = Config()
    for section, values in raw.items():
        for key, value in (values or {}).items():
            _set(cfg, f"{section}.{key}", value)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        _set(cfg, key.strip(), yaml.safe_load(value))
    return cfg


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {} if path else {}
    return config_from_dict(raw, overrides)
