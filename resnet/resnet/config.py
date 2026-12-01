"""Experiment configuration. Defaults are the paper's CIFAR-10 settings (Sec. 4.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import yaml


@dataclass
class ModelConfig:
    depth: int = 20               # 6n+2: 20, 32, 44, 56, 110, 1202
    residual: bool = True         # False gives the plain counterpart


@dataclass
class DataConfig:
    root: str = "data"
    fake: bool = False            # random tensors instead of CIFAR-10, for a pipeline check


@dataclass
class OptimConfig:
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    milestones: list[int] = field(default_factory=lambda: [32_000, 48_000])
    gamma: float = 0.1
    warmup_lr: float | None = None   # ResNet-110: 0.01 until training error < 80%
    warmup_until_err: float = 80.0


@dataclass
class TrainConfig:
    iterations: int = 64_000
    batch_size: int = 128
    eval_every: int = 1_000
    device: str = "auto"
    amp: bool = False
    channels_last: bool = False
    seed: int = 0
    output_dir: str = "runs"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def make_config(overrides: Iterable[str] = ()) -> Config:
    """Paper defaults plus `section.key=value` overrides."""
    cfg = Config()
    for item in overrides:
        key, sep, value = item.partition("=")
        section, _, name = key.strip().partition(".")
        sub = getattr(cfg, section, None)
        if not sep or sub is None or not hasattr(sub, name):
            raise KeyError(f"Bad override {item!r}; expected section.key=value with a known key")
        setattr(sub, name, yaml.safe_load(value))
    return cfg
