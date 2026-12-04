from __future__ import annotations

from dataclasses import asdict, dataclass

import yaml


@dataclass
class Config:
    model: str = "search"
    max_len: int = 50
    hidden: int = 1000
    embed: int = 620
    maxout: int = 500
    align: int = 1000
    vocab: int = 30_000
    batch: int = 80
    train_shards: int = 30
    max_pairs: int = 0
    hours: float = 120.0
    valid_every: int = 2000
    beam: int = 12
    device: str = "auto"
    seed: int = 0
    data_dir: str = "data"
    output_dir: str = "runs"

    @property
    def name(self) -> str:
        return f"rnn{self.model}-{self.max_len}"

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "paper": {},
    "mac": {"hidden": 256, "embed": 256, "maxout": 256, "align": 256, "vocab": 20_000,
            "train_shards": 3, "max_pairs": 1_000_000, "hours": 12.0},
}


def make_config(preset: str, overrides=()) -> Config:
    cfg = Config(**PRESETS[preset])
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not hasattr(cfg, key):
            raise KeyError(f"Bad override {item!r}")
        setattr(cfg, key, yaml.safe_load(value))
    return cfg
