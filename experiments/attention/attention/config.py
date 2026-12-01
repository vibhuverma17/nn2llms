"""Settings. `paper` is Appendix A.2.3/B; `mac` keeps the method and shrinks the sizes to fit a laptop."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import yaml


@dataclass
class Config:
    model: str = "search"          # "search" (RNNsearch) or "encdec" (RNNencdec)
    max_len: int = 50              # 30 or 50: the -30 / -50 models
    hidden: int = 1000             # n
    embed: int = 620               # m
    maxout: int = 500              # l
    align: int = 1000              # n'
    vocab: int = 30_000            # shortlist per language
    batch: int = 80
    train_shards: int = 30         # of the 30 WMT'14 fr-en shards on Hugging Face, spread evenly
    max_pairs: int = 0             # 0 = every pair that passes the length filter
    hours: float = 120.0           # the paper trained each model for about 5 days
    valid_every: int = 2000        # updates
    beam: int = 12                 # not stated in the paper; GroundHog's sampler default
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
