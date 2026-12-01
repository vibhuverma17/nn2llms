"""Settings. `base` and `big` are the paper's (Sec. 5, Table 3); `mac` keeps the method and shrinks
the scale. Each Table 3 row is a named variant: a set of overrides on top of the base model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import yaml


@dataclass
class Config:
    layers: int = 6                  # N
    d_model: int = 512
    d_ff: int = 2048
    heads: int = 8                   # h
    d_k: int = 0                     # 0 = d_model / heads
    d_v: int = 0
    dropout: float = 0.1             # P_drop
    label_smoothing: float = 0.1     # eps_ls
    learned_positions: bool = False  # Table 3 (E)
    vocab: int = 37_000              # shared BPE vocabulary (Sec. 5.1)
    max_len: int = 256               # drop training pairs longer than this (tokens per side)
    batch_tokens: int = 25_000       # per side, per optimizer step (Sec. 5.1)
    micro_tokens: int = 25_000       # per forward pass; smaller values accumulate gradients
    warmup: int = 4000
    steps: int = 100_000
    save_every: int = 1500           # "10-minute intervals" at 0.4 s/step
    average_last: int = 5            # checkpoints averaged for the test set
    beam: int = 4
    length_penalty: float = 0.6      # alpha
    max_pairs: int = 0               # 0 = all ~4.5M training pairs
    device: str = "auto"
    seed: int = 0
    data_dir: str = "data"
    output_dir: str = "runs"

    @property
    def head_k(self) -> int:
        return self.d_k or self.d_model // self.heads

    @property
    def head_v(self) -> int:
        return self.d_v or self.d_model // self.heads

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "base": {},
    "big": {"d_model": 1024, "d_ff": 4096, "heads": 16, "dropout": 0.3, "steps": 300_000, "average_last": 20},
    "mac": {"layers": 3, "d_model": 256, "d_ff": 1024, "heads": 4, "vocab": 16_000, "max_len": 100,
            "batch_tokens": 8_000, "micro_tokens": 4_000, "steps": 30_000, "warmup": 4000, "save_every": 1000,
            "max_pairs": 1_000_000},
}

# Table 3, rows (A)-(E): overrides of the base model, and the paper's dev results (PPL, BLEU, params in M).
TABLE3 = {
    "base":     ([], (4.92, 25.8, 65)),
    "A-h1":     (["heads=1", "d_k=512", "d_v=512"], (5.29, 24.9, None)),
    "A-h4":     (["heads=4", "d_k=128", "d_v=128"], (5.00, 25.5, None)),
    "A-h16":    (["heads=16", "d_k=32", "d_v=32"], (4.91, 25.8, None)),
    "A-h32":    (["heads=32", "d_k=16", "d_v=16"], (5.01, 25.4, None)),
    "B-dk16":   (["d_k=16"], (5.16, 25.1, 58)),
    "B-dk32":   (["d_k=32"], (5.01, 25.4, 60)),
    "C-N2":     (["layers=2"], (6.11, 23.7, 36)),
    "C-N4":     (["layers=4"], (5.19, 25.3, 50)),
    "C-N8":     (["layers=8"], (4.88, 25.5, 80)),
    "C-d256":   (["d_model=256", "d_k=32", "d_v=32"], (5.75, 24.5, 28)),
    "C-d1024":  (["d_model=1024", "d_k=128", "d_v=128"], (4.66, 26.0, 168)),
    "C-ff1024": (["d_ff=1024"], (5.12, 25.4, 53)),
    "C-ff4096": (["d_ff=4096"], (4.75, 26.2, 90)),
    "D-drop0":  (["dropout=0.0"], (5.77, 24.6, None)),
    "D-drop2":  (["dropout=0.2"], (4.95, 25.5, None)),
    "D-ls0":    (["label_smoothing=0.0"], (4.67, 25.3, None)),
    "D-ls2":    (["label_smoothing=0.2"], (5.47, 25.7, None)),
    "E-learned": (["learned_positions=true"], (4.92, 25.7, None)),
    "big":      (["d_model=1024", "d_ff=4096", "heads=16", "dropout=0.3", "steps=300000"], (4.33, 26.4, 213)),
}


def make_config(preset: str, overrides=()) -> Config:
    cfg = Config(**PRESETS[preset])
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not hasattr(cfg, key):
            raise KeyError(f"Bad override {item!r}")
        setattr(cfg, key, yaml.safe_load(value))
    return cfg
