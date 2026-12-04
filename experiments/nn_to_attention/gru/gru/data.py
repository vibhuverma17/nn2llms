from __future__ import annotations

import pickle
import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/czhuang/JSB-Chorales-dataset/master/jsb-chorales-quarter.pkl"
LOW, HIGH = 21, 108


def load_jsb(root: Path) -> dict[str, list[torch.Tensor]]:
    path = Path(root) / "jsb-chorales-quarter.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with open(path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    rolls = {}
    for split in ("train", "valid", "test"):
        rolls[split] = []
        for seq in raw[split]:
            roll = torch.zeros(len(seq), HIGH - LOW + 1)
            for t, notes in enumerate(seq):
                for n in notes:
                    roll[t, int(n) - LOW] = 1
            rolls[split].append(roll)
    return rolls
