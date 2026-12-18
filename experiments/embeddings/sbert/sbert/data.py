from __future__ import annotations

import random

from datasets import load_dataset

# The seven STS test sets of Table 1, as packaged by MTEB. Gold scores are 0-5.
STS = {"STS12": "mteb/sts12-sts", "STS13": "mteb/sts13-sts", "STS14": "mteb/sts14-sts", "STS15": "mteb/sts15-sts",
       "STS16": "mteb/sts16-sts", "STSb": "mteb/stsbenchmark-sts", "SICK-R": "mteb/sickr-sts"}


def load_sts(name: str, split: str = "test") -> list[tuple[str, str, float]]:
    d = load_dataset(STS[name], split=split)
    return [(r["sentence1"], r["sentence2"], float(r["score"])) for r in d]


def load_nli(seed: int = 0) -> list[tuple[str, str, int]]:
    """SNLI + MultiNLI training pairs (Sec. 3.1): ~943k pairs labelled entailment / neutral / contradiction.
    SNLI pairs without a gold label (label -1) are dropped."""
    rows = []
    for name in ("stanfordnlp/snli", "nyu-mll/multi_nli"):
        d = load_dataset(name, split="train")
        rows += [(p, h, int(y)) for p, h, y in zip(d["premise"], d["hypothesis"], d["label"]) if y >= 0]
    random.Random(seed).shuffle(rows)
    return rows
