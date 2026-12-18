from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from datasets import load_dataset

CONLL2003 = "https://data.deepai.org/conll2003.zip"

# GLUE tasks run here: name -> (HF config, text fields, number of labels; 1 = regression)
GLUE = {
    "rte": ("rte", ("sentence1", "sentence2"), 2),
    "mrpc": ("mrpc", ("sentence1", "sentence2"), 2),
    "stsb": ("stsb", ("sentence1", "sentence2"), 1),
    "cola": ("cola", ("sentence", None), 2),
    "sst2": ("sst2", ("sentence", None), 2),
}


def load_glue(task: str) -> dict:
    """Train and dev splits. GLUE's test labels are hidden behind its evaluation server, so like most
    replications we report dev scores."""
    config, (a, b), _ = GLUE[task]
    ds = load_dataset("nyu-mll/glue", config)
    pick = lambda split: [(r[a], r[b] if b else None, float(r["label"])) for r in ds[split]]
    return {"train": pick("train"), "dev": pick("validation")}


def _read_conll(text: str) -> list[tuple[list[str], list[str]]]:
    sents, words, tags = [], [], []
    for line in text.splitlines():
        if not line.strip() or line.startswith("-DOCSTART-"):
            if words:
                sents.append((words, tags))
            words, tags = [], []
            continue
        cols = line.split()
        words.append(cols[0])
        tags.append(cols[3])
    if words:
        sents.append((words, tags))
    return sents


def iob1_to_bio2(tags: list[str]) -> list[str]:
    out = []
    for i, t in enumerate(tags):
        if t.startswith("I-") and (i == 0 or tags[i - 1] == "O" or tags[i - 1][2:] != t[2:]):
            t = "B-" + t[2:]
        out.append(t)
    return out


def load_conll2003(root: Path) -> dict:
    """CoNLL-2003 English NER, the same copy the BiLSTM-CRF replication uses (Part I)."""
    path = Path(root) / "conll2003.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CONLL2003, path)
    z = zipfile.ZipFile(path)
    split = lambda n: [(w, iob1_to_bio2(t)) for w, t in _read_conll(z.read(n).decode("utf-8"))]
    return {"train": split("train.txt"), "dev": split("valid.txt"), "test": split("test.txt")}
