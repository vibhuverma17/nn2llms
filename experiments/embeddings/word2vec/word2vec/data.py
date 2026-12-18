from __future__ import annotations

import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

TEXT8 = "http://mattmahoney.net/dc/text8.zip"
QUESTIONS = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_text8(root: Path) -> list[str]:
    """text8: the first 10^8 bytes of an English Wikipedia dump, lower-cased, ~17M words."""
    archive = zipfile.ZipFile(_fetch(TEXT8, Path(root) / "text8.zip"))
    return archive.read("text8").decode("utf-8").split()


class Vocab:
    """Words seen at least min_count times, sorted by frequency (the papers drop words seen < 5 times)."""

    def __init__(self, words: list[str], min_count: int = 5) -> None:
        counts = Counter(words)
        kept = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
        self.words = kept
        self.index = {w: i for i, w in enumerate(kept)}
        self.counts = np.array([counts[w] for w in kept], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, words: list[str]) -> np.ndarray:
        get = self.index.get
        ids = np.fromiter((get(w, -1) for w in words), dtype=np.int64, count=len(words))
        return ids[ids >= 0]


def load_questions(root: Path) -> dict[str, list[tuple[str, str, str, str]]]:
    """The Semantic-Syntactic Word Relationship test set (Mikolov et al. 2013a): 8,869 semantic and
    10,675 syntactic questions in 14 sections. The first five sections are semantic."""
    text = _fetch(QUESTIONS, Path(root) / "questions-words.txt").read_text()
    sections: dict[str, list[tuple[str, str, str, str]]] = {}
    name = ""
    for line in text.splitlines():
        if line.startswith(":"):
            name = line[1:].strip()
            sections[name] = []
        elif line.strip():
            a, b, c, d = line.lower().split()
            sections[name].append((a, b, c, d))
    return sections


SEMANTIC = {"capital-common-countries", "capital-world", "currency", "city-in-state", "family"}
