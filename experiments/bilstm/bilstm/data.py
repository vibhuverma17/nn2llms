"""CoNLL-2000 chunking, CoNLL-2003 NER and Senna embeddings (Sec. 4.1 and 4.2.3).

CoNLL-2000 has no validation set; as in the paper, part of the training data is held out.
CoNLL-2003 uses IOB1 tags; the paper uses BIO2, so they are converted.
Senna embeddings (130K words x 50 dims) come under Senna's own non-commercial licence.
"""

from __future__ import annotations

import io
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

CONLL2000 = "https://github.com/teropa/nlp/raw/master/resources/corpora/conll2000/{}.txt"
CONLL2003 = "https://data.deepai.org/conll2003.zip"
SENNA = "https://ronan.collobert.com/senna/senna-v3.0.tgz"

Sentence = tuple[list[str], list[str]]


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def _read_columns(text: str, tag_col: int) -> list[Sentence]:
    sents, words, tags = [], [], []
    for line in text.splitlines():
        if not line.strip() or line.startswith("-DOCSTART-"):
            if words:
                sents.append((words, tags))
            words, tags = [], []
            continue
        cols = line.split()
        words.append(cols[0])
        tags.append(cols[tag_col])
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


def load(task: str, root: Path, holdout: int = 1000) -> dict[str, list[Sentence]]:
    root = Path(root)
    if task == "chunking":
        train = _read_columns(_fetch(CONLL2000.format("train"), root / "conll2000" / "train.txt").read_text(), 2)
        test = _read_columns(_fetch(CONLL2000.format("test"), root / "conll2000" / "test.txt").read_text(), 2)
        return {"train": train[:-holdout], "valid": train[-holdout:], "test": test}
    if task == "ner":
        archive = zipfile.ZipFile(_fetch(CONLL2003, root / "conll2003.zip"))
        split = lambda name: [(w, iob1_to_bio2(t)) for w, t in
                              _read_columns(archive.read(name).decode("utf-8"), 3)]
        return {"train": split("train.txt"), "valid": split("valid.txt"), "test": split("test.txt")}
    raise ValueError(f"Unknown task {task!r}")


def normalize(word: str) -> str:
    """Senna's lookup form: lower case, digits replaced by 0."""
    return re.sub(r"\d", "0", word.lower())


def load_senna(root: Path) -> tuple[list[str], list[list[float]]]:
    words_file, vectors_file = Path(root) / "senna_words.lst", Path(root) / "senna_embeddings.txt"
    if not vectors_file.exists():
        tgz = _fetch(SENNA, Path(root) / "senna-v3.0.tgz")
        with tarfile.open(tgz) as tar:
            words_file.write_bytes(tar.extractfile("senna/hash/words.lst").read())
            vectors_file.write_bytes(tar.extractfile("senna/embeddings/embeddings.txt").read())
    words = words_file.read_text(encoding="latin-1").split("\n")
    vectors = [[float(v) for v in line.split()] for line in io.StringIO(vectors_file.read_text()) if line.strip()]
    return words[:len(vectors)], vectors
