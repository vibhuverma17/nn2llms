"""WMT'14 English->French (Sec. 4.1).

The paper trains on a 348M-word subset chosen by Axelrod et al.'s data selection; that subset was
published on a LIUM page that is no longer online, so this uses the full WMT'14 fr-en training
corpus from Hugging Face, sampled evenly across its 30 shards. Validation is newstest2013 (the
paper concatenates newstest2012 and 2013); the test set is newstest2014, 3,003 sentences, as in
the paper. Text is Moses-tokenized, case kept, and each side keeps its most frequent words.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sacremoses import MosesTokenizer

from attention.config import Config

REPO = "wmt/wmt14"
PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


def _pairs(filename: str) -> list[tuple[str, str]]:
    path = hf_hub_download(REPO, f"fr-en/{filename}", repo_type="dataset")
    rows = pq.read_table(path, columns=["translation"]).column("translation").to_pylist()
    return [(r["en"], r["fr"]) for r in rows]


def _tokenize(pairs, tok_en, tok_fr) -> list[tuple[list[str], list[str]]]:
    return [(tok_en.tokenize(en, escape=False), tok_fr.tokenize(fr, escape=False)) for en, fr in pairs]


def prepare(cfg: Config) -> Path:
    """Tokenize and cache train/valid/test once per (shards, pairs, length) setting."""
    out = Path(cfg.data_dir) / f"wmt14-s{cfg.train_shards}-p{cfg.max_pairs}-l{cfg.max_len}.json"
    if out.exists():
        return out
    tok_en, tok_fr = MosesTokenizer("en"), MosesTokenizer("fr")
    rng = random.Random(cfg.seed)
    shards = sorted({round(i * 29 / max(cfg.train_shards - 1, 1)) for i in range(cfg.train_shards)})
    train = []
    for k in shards:
        print(f"  shard {k:02d}: tokenizing")
        for en, fr in _tokenize(_pairs(f"train-{k:05d}-of-00030.parquet"), tok_en, tok_fr):
            if 0 < len(en) <= cfg.max_len and 0 < len(fr) <= cfg.max_len:
                train.append((en, fr))
    if cfg.max_pairs and len(train) > cfg.max_pairs:
        train = rng.sample(train, cfg.max_pairs)
    data = {"train": train,
            "valid": _tokenize(_pairs("validation-00000-of-00001.parquet"), tok_en, tok_fr),
            "test": _tokenize(_pairs("test-00000-of-00001.parquet"), tok_en, tok_fr)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))
    return out


class Vocab:
    def __init__(self, sentences: list[list[str]], size: int) -> None:
        counts = Counter(w for s in sentences for w in s)
        self.words = SPECIALS + [w for w, _ in counts.most_common(size - len(SPECIALS))]
        self.index = {w: i for i, w in enumerate(self.words)}

    def encode(self, sentence: list[str]) -> list[int]:
        return [self.index.get(w, self.index[UNK]) for w in sentence] + [self.index[EOS]]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.words[i] for i in ids if i not in (self.index[EOS], self.index[PAD], self.index[BOS])]

    def has_unk(self, sentence: list[str]) -> bool:
        return any(w not in self.index for w in sentence)


def load(cfg: Config) -> tuple[dict, Vocab, Vocab]:
    data = json.loads(prepare(cfg).read_text())
    src = Vocab([en for en, _ in data["train"]], cfg.vocab)
    tgt = Vocab([fr for _, fr in data["train"]], cfg.vocab)
    return data, src, tgt


def batches(pairs: list, src: Vocab, tgt: Vocab, cfg: Config, rng: random.Random):
    """Appendix B.2: shuffle once, then repeatedly take 1,600 pairs, sort them by length and cut
    them into 20 minibatches of 80, traversing the data in order."""
    order = list(range(len(pairs)))
    rng.shuffle(order)
    group = cfg.batch * 20
    while True:
        for g in range(0, len(order), group):
            chunk = sorted(order[g:g + group], key=lambda i: len(pairs[i][1]))
            for b in range(0, len(chunk), cfg.batch):
                yield [(src.encode(pairs[i][0]), tgt.encode(pairs[i][1])) for i in chunk[b:b + cfg.batch]]
