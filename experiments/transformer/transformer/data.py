"""WMT'14 English->German (Sec. 5.1): ~4.5M training pairs, newstest2013 for development and
newstest2014 (3,003 sentences) for test, from Hugging Face's wmt/wmt14. Text is Moses-tokenized and
split by one byte-pair encoding shared by both languages, then batched by approximate length so
each batch holds about `batch_tokens` source and target tokens."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from sacremoses import MosesTokenizer
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from transformer.config import Config

REPO = "wmt/wmt14"
PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"


def _pairs(filename: str) -> list[tuple[str, str]]:
    path = hf_hub_download(REPO, f"de-en/{filename}", repo_type="dataset")
    rows = pq.read_table(path, columns=["translation"]).column("translation").to_pylist()
    return [(r["en"], r["de"]) for r in rows]


def prepare(cfg: Config) -> Path:
    """Moses-tokenize, learn the shared BPE, encode. Cached per (pairs, vocab, length) setting."""
    out = Path(cfg.data_dir) / f"wmt14-ende-p{cfg.max_pairs}-v{cfg.vocab}-l{cfg.max_len}"
    if (out / "train.pt").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tok = {"en": MosesTokenizer("en"), "de": MosesTokenizer("de")}
    moses = lambda pairs: [(tok["en"].tokenize(en, escape=False, return_str=True),
                            tok["de"].tokenize(de, escape=False, return_str=True)) for en, de in pairs]
    train = []
    for k in range(3):
        print(f"  train shard {k}: Moses tokenization")
        train += _pairs(f"train-{k:05d}-of-00003.parquet")
    if cfg.max_pairs and len(train) > cfg.max_pairs:
        train = random.Random(cfg.seed).sample(train, cfg.max_pairs)
    splits = {"train": moses(train), "valid": moses(_pairs("validation-00000-of-00001.parquet")),
              "test": moses(_pairs("test-00000-of-00001.parquet"))}

    bpe = Tokenizer(models.BPE(unk_token=UNK, end_of_word_suffix="</w>"))
    bpe.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    bpe.decoder = decoders.BPEDecoder(suffix="</w>")
    trainer = trainers.BpeTrainer(vocab_size=cfg.vocab, special_tokens=[PAD, BOS, EOS, UNK], end_of_word_suffix="</w>")
    bpe.train_from_iterator((s for pair in splits["train"] for s in pair), trainer)
    bpe.save(str(out / "bpe.json"))

    eos = bpe.token_to_id(EOS)
    for name, pairs in splits.items():
        src_ids = [e.ids for e in bpe.encode_batch([en for en, _ in pairs])]
        tgt_ids = [e.ids for e in bpe.encode_batch([de for _, de in pairs])]
        keep = lambda a, b: name != "train" or (0 < len(a) < cfg.max_len and 0 < len(b) < cfg.max_len)
        torch.save([(a + [eos], b + [eos]) for a, b in zip(src_ids, tgt_ids) if keep(a, b)], out / f"{name}.pt")
        if name != "train":
            (out / f"{name}.moses.json").write_text(json.dumps(pairs))
    return out


def load(cfg: Config):
    root = prepare(cfg)
    bpe = Tokenizer.from_file(str(root / "bpe.json"))
    data = {name: torch.load(root / f"{name}.pt") for name in ("train", "valid", "test")}
    text = {name: json.loads((root / f"{name}.moses.json").read_text()) for name in ("valid", "test")}
    return data, text, bpe


def token_batches(pairs: list, max_tokens: int, rng: random.Random, shuffle: bool = True):
    """Group pairs of similar length so each batch holds about max_tokens per side (padding included)."""
    order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i][1]), len(pairs[i][0])))
    batches, cur, width = [], [], 0
    for i in order:
        longest = max(len(pairs[i][0]), len(pairs[i][1]))
        if cur and max(width, longest) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, width = [], 0
        cur.append(i)
        width = max(width, longest)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(pairs: list, idx: list[int], pad: int, bos: int, device):
    """(src, tgt_in, tgt_out) padded tensors; tgt_in starts with <s>, tgt_out ends with </s>."""
    src_len = max(len(pairs[i][0]) for i in idx)
    tgt_len = max(len(pairs[i][1]) for i in idx)
    src = torch.full((len(idx), src_len), pad, dtype=torch.long)
    tgt_in = torch.full((len(idx), tgt_len), pad, dtype=torch.long)
    tgt_out = torch.full((len(idx), tgt_len), pad, dtype=torch.long)
    for row, i in enumerate(idx):
        s, t = pairs[i]
        src[row, :len(s)] = torch.tensor(s)
        tgt_in[row, :len(t)] = torch.tensor([bos] + t[:-1])
        tgt_out[row, :len(t)] = torch.tensor(t)
    return src.to(device), tgt_in.to(device), tgt_out.to(device)
