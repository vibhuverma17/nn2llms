"""CoNLL-2003 NER with BERT two ways (Devlin et al. 2018, Sec. 5.3, Table 7).

Fine-tuning: a linear layer on each word's first WordPiece, all of BERT trained, no CRF.
Feature-based: BERT frozen; its hidden states for each word's first WordPiece are fed to a randomly
initialised two-layer, 768-unit BiLSTM, then a linear layer. Only the BiLSTM and the layer are trained.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from contextlib import nullcontext

from transformers import AutoTokenizer, BertModel, get_linear_schedule_with_warmup

from bert.metrics import entity_f1


def tag_set(data: dict) -> list[str]:
    return sorted({t for _, tags in data["train"] for t in tags})


def encode_words(tok, sentences: list[list[str]], max_len: int = 256):
    """Tokenize pre-split words; return the batch and, per sentence, the position of each word's first piece."""
    enc = tok(sentences, is_split_into_words=True, truncation=True, max_length=max_len, padding=True,
              return_tensors="pt")
    firsts = []
    for i in range(len(sentences)):
        seen, pos = set(), []
        for j, w in enumerate(enc.word_ids(i)):
            if w is not None and w not in seen:
                seen.add(w)
                pos.append(j)
        firsts.append(pos)
    return enc, firsts


# ---------------------------------------------------------------- fine-tuning

class TokenTagger(nn.Module):
    def __init__(self, name: str, n_tags: int) -> None:
        super().__init__()
        self.bert = BertModel.from_pretrained(name, add_pooling_layer=False)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(self.bert.config.hidden_size, n_tags)

    def forward(self, **enc) -> torch.Tensor:
        return self.out(self.drop(self.bert(**enc).last_hidden_state))


def _gather(scores: torch.Tensor, firsts: list[list[int]]):
    rows = [scores[i, pos] for i, pos in enumerate(firsts)]
    return rows


@torch.no_grad()
def _predict_finetuned(model, tok, sents, tags, device):
    model.eval()
    out = []
    for i in range(0, len(sents), 64):
        words = [w for w, _ in sents[i:i + 64]]
        enc, firsts = encode_words(tok, words)
        with amp(device):
            scores = model(**{k: v.to(device) for k, v in enc.items()}).float().argmax(-1).cpu()
        for row, pos, w in zip(scores, firsts, words):
            pred = [tags[int(row[p])] for p in pos]
            out.append(pred + ["O"] * (len(w) - len(pred)))
    model.train()
    return out


def amp(device: str):
    """bfloat16 mixed precision on GPUs (about 30% faster here); weights and optimizer stay float32."""
    return torch.autocast(device, dtype=torch.bfloat16) if device in ("mps", "cuda") else nullcontext()


def finetune(data: dict, *, name: str, lr: float, epochs: int, batch: int, device: str, seed: int, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tags = tag_set(data)
    index = {t: i for i, t in enumerate(tags)}
    tok = AutoTokenizer.from_pretrained(name)
    model = TokenTagger(name, len(tags)).to(device)
    steps = epochs * ((len(data["train"]) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    start, curve = time.time(), []
    train = data["train"]
    for epoch in range(epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            chunk = [train[j] for j in order[i:i + batch]]
            enc, firsts = encode_words(tok, [w for w, _ in chunk])
            with amp(device):
                scores = model(**{k: v.to(device) for k, v in enc.items()}).float()
            logits = torch.cat(_gather(scores, firsts))
            gold = torch.tensor([index[t] for (_, ts), pos in zip(chunk, firsts) for t in ts[:len(pos)]], device=device)
            loss = nn.functional.cross_entropy(logits, gold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        dev = entity_f1([t for _, t in data["dev"]], _predict_finetuned(model, tok, data["dev"], tags, device))
        curve.append({"epoch": epoch + 1, "dev_f1": dev, "seconds": time.time() - start})
        log(f"    epoch {epoch + 1}: dev F1 {dev:.2f}  {time.time() - start:.0f}s")
    test = entity_f1([t for _, t in data["test"]], _predict_finetuned(model, tok, data["test"], tags, device))
    return {"lr": lr, "dev_f1": curve[-1]["dev_f1"], "test_f1": test, "curve": curve, "seconds": time.time() - start}


# ---------------------------------------------------------------- feature-based

@torch.no_grad()
def extract(data: dict, *, name: str, device: str, out: Path, log=print) -> dict:
    """Frozen BERT: all 13 hidden states (embeddings + 12 layers) at each word's first piece, float16 on disk."""
    tok = AutoTokenizer.from_pretrained(name)
    model = BertModel.from_pretrained(name, add_pooling_layer=False).to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    feats = {}
    for split, sents in data.items():
        path = out / f"{split}.npy"
        lengths = [len(w) for w, _ in sents]
        if not path.exists():
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(sum(lengths), 13, 768))
            at = 0
            for i in range(0, len(sents), 64):
                words = [w for w, _ in sents[i:i + 64]]
                enc, firsts = encode_words(tok, words)
                hs = torch.stack(model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
                                 .hidden_states, dim=2).cpu()             # (B, T, 13, 768)
                for b, (pos, w) in enumerate(zip(firsts, words)):
                    x = hs[b, pos]
                    if len(pos) < len(w):                                 # truncated: pad with zeros
                        x = torch.cat([x, torch.zeros(len(w) - len(pos), 13, 768)])
                    arr[at:at + len(w)] = x.half().numpy()
                    at += len(w)
            arr.flush()
            log(f"    extracted {split}: {sum(lengths):,} words")
        feats[split] = (np.load(path, mmap_mode="r"), np.cumsum([0] + lengths))
    return feats


# Table 7's feature-based rows: which of the 13 hidden states (0 = embeddings) and how to combine them
FEATURES = {
    "embeddings": ([0], "one"),
    "second_to_last": ([11], "one"),
    "last": ([12], "one"),
    "weighted_sum_last_four": ([9, 10, 11, 12], "weighted"),
    "concat_last_four": ([9, 10, 11, 12], "concat"),
    "weighted_sum_all_12": (list(range(1, 13)), "weighted"),
}


class FeatureTagger(nn.Module):
    def __init__(self, layers: list[int], mode: str, n_tags: int) -> None:
        super().__init__()
        self.layers, self.mode = layers, mode
        # "weighted sum": a learned softmax-normalised weight per layer (as in ELMo's scalar mix)
        self.mix = nn.Parameter(torch.zeros(len(layers))) if mode == "weighted" else None
        dim = 768 * len(layers) if mode == "concat" else 768
        self.rnn = nn.LSTM(dim, 768, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.out = nn.Linear(2 * 768, n_tags)

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # x: (B, T, len(layers), 768)
        if self.mode == "weighted":
            x = (x * torch.softmax(self.mix, 0)[None, None, :, None]).sum(2)
        else:
            x = x.flatten(2)
        return self.out(self.rnn(x)[0])


def _batch(feats, bounds, idx, layers, device):
    xs = [torch.from_numpy(np.asarray(feats[bounds[i]:bounds[i + 1], layers], dtype=np.float32)) for i in idx]
    return nn.utils.rnn.pad_sequence(xs, batch_first=True).to(device), [len(x) for x in xs]


def feature_based(data: dict, feats: dict, variant: str, *, lr: float, epochs: int, batch: int, device: str,
                  seed: int, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tags = tag_set(data)
    index = {t: i for i, t in enumerate(tags)}
    layers, mode = FEATURES[variant]
    model = FeatureTagger(layers, mode, len(tags)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    (ftrain, btrain) = feats["train"]

    @torch.no_grad()
    def score(split):
        model.eval()
        f, bnd = feats[split]
        preds = []
        for i in range(0, len(data[split]), 128):
            idx = list(range(i, min(i + 128, len(data[split]))))
            x, lens = _batch(f, bnd, idx, layers, device)
            best = model(x).argmax(-1).cpu()
            preds += [[tags[int(t)] for t in best[k, :n]] for k, n in enumerate(lens)]
        model.train()
        return entity_f1([t for _, t in data[split]], preds)

    start, best, curve = time.time(), None, []
    for epoch in range(epochs):
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x, lens = _batch(ftrain, btrain, idx, layers, device)
            gold = [torch.tensor([index[t] for t in data["train"][j][1]]) for j in idx]
            y = nn.utils.rnn.pad_sequence(gold, batch_first=True, padding_value=-100).to(device)
            loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad()
        dev = score("dev")
        curve.append({"epoch": epoch + 1, "dev_f1": dev, "seconds": time.time() - start})
        log(f"    {variant} epoch {epoch + 1}: dev F1 {dev:.2f}  {time.time() - start:.0f}s")
        if best is None or dev > best["dev_f1"]:
            best = {"epoch": epoch + 1, "dev_f1": dev, "test_f1": score("test")}
    mix = torch.softmax(model.mix, 0).tolist() if model.mix is not None else None
    return {"variant": variant, "layers": layers, "mode": mode, **best, "mix": mix, "curve": curve,
            "seconds": time.time() - start}
