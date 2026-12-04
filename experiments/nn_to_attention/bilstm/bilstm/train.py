"""Training and chunk-level F1 (Sec. 4.3): SGD with learning rate 0.1, one sentence per update,
up to 10 epochs, keeping the epoch with the best validation F1. The gradient norm is clipped at 5,
which the paper does not mention; it keeps plain SGD at 0.1 stable on whole-sentence losses."""

from __future__ import annotations

import random
import time

import torch

from bilstm.data import Sentence, normalize
from bilstm.model import Tagger


def chunks(tags: list[str]) -> set[tuple[int, int, str]]:
    """(start, end, type) spans from BIO tags, following conlleval: I-X after O or another type starts a chunk."""
    spans, start, kind = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        boundary = t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != kind)
        if boundary and start is not None:
            spans.add((start, i, kind))
            start, kind = None, None
        if t != "O" and (t.startswith("B-") or start is None):
            start, kind = i, t[2:]
    return spans


def f1(gold: list[list[str]], pred: list[list[str]]) -> float:
    tp = n_gold = n_pred = 0
    for g, p in zip(gold, pred):
        gs, ps = chunks(g), chunks(p)
        tp, n_gold, n_pred = tp + len(gs & ps), n_gold + len(gs), n_pred + len(ps)
    precision, recall = tp / max(n_pred, 1), tp / max(n_gold, 1)
    return 100 * 2 * precision * recall / max(precision + recall, 1e-12)


class Vocab:
    def __init__(self, words: list[str]) -> None:
        self.index = {w: i for i, w in enumerate(words)}
        self.unk = self.index.get("UNKNOWN", 0)

    def encode(self, sentence: list[str]) -> torch.Tensor:
        return torch.tensor([self.index.get(normalize(w), self.unk) for w in sentence])


def evaluate(model: Tagger, vocab: Vocab, tags: list[str], data: list[Sentence]) -> float:
    model.eval()
    pred = [[tags[i] for i in model.predict(vocab.encode(w))] for w, _ in data]
    model.train()
    return f1([t for _, t in data], pred)


def train(kind: str, data: dict, vocab: Vocab, embeddings: torch.Tensor, seed: int, epochs: int = 10,
          lr: float = 0.1, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tags = sorted({t for _, ts in data["train"] for t in ts})
    tag_index = {t: i for i, t in enumerate(tags)}
    model = Tagger(kind, embeddings.clone(), len(tags))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    best, best_state, curve, start = -1.0, None, [], time.perf_counter()
    order = list(range(len(data["train"])))
    for epoch in range(epochs):
        rng.shuffle(order)
        for i in order:
            words, ts = data["train"][i]
            loss = model.loss(vocab.encode(words), torch.tensor([tag_index[t] for t in ts]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        valid = evaluate(model, vocab, tags, data["valid"])
        curve.append({"epoch": epoch + 1, "valid_f1": valid, "seconds": time.perf_counter() - start})
        log(f"    {kind} epoch {epoch + 1}: valid F1 {valid:.2f}")
        if valid > best:
            best, best_state = valid, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"kind": kind, "valid_f1": best, "test_f1": evaluate(model, vocab, tags, data["test"]), "curve": curve}
