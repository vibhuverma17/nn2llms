"""Training as in Sec. 4: RMSProp, weight noise (std 0.075), gradient norm clipped to 1, learning
rate chosen from 10 log-uniform candidates exp(U(-12, -6)) by validation NLL, early stopping."""

from __future__ import annotations

import math
import random
import time

import torch
import torch.nn.functional as F

from gru.model import MusicRNN


def nll_per_step(model: MusicRNN, seqs: list[torch.Tensor]) -> float:
    """Average negative log-likelihood per time step (sum over the 88 notes), as in Table 2."""
    total, steps = 0.0, 0
    with torch.no_grad():
        for roll in seqs:
            logits = model(roll[:, None])[:, 0]
            total += F.binary_cross_entropy_with_logits(logits, roll, reduction="sum").item()
            steps += roll.shape[0]
    return total / steps


def train(kind: str, data: dict, lr: float, seed: int, max_epochs: int, patience: int,
          weight_noise: float = 0.075, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = MusicRNN(kind)
    opt = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.9)
    weights = [p for name, p in model.named_parameters() if p.dim() > 1]
    best, best_state, bad, curve, start = math.inf, None, 0, [], time.perf_counter()
    for epoch in range(max_epochs):
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        for i in order:
            roll = data["train"][i]
            clean = [w.detach().clone() for w in weights]
            with torch.no_grad():
                for w in weights:
                    w.add_(torch.randn_like(w) * weight_noise)
            logits = model(roll[:, None])[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, roll, reduction="sum") / roll.shape[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for w, c in zip(weights, clean):
                    w.copy_(c)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        valid = nll_per_step(model, data["valid"])
        curve.append({"epoch": epoch + 1, "valid": valid, "seconds": time.perf_counter() - start})
        if valid < best:
            best, bad = valid, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    result = {"kind": kind, "lr": lr, "epochs": len(curve), "valid": best,
              "train": nll_per_step(model, data["train"]), "test": nll_per_step(model, data["test"]),
              "params": sum(p.numel() for p in model.parameters()), "curve": curve}
    log(f"  {kind:5s} lr {lr:.2e}: valid {best:.3f}  train {result['train']:.3f}  test {result['test']:.3f}"
        f"  ({len(curve)} epochs)")
    return result


def lr_candidates(n: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [math.exp(rng.uniform(-12, -6)) for _ in range(n)]
