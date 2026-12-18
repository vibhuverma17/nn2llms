from __future__ import annotations

import random
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from transformers import get_linear_schedule_with_warmup

from sbert.model import SentenceEncoder, SoftmaxHead


def sts_spearman(model, pairs) -> float:
    """Cosine similarity of the two sentence embeddings against the gold score, Spearman's ρ × 100 (Sec. 4)."""
    a = model.encode([p[0] for p in pairs])
    b = model.encode([p[1] for p in pairs])
    cos = nn.functional.cosine_similarity(a, b).numpy()
    return 100 * spearmanr(cos, np.array([p[2] for p in pairs])).statistic


def _optimizer(params, lr: float, steps: int):
    # Adam with learning rate 2e-5 and a linear warm-up over 10% of the training data (Sec. 3.1)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    return opt, get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)


def train_nli(model: SentenceEncoder, pairs, *, batch: int = 16, lr: float = 2e-5, seed: int = 0,
              dev=None, eval_every: int = 5000, log=print) -> dict:
    """One epoch over SNLI + MultiNLI with the 3-way softmax classifier, batch size 16 (Sec. 3.1)."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    head = SoftmaxHead(model.bert.config.hidden_size).to(device)
    steps = (len(pairs) + batch - 1) // batch
    opt, sched = _optimizer(list(model.parameters()) + list(head.parameters()), lr, steps)
    start, curve = time.time(), []
    for step, i in enumerate(range(0, len(pairs), batch), 1):
        chunk = pairs[i:i + batch]
        u, v = model([c[0] for c in chunk]), model([c[1] for c in chunk])
        loss = nn.functional.cross_entropy(head(u, v), torch.tensor([c[2] for c in chunk], device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        if dev is not None and (step % eval_every == 0 or step == steps):
            s = sts_spearman(model, dev)
            curve.append({"step": step, "pairs": min(i + batch, len(pairs)), "stsb_dev": s, "seconds": time.time() - start})
            log(f"    step {step:,}/{steps:,}  loss {loss.item():.3f}  STSb dev {s:.2f}  {time.time() - start:.0f}s")
    return {"steps": steps, "pairs": len(pairs), "curve": curve, "seconds": time.time() - start}


def train_sts(model: SentenceEncoder, pairs, *, epochs: int = 4, batch: int = 16, lr: float = 2e-5, seed: int = 0,
              dev=None, log=print) -> dict:
    """Regression objective (Sec. 3): cosine(u, v) is trained to match the gold score, rescaled to 0-1, with
    mean-squared error. STSb training set, 4 epochs (Table 2)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    steps = epochs * ((len(pairs) + batch - 1) // batch)
    opt, sched = _optimizer(model.parameters(), lr, steps)
    start, curve = time.time(), []
    for epoch in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            chunk = [pairs[j] for j in order[i:i + batch]]
            u, v = model([c[0] for c in chunk]), model([c[1] for c in chunk])
            gold = torch.tensor([c[2] / 5 for c in chunk], device=u.device)
            loss = nn.functional.mse_loss(nn.functional.cosine_similarity(u, v), gold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if dev is not None:
            s = sts_spearman(model, dev)
            curve.append({"epoch": epoch + 1, "stsb_dev": s, "seconds": time.time() - start})
            log(f"    epoch {epoch + 1}: STSb dev {s:.2f}  {time.time() - start:.0f}s")
    return {"epochs": epochs, "curve": curve, "seconds": time.time() - start}
