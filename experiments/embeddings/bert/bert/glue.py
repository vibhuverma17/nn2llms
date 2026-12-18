"""Fine-tuning BERT on a GLUE task (Devlin et al. 2018, Sec. 4.1): one linear layer on the final hidden
vector of [CLS], and every BERT weight trained with it."""

from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch import nn
from contextlib import nullcontext

from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup

from bert.data import GLUE
from bert.metrics import MAIN, glue_score


class Classifier(nn.Module):
    def __init__(self, name: str, n_labels: int, pretrained: bool = True) -> None:
        super().__init__()
        self.bert = BertModel.from_pretrained(name) if pretrained else BertModel(BertConfig.from_pretrained(name))
        self.drop = nn.Dropout(0.1)
        # C, the [CLS] vector after BERT's pooler (dense + tanh, pre-trained on next-sentence prediction),
        # as in the released run_classifier.py; the only new weights are this layer: K x H
        self.out = nn.Linear(self.bert.config.hidden_size, n_labels)

    def forward(self, **enc) -> torch.Tensor:
        return self.out(self.drop(self.bert(**enc).pooler_output))


def batches(rows, tok, size: int, shuffle: bool, rng: random.Random, max_len: int = 128):
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i:i + size]]
        a = [r[0] for r in chunk]
        b = [r[1] for r in chunk] if chunk[0][1] is not None else None
        enc = tok(a, b, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        yield enc, torch.tensor([r[2] for r in chunk])


@torch.no_grad()
def predict(model, rows, tok, task: str, device: str) -> np.ndarray:
    model.eval()
    out = []
    for enc, _ in batches(rows, tok, 128, False, random.Random(0)):
        with amp(device):
            logits = model(**{k: v.to(device) for k, v in enc.items()}).float().cpu()
        out.append(logits[:, 0] if task == "stsb" else logits.argmax(1).float())
    model.train()
    return torch.cat(out).numpy()


def amp(device: str):
    """bfloat16 mixed precision on GPUs (about 30% faster here); weights and optimizer stay float32."""
    return torch.autocast(device, dtype=torch.bfloat16) if device in ("mps", "cuda") else nullcontext()


def finetune(task: str, data: dict, *, name: str, lr: float, epochs: int, batch: int, device: str,
             seed: int, pretrained: bool = True, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    n_labels = GLUE[task][2]
    tok = AutoTokenizer.from_pretrained(name)
    model = Classifier(name, n_labels, pretrained).to(device)
    steps = epochs * ((len(data["train"]) + batch - 1) // batch)
    # Adam with weight decay 0.01, warm-up over the first 10% of steps then linear decay (Appendix A.2)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = nn.MSELoss() if n_labels == 1 else nn.CrossEntropyLoss()
    gold = np.array([r[2] for r in data["dev"]])
    start, curve = time.time(), []
    for epoch in range(epochs):
        for enc, y in batches(data["train"], tok, batch, True, rng):
            with amp(device):
                logits = model(**{k: v.to(device) for k, v in enc.items()}).float()
            y = y.to(device)
            loss = loss_fn(logits[:, 0], y) if n_labels == 1 else loss_fn(logits, y.long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        score = glue_score(task, gold, predict(model, data["dev"], tok, task, device))
        curve.append({"epoch": epoch + 1, **score, "seconds": time.time() - start})
        log(f"    epoch {epoch + 1}: {score}  {time.time() - start:.0f}s")
    return {"task": task, "lr": lr, "pretrained": pretrained, "dev": curve[-1], "main": curve[-1][MAIN[task]],
            "curve": curve, "seconds": time.time() - start}
