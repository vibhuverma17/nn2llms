from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def glue_score(task: str, gold: np.ndarray, pred: np.ndarray) -> dict:
    if task == "stsb":
        return {"spearman": 100 * spearmanr(gold, pred).statistic, "pearson": 100 * pearsonr(gold, pred).statistic}
    acc = 100 * float((gold == pred).mean())
    if task == "mrpc":
        tp = float(((pred == 1) & (gold == 1)).sum())
        p, r = tp / max((pred == 1).sum(), 1), tp / max((gold == 1).sum(), 1)
        return {"f1": 100 * 2 * p * r / max(p + r, 1e-12), "accuracy": acc}
    if task == "cola":
        tp, tn = ((pred == 1) & (gold == 1)).sum(), ((pred == 0) & (gold == 0)).sum()
        fp, fn = ((pred == 1) & (gold == 0)).sum(), ((pred == 0) & (gold == 1)).sum()
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        return {"mcc": 100 * float(tp * tn - fp * fn) / den if den else 0.0, "accuracy": acc}
    return {"accuracy": acc}


# the metric each task is ranked by (as in the paper's Table 1)
MAIN = {"rte": "accuracy", "mrpc": "f1", "stsb": "spearman", "cola": "mcc", "sst2": "accuracy"}


def chunks(tags: list[str]) -> set[tuple[int, int, str]]:
    spans, start, kind = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        boundary = t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != kind)
        if boundary and start is not None:
            spans.add((start, i, kind))
            start, kind = None, None
        if t != "O" and (t.startswith("B-") or start is None):
            start, kind = i, t[2:]
    return spans


def entity_f1(gold: list[list[str]], pred: list[list[str]]) -> float:
    """Entity-level F1 as conlleval computes it: an entity counts only if its span and type are right."""
    tp = n_gold = n_pred = 0
    for g, p in zip(gold, pred):
        gs, ps = chunks(g), chunks(p)
        tp, n_gold, n_pred = tp + len(gs & ps), n_gold + len(gs), n_pred + len(ps)
    precision, recall = tp / max(n_pred, 1), tp / max(n_gold, 1)
    return 100 * 2 * precision * recall / max(precision + recall, 1e-12)
