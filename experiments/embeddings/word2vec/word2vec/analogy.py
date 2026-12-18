from __future__ import annotations

import torch

from word2vec.data import SEMANTIC


def evaluate(vectors: torch.Tensor, vocab, sections: dict, restrict: int | None = None) -> dict:
    """Analogy accuracy with the papers' rule: x = vec(b) - vec(a) + vec(c), answer = the nearest word by
    cosine, the three question words excluded; exact match only. With restrict=30000, only questions
    whose four words are all among the 30k most frequent are asked, and only those words are searched
    (2013a, Table 2). Without it, questions with an out-of-vocabulary word count as wrong, so the
    accuracy is over the full test set, as in 2013a's Tables 3-6."""
    n = restrict or len(vocab)
    e = torch.nn.functional.normalize(vectors[:n], dim=1)
    index = {w: i for i, w in enumerate(vocab.words[:n])}
    out = {"semantic": [0, 0], "syntactic": [0, 0]}
    for name, qs in sections.items():
        kind = "semantic" if name in SEMANTIC else "syntactic"
        known = [q for q in qs if all(w in index for w in q)]
        out[kind][1] += len(known) if restrict else len(qs)
        for lo in range(0, len(known), 2048):
            batch = known[lo:lo + 2048]
            a, b, c, d = (torch.tensor([index[q[j]] for q in batch]) for j in range(4))
            sims = (e[b] - e[a] + e[c]) @ e.T
            rows = torch.arange(len(batch))
            for excl in (a, b, c):
                sims[rows, excl] = -1e9
            out[kind][0] += int((sims.argmax(1) == d).sum())
    res = {k: 100 * c / t for k, (c, t) in out.items()}
    res["total"] = 100 * (out["semantic"][0] + out["syntactic"][0]) / (out["semantic"][1] + out["syntactic"][1])
    res["questions"] = out["semantic"][1] + out["syntactic"][1]
    return res
