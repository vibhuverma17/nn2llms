"""The five taggers of Sec. 2-3: LSTM, BI-LSTM, CRF, LSTM-CRF and BI-LSTM-CRF.

All read 50-d word embeddings (Senna or random). The LSTM variants add a 300-unit LSTM (per
direction); the CRF variants replace the per-word softmax with a linear-chain CRF, which scores
whole tag sequences with learned tag-to-tag transitions and is decoded with Viterbi.
"""

from __future__ import annotations

import torch
from torch import nn

KINDS = ["lstm", "bilstm", "crf", "lstm-crf", "bilstm-crf"]


class CRF(nn.Module):
    def __init__(self, n_tags: int) -> None:
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))   # trans[i, j]: score of tag i -> tag j
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def nll(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        """emissions: (time, tags) for one sentence; returns -log p(tags | sentence)."""
        gold = self.start[tags[0]] + emissions[0, tags[0]] + self.end[tags[-1]]
        gold = gold + (self.trans[tags[:-1], tags[1:]] + emissions[torch.arange(1, len(tags)), tags[1:]]).sum()
        alpha = self.start + emissions[0]
        for t in range(1, emissions.shape[0]):
            alpha = torch.logsumexp(alpha[:, None] + self.trans, dim=0) + emissions[t]
        return torch.logsumexp(alpha + self.end, dim=0) - gold

    def decode(self, emissions: torch.Tensor) -> list[int]:
        score, back = self.start + emissions[0], []
        for t in range(1, emissions.shape[0]):
            best, idx = (score[:, None] + self.trans).max(dim=0)
            score = best + emissions[t]
            back.append(idx)
        path = [int((score + self.end).argmax())]
        for idx in reversed(back):
            path.append(int(idx[path[-1]]))
        return path[::-1]


class Tagger(nn.Module):
    def __init__(self, kind: str, embeddings: torch.Tensor, n_tags: int, hidden: int = 300) -> None:
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding.from_pretrained(embeddings, freeze=False)
        dim = embeddings.shape[1]
        if kind == "crf":
            self.rnn, feat = None, dim
        else:
            self.rnn = nn.LSTM(dim, hidden, bidirectional=kind.startswith("bi"))
            feat = hidden * (2 if kind.startswith("bi") else 1)
        self.emit = nn.Linear(feat, n_tags)
        self.crf = CRF(n_tags) if kind.endswith("crf") else None

    def emissions(self, words: torch.Tensor) -> torch.Tensor:
        x = self.embed(words)
        if self.rnn is not None:
            x, _ = self.rnn(x[:, None])
            x = x[:, 0]
        return self.emit(x)

    def loss(self, words: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        e = self.emissions(words)
        if self.crf is not None:
            return self.crf.nll(e, tags)
        return nn.functional.cross_entropy(e, tags, reduction="sum")

    @torch.no_grad()
    def predict(self, words: torch.Tensor) -> list[int]:
        e = self.emissions(words)
        return self.crf.decode(e) if self.crf is not None else e.argmax(dim=1).tolist()
