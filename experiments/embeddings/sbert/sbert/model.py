"""SBERT (Reimers & Gurevych 2019, Sec. 3): one BERT encodes each sentence on its own; the sentence
embedding is the mean of its token vectors (MEAN pooling, the default). The two sentences of a pair go
through the same network with the same weights ("siamese")."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from transformers import AutoTokenizer, BertModel


def amp(device: str):
    """bfloat16 mixed precision on GPUs; weights and optimizer stay float32."""
    return torch.autocast(device, dtype=torch.bfloat16) if device in ("mps", "cuda") else nullcontext()


class SentenceEncoder(nn.Module):
    def __init__(self, name: str = "bert-base-uncased", pooling: str = "mean") -> None:
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.bert = BertModel.from_pretrained(name, add_pooling_layer=False)
        self.pooling = pooling

    def forward(self, sentences: list[str], max_len: int = 128) -> torch.Tensor:
        dev = next(self.parameters()).device
        enc = {k: v.to(dev) for k, v in self.tok(sentences, truncation=True, max_length=max_len, padding=True,
                                                   return_tensors="pt").items()}
        with amp(dev.type):
            h = self.bert(**enc).last_hidden_state.float()
        if self.pooling == "cls":
            return h[:, 0]
        m = enc["attention_mask"].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)

    @torch.no_grad()
    def encode(self, sentences: list[str], batch: int = 128) -> torch.Tensor:
        was = self.training
        self.eval()
        out = torch.cat([self(sentences[i:i + batch]).cpu() for i in range(0, len(sentences), batch)])
        self.train(was)
        return out


class SoftmaxHead(nn.Module):
    """Classification objective (Sec. 3, Eq. 1): softmax(W_t (u, v, |u - v|)), W_t of size 3n x k."""

    def __init__(self, dim: int = 768, k: int = 3) -> None:
        super().__init__()
        self.w = nn.Linear(3 * dim, k)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.w(torch.cat([u, v, (u - v).abs()], dim=1))
