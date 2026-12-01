"""The Transformer of Sec. 3, exactly as described.

- Scaled dot-product attention: softmax(Q K^T / sqrt(d_k)) V, with h heads of size d_k / d_v.
- Each sub-layer is wrapped as LayerNorm(x + Dropout(Sublayer(x))) (post-norm, as in the paper).
- Position-wise FFN: max(0, x W1 + b1) W2 + b2.
- Sinusoidal positional encodings (or learned ones, Table 3 row E), added to the embeddings,
  followed by dropout.
- One weight matrix shared by the source embedding, the target embedding and the pre-softmax
  projection; embeddings are multiplied by sqrt(d_model) (Sec. 3.4).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from transformer.config import Config


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.h, self.dk, self.dv = cfg.heads, cfg.head_k, cfg.head_v
        self.q = nn.Linear(cfg.d_model, self.h * self.dk)
        self.k = nn.Linear(cfg.d_model, self.h * self.dk)
        self.v = nn.Linear(cfg.d_model, self.h * self.dv)
        self.o = nn.Linear(self.h * self.dv, cfg.d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, Tq, d), memory: (B, Tk, d), mask: broadcastable to (B, 1, Tq, Tk), True = may attend."""
        B, Tq, _ = x.shape
        Tk = memory.shape[1]
        q = self.q(x).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.k(memory).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.v(memory).view(B, Tk, self.h, self.dv).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        attn = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Tq, self.h * self.dv)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.w1, self.w2 = nn.Linear(cfg.d_model, cfg.d_ff), nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.attn, self.ff = MultiHeadAttention(cfg), FeedForward(cfg)
        self.n1, self.n2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, src_mask):
        x = self.n1(x + self.drop(self.attn(x, x, src_mask)))
        return self.n2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.self_attn, self.cross_attn, self.ff = MultiHeadAttention(cfg), MultiHeadAttention(cfg), FeedForward(cfg)
        self.n1, self.n2, self.n3 = (nn.LayerNorm(cfg.d_model) for _ in range(3))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.n1(y + self.drop(self.self_attn(y, y, tgt_mask)))
        y = self.n2(y + self.drop(self.cross_attn(y, memory, src_mask)))
        return self.n3(y + self.drop(self.ff(y)))


def sinusoids(length: int, d: int) -> torch.Tensor:
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    pos = torch.arange(length).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Transformer(nn.Module):
    def __init__(self, cfg: Config, vocab: int, pad: int, max_positions: int = 1024) -> None:
        super().__init__()
        self.cfg, self.pad = cfg, pad
        self.embed = nn.Embedding(vocab, cfg.d_model, padding_idx=pad)
        nn.init.normal_(self.embed.weight, 0.0, cfg.d_model ** -0.5)
        if cfg.learned_positions:
            self.positions = nn.Embedding(max_positions, cfg.d_model)
        else:
            self.register_buffer("pe", sinusoids(max_positions, cfg.d_model), persistent=False)
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.layers))
        self.drop = nn.Dropout(cfg.dropout)
        for name, p in self.named_parameters():
            if p.dim() > 1 and not name.startswith(("embed", "positions")):
                nn.init.xavier_uniform_(p)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) * math.sqrt(self.cfg.d_model)
        pos = (self.positions.weight if self.cfg.learned_positions else self.pe)[: ids.shape[1]]
        return self.drop(x + pos)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask = (src != self.pad)[:, None, None, :]
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        """Logits over the shared vocabulary for every target position."""
        T = tgt_in.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt_in.device).tril()
        tgt_mask = causal[None, None] & (tgt_in != self.pad)[:, None, None, :]
        y = self._embed(tgt_in)
        for layer in self.decoder:
            y = layer(y, memory, tgt_mask, src_mask)
        return y @ self.embed.weight.T

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)
