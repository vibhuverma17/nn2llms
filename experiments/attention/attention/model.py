"""RNNencdec and RNNsearch exactly as in Appendix A.

Both use Cho et al.'s gated units:  z, r = sigmoid(W x + U s [+ C c]);
s_new = (1 - z) * s + z * tanh(W x + U (r * s) [+ C c]).

RNNsearch: a bidirectional encoder gives annotations h_j = [fwd_j; bwd_j]. At decoder step i,
    e_ij = v_a . tanh(W_a s_{i-1} + U_a h_j),  a_ij = softmax_j(e_ij),  c_i = sum_j a_ij h_j
RNNencdec: c = tanh(V h_T) from the last encoder state, the same c at every step.
Both decoders predict y_i from a single maxout layer over U_o s_{i-1} + V_o E y_{i-1} + C_o c_i.
Initialization (B.1): recurrent matrices orthogonal; W_a, U_a ~ N(0, 0.001^2); v_a and biases 0;
every other matrix ~ N(0, 0.01^2).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from attention.config import Config


class GatedUnit(nn.Module):
    """One step of Cho et al.'s gated recurrent unit, with an optional extra input c."""

    def __init__(self, n_in: int, n: int, n_ctx: int = 0) -> None:
        super().__init__()
        self.W = nn.Linear(n_in, 3 * n)
        self.U_zr = nn.Linear(n, 2 * n, bias=False)
        self.U = nn.Linear(n, n, bias=False)
        self.C = nn.Linear(n_ctx, 3 * n, bias=False) if n_ctx else None
        for m in (self.U_zr, self.U):
            for block in m.weight.split(n, dim=0):
                nn.init.orthogonal_(block)

    def forward(self, x_proj: torch.Tensor, s: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        """x_proj = self.W(x), precomputed for the whole sequence when possible."""
        if self.C is not None:
            x_proj = x_proj + self.C(c)
        w_z, w_r, w_h = x_proj.chunk(3, dim=-1)
        u_z, u_r = self.U_zr(s).chunk(2, dim=-1)
        z, r = torch.sigmoid(w_z + u_z), torch.sigmoid(w_r + u_r)
        return (1 - z) * s + z * torch.tanh(w_h + self.U(r * s))


def run_rnn(unit: GatedUnit, x: torch.Tensor, mask: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """x: (time, batch, dim); padded steps keep the previous state. Returns states (time, batch, n)."""
    proj = unit.W(x)
    s = x.new_zeros(x.shape[1], unit.U.weight.shape[0])
    states = [None] * x.shape[0]
    steps = range(x.shape[0] - 1, -1, -1) if reverse else range(x.shape[0])
    for t in steps:
        s_new = unit(proj[t], s)
        s = torch.where(mask[t, :, None], s_new, s)
        states[t] = s
    return torch.stack(states)


class Seq2Seq(nn.Module):
    def __init__(self, cfg: Config, n_src: int, n_tgt: int) -> None:
        super().__init__()
        n, m, l, self.attend = cfg.hidden, cfg.embed, cfg.maxout, cfg.model == "search"
        ctx = 2 * n if self.attend else n
        self.src_embed, self.tgt_embed = nn.Embedding(n_src, m), nn.Embedding(n_tgt, m)
        self.fwd = GatedUnit(m, n)
        self.bwd = GatedUnit(m, n) if self.attend else None
        if self.attend:
            self.W_a, self.U_a = nn.Linear(n, cfg.align, bias=False), nn.Linear(2 * n, cfg.align)
            self.v_a = nn.Linear(cfg.align, 1, bias=False)
            self.W_s = nn.Linear(n, n)                     # s_0 = tanh(W_s bwd_1)
        else:
            self.V = nn.Linear(n, n)                       # c = tanh(V h_T)
            self.W_s = nn.Linear(n, n)                     # s_0 = tanh(W_s c)
        self.dec = GatedUnit(m, n, ctx)
        self.U_o, self.V_o, self.C_o = nn.Linear(n, 2 * l), nn.Linear(m, 2 * l, bias=False), nn.Linear(ctx, 2 * l, bias=False)
        self.W_o = nn.Linear(l, n_tgt)
        self._init()

    def _init(self) -> None:
        recurrent = {id(p) for u in (self.fwd, self.bwd, self.dec) if u is not None for p in (u.U.weight, u.U_zr.weight)}
        small = {id(self.W_a.weight), id(self.U_a.weight)} if self.attend else set()
        for p in self.parameters():
            if id(p) in recurrent:
                continue
            if p.dim() == 1 or (self.attend and p is self.v_a.weight):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, 0.0, 0.001 if id(p) in small else 0.01)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor):
        x = self.src_embed(src)
        fwd = run_rnn(self.fwd, x, src_mask)
        if self.attend:
            bwd = run_rnn(self.bwd, x, src_mask, reverse=True)
            h = torch.cat([fwd, bwd], dim=-1)
            return h, torch.tanh(self.W_s(bwd[0])), self.U_a(h)
        last = fwd[src_mask.sum(0) - 1, torch.arange(src.shape[1])]
        c = torch.tanh(self.V(last))
        return c, torch.tanh(self.W_s(c)), None

    def context(self, enc, keys, s: torch.Tensor, src_mask: torch.Tensor):
        """Returns (c_i, attention weights) for decoder state s = s_{i-1}."""
        if not self.attend:
            return enc, None
        e = self.v_a(torch.tanh(keys + self.W_a(s)[None])).squeeze(-1)    # (src_len, batch)
        a = torch.softmax(e.masked_fill(~src_mask, float("-inf")), dim=0)
        return (a[..., None] * enc).sum(0), a

    def step(self, y_prev: torch.Tensor, s: torch.Tensor, enc, keys, src_mask):
        """One decoder step: logits for y_i, the new state s_i and the attention weights."""
        e_y = self.tgt_embed(y_prev)
        c, a = self.context(enc, keys, s, src_mask)
        t = self.U_o(s) + self.V_o(e_y) + self.C_o(c)
        t = t.view(*t.shape[:-1], -1, 2).max(dim=-1).values          # maxout over pairs
        logits = self.W_o(t)
        s_new = self.dec(self.dec.W(e_y), s, c)
        return logits, s_new, a

    def forward(self, src, src_mask, tgt, tgt_mask, bos: int) -> torch.Tensor:
        """Teacher-forced mean negative log-likelihood per target word."""
        enc, s, keys = self.encode(src, src_mask)
        y_prev = torch.full_like(tgt[0], bos)
        loss = 0.0
        for i in range(tgt.shape[0]):
            logits, s, _ = self.step(y_prev, s, enc, keys, src_mask)
            loss = loss + (F.cross_entropy(logits, tgt[i], reduction="none") * tgt_mask[i]).sum()
            y_prev = tgt[i]
        return loss / tgt_mask.sum()
