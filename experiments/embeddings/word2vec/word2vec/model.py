"""Skip-gram and CBOW with negative sampling, trained with the papers' plain SGD update.

The gradients are written out by hand, as in the original word2vec.c, rather than taken by autograd:
for an input vector h and an output vector u with label y (1 for the true word, 0 for a noise word),
the log-sigmoid loss gives g = (y - σ(h·u)) · lr, and the updates are u += g·h and h += g·u. A batch of
pairs is applied at once (all pairs read the same old vectors), which is the batched form of the
lock-free parallel SGD the original code runs.
"""

from __future__ import annotations

import numpy as np
import torch


class Word2Vec:
    def __init__(self, vocab_size: int, dim: int, counts: np.ndarray, device: str, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        # word2vec.c: input vectors uniform in [-0.5/dim, 0.5/dim], output vectors zero
        self.w_in = ((torch.rand(vocab_size, dim, generator=g) - 0.5) / dim).to(device)
        self.w_out = torch.zeros(vocab_size, dim, device=device)
        self.device = device
        # noise distribution: unigram counts to the power 3/4 (Mikolov et al. 2013b, Sec. 2.2)
        p = counts.astype(np.float64) ** 0.75
        self.noise = torch.tensor(p / p.sum(), dtype=torch.float32, device=device)

    def negatives(self, n: int, k: int) -> torch.Tensor:
        return torch.multinomial(self.noise, n * k, replacement=True).view(n, k)

    def _update_out(self, h: torch.Tensor, targets: torch.Tensor, k: int, lr: float) -> torch.Tensor:
        """One positive target and k noise words per row of h. Updates w_out, returns the gradient for h."""
        n = h.shape[0]
        outs = torch.cat([targets[:, None], self.negatives(n, k)], dim=1)          # (n, 1+k)
        u = self.w_out[outs]                                                      # (n, 1+k, d)
        labels = torch.zeros(n, 1 + k, device=self.device)
        labels[:, 0] = 1
        g = (labels - torch.sigmoid(torch.einsum("nd,nkd->nk", h, u))) * lr       # (n, 1+k)
        grad_h = torch.einsum("nk,nkd->nd", g, u)
        self.w_out.index_add_(0, outs.reshape(-1), (g[:, :, None] * h[:, None, :]).reshape(-1, h.shape[1]))
        return grad_h

    def step_skipgram(self, centers: torch.Tensor, contexts: torch.Tensor, k: int, lr: float) -> None:
        """Skip-gram: the centre word's input vector predicts each context word (2013b, Eq. 4).
        word2vec.c trains on the pair the other way round (the context word's input vector predicts the
        centre), which is the same set of pairs; we follow the code."""
        h = self.w_in[contexts]
        grad_h = self._update_out(h, centers, k, lr)
        self.w_in.index_add_(0, contexts, grad_h)

    def step_cbow(self, context: torch.Tensor, mask: torch.Tensor, targets: torch.Tensor, k: int, lr: float) -> None:
        """CBOW: the mean of the context words' input vectors predicts the centre word (2013a, Sec. 3.1).
        As in word2vec.c, every context word then receives the full gradient of the mean."""
        m = mask.float()
        h = (self.w_in[context] * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
        grad_h = self._update_out(h, targets, k, lr)
        rows = context[mask]
        per_row = grad_h[:, None, :].expand(-1, context.shape[1], -1)[mask]
        self.w_in.index_add_(0, rows, per_row)

    def vectors(self) -> torch.Tensor:
        return self.w_in.detach().cpu()
