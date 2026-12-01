"""Elman's simple recurrent network (Fig. 2 of the paper).

Input and context units feed logistic hidden units; hidden units feed logistic output units, and
are copied into the context units for the next step. The context units start at 0.5. Learning is
plain back-propagation at every step: the context is treated as one more input, so no error flows
back through time.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class SRN:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator,
                 init_range: float = 0.5, lr: float = 0.1) -> None:
        u = lambda *shape: rng.uniform(-init_range, init_range, shape)
        self.W_in, self.W_ctx, self.b_h = u(n_hidden, n_in), u(n_hidden, n_hidden), u(n_hidden)
        self.W_out, self.b_out = u(n_out, n_hidden), u(n_out)
        self.lr = lr
        self.reset()

    def reset(self) -> None:
        self.context = np.full(self.b_h.shape, 0.5)

    def step(self, x: np.ndarray, target: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One time step; learns from `target` if given. Returns (hidden, output)."""
        context = self.context
        h = _sigmoid(self.W_in @ x + self.W_ctx @ context + self.b_h)
        y = _sigmoid(self.W_out @ h + self.b_out)
        if target is not None:
            d_out = (y - target) * y * (1 - y)
            d_h = (self.W_out.T @ d_out) * h * (1 - h)
            self.W_out -= self.lr * np.outer(d_out, h)
            self.b_out -= self.lr * d_out
            self.W_in -= self.lr * np.outer(d_h, x)
            self.W_ctx -= self.lr * np.outer(d_h, context)
            self.b_h -= self.lr * d_h
        self.context = h
        return h, y

    def train(self, inputs: np.ndarray, targets: np.ndarray, passes: int, log=print) -> None:
        for p in range(passes):
            sq = 0.0
            for x, t in zip(inputs, targets):
                _, y = self.step(x, t)
                sq += float(((y - t) ** 2).sum())
            if p == 0 or (p + 1) % max(passes // 10, 1) == 0:
                log(f"  pass {p + 1:4d}/{passes}  mean squared error {sq / len(inputs):.4f}")

    def run(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Present a sequence without learning; returns (hiddens, outputs), one row per step."""
        hs, ys = zip(*(self.step(x) for x in inputs))
        return np.array(hs), np.array(ys)
