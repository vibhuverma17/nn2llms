"""The original 1997 LSTM (Sec. 4), and a plain recurrent net for comparison.

Memory cell block j has an input gate in_j, an output gate out_j and `block_size` cells. For cell c:
    s_c(t) = s_c(t-1) + y_in(t) * g(net_c(t))        no forget gate (added by Gers et al. 2000)
    y_c(t) = y_out(t) * h(s_c(t))
with g in [-2, 2] and h in [-1, 1], both scaled logistic functions. Gates and cells see the input
and the previous activations of every cell and gate; the output layer sees only the cells.
Truncated gradient: errors reaching the net inputs of cells and gates are not propagated back in
time, so the only path through time is the cell state (the "constant error carousel").
"""

from __future__ import annotations

import torch
from torch import nn


class OriginalLSTM(nn.Module):
    def __init__(self, n_in: int, n_out: int, blocks: int, block_size: int, *, bias_all: bool,
                 init_range: float, in_gate_bias=(), out_gate_bias=(), truncate: bool = True) -> None:
        super().__init__()
        self.blocks, self.size, self.truncate = blocks, block_size, truncate
        self.cells = blocks * block_size
        hidden = self.cells + 2 * blocks
        self.W_x = nn.Parameter(torch.empty(hidden, n_in).uniform_(-init_range, init_range))
        self.W_r = nn.Parameter(torch.empty(hidden, hidden).uniform_(-init_range, init_range))
        # Gates are always biased; cells and outputs only where the paper biases "all non-input units".
        self.b_gates = nn.Parameter(torch.empty(2 * blocks).uniform_(-init_range, init_range))
        self.b_cells = nn.Parameter(torch.empty(self.cells).uniform_(-init_range, init_range)) if bias_all else None
        self.out = nn.Linear(self.cells, n_out, bias=bias_all)
        nn.init.uniform_(self.out.weight, -init_range, init_range)
        if bias_all:
            nn.init.uniform_(self.out.bias, -init_range, init_range)
        with torch.no_grad():
            for i, b in enumerate(in_gate_bias):
                self.b_gates[i] = b
            for i, b in enumerate(out_gate_bias):
                self.b_gates[blocks + i] = b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (time, batch, n_in) -> outputs (time, batch, n_out), logistic."""
        T, B, _ = x.shape
        y_c = x.new_zeros(B, self.cells)
        gates = x.new_zeros(B, 2 * self.blocks)
        s = x.new_zeros(B, self.cells)
        outputs = []
        for t in range(T):
            r = torch.cat([y_c, gates], dim=1)
            if self.truncate:
                r = r.detach()
            net = x[t] @ self.W_x.T + r @ self.W_r.T
            net_c, net_g = net[:, :self.cells], net[:, self.cells:] + self.b_gates
            if self.b_cells is not None:
                net_c = net_c + self.b_cells
            gates = torch.sigmoid(net_g)
            y_in = gates[:, :self.blocks].repeat_interleave(self.size, dim=1)
            y_out = gates[:, self.blocks:].repeat_interleave(self.size, dim=1)
            s = s + y_in * (4 * torch.sigmoid(net_c) - 2)
            y_c = y_out * (2 * torch.sigmoid(s) - 1)
            outputs.append(torch.sigmoid(self.out(y_c)))
        return torch.stack(outputs)


class PlainRNN(nn.Module):
    """Fully recurrent logistic hidden layer trained with full back-propagation through time."""

    def __init__(self, n_in: int, n_out: int, hidden: int, init_range: float) -> None:
        super().__init__()
        self.cell = nn.RNNCell(n_in, hidden, nonlinearity="tanh")
        self.out = nn.Linear(hidden, n_out)
        for p in self.parameters():
            nn.init.uniform_(p, -init_range, init_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros(x.shape[1], self.cell.hidden_size)
        outputs = []
        for t in range(x.shape[0]):
            h = self.cell(x[t], h)
            outputs.append(torch.sigmoid(self.out(h)))
        return torch.stack(outputs)


def n_weights(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
