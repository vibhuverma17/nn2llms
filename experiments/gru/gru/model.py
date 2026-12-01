"""The three recurrent units compared in Sec. 3, each driving a logistic output per note.

tanh:  h_t = tanh(W x_t + U h_{t-1})
LSTM:  Graves (2013) version, with diagonal peephole weights V from the cell to the gates
GRU:   h_t = (1 - z) h_{t-1} + z tanh(W x_t + U (r * h_{t-1})),  z, r = sigmoid(W x_t + U h_{t-1})
"""

from __future__ import annotations

import torch
from torch import nn


class TanhCell(nn.Module):
    def __init__(self, n_in: int, n: int) -> None:
        super().__init__()
        self.W, self.U = nn.Linear(n_in, n), nn.Linear(n, n, bias=False)
        self.n = self.state_size = n

    def forward(self, x, state):
        h = torch.tanh(self.W(x) + self.U(state))
        return h, h


class PeepholeLSTMCell(nn.Module):
    def __init__(self, n_in: int, n: int) -> None:
        super().__init__()
        self.W, self.U = nn.Linear(n_in, 4 * n), nn.Linear(n, 4 * n, bias=False)
        self.V_i, self.V_f, self.V_o = (nn.Parameter(torch.zeros(n)) for _ in range(3))
        self.n = n
        self.state_size = 2 * n

    def forward(self, x, state):
        h, c = state.split(self.n, dim=1)
        a_i, a_f, a_o, a_c = (self.W(x) + self.U(h)).chunk(4, dim=1)
        i = torch.sigmoid(a_i + self.V_i * c)
        f = torch.sigmoid(a_f + self.V_f * c)
        c = f * c + i * torch.tanh(a_c)
        o = torch.sigmoid(a_o + self.V_o * c)
        h = o * torch.tanh(c)
        return h, torch.cat([h, c], dim=1)


class GRUCell(nn.Module):
    def __init__(self, n_in: int, n: int) -> None:
        super().__init__()
        self.W, self.U_zr = nn.Linear(n_in, 3 * n), nn.Linear(n, 2 * n, bias=False)
        self.U_h = nn.Linear(n, n, bias=False)
        self.n = self.state_size = n

    def forward(self, x, h):
        w_z, w_r, w_h = self.W(x).chunk(3, dim=1)
        u_z, u_r = self.U_zr(h).chunk(2, dim=1)
        z, r = torch.sigmoid(w_z + u_z), torch.sigmoid(w_r + u_r)
        h = (1 - z) * h + z * torch.tanh(w_h + self.U_h(r * h))
        return h, h


CELLS = {"tanh": TanhCell, "lstm": PeepholeLSTMCell, "gru": GRUCell}
UNITS = {"tanh": 100, "lstm": 36, "gru": 46}   # Table 1, polyphonic music


class MusicRNN(nn.Module):
    """Models p(x_t | x_<t) for binary piano-roll frames: one logistic output per note."""

    def __init__(self, kind: str, n_notes: int = 88, units: int | None = None) -> None:
        super().__init__()
        self.cell = CELLS[kind](n_notes, units or UNITS[kind])
        self.out = nn.Linear(self.cell.n, n_notes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (time, batch, notes) -> logits for each frame given only the frames before it."""
        T, B, N = frames.shape
        inputs = torch.cat([frames.new_zeros(1, B, N), frames[:-1]])
        state = frames.new_zeros(B, self.cell.state_size)
        logits = []
        for t in range(T):
            h, state = self.cell(inputs[t], state)
            logits.append(self.out(h))
        return torch.stack(logits)
