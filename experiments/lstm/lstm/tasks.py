"""Input/target generators for Experiments 1, 4 and 6, as specified in Sec. 5."""

from __future__ import annotations

import random

import torch

# ---- Experiment 1: embedded Reber grammar. Each step predicts the next symbol; several can be legal.

SYMBOLS = "BTPSXVE"
REBER = {0: [("T", 1), ("P", 2)], 1: [("S", 1), ("X", 3)], 2: [("T", 2), ("V", 4)],
         3: [("X", 2), ("S", 5)], 4: [("P", 3), ("V", 5)]}  # state 5 = end of the inner string


def embedded_reber(rng: random.Random) -> tuple[str, list[set[str]]]:
    """A string and, for every position but the last, the set of symbols allowed next."""
    outer = rng.choice("TP")
    string, allowed = ["B", outer, "B"], [{"T", "P"}, {"B"}]
    allowed.append({"T", "P"})
    state = 0
    while state != 5:
        choice = rng.choice(REBER[state])
        string.append(choice[0])
        state = choice[1]
        allowed.append({c for c, _ in REBER[state]} if state != 5 else {"E"})
    string += ["E", outer, "E"]
    allowed += [{outer}, {"E"}]
    return "".join(string), allowed


def reber_sets(rng: random.Random, n: int = 256) -> tuple[list, list]:
    """256 training strings and 256 different test strings (Fahlman's protocol)."""
    train = {}
    while len(train) < n:
        s, a = embedded_reber(rng)
        train.setdefault(s, a)
    test = {}
    while len(test) < n:
        s, a = embedded_reber(rng)
        if s not in train:
            test.setdefault(s, a)
    return list(train.items()), list(test.items())


def one_hot(string: str) -> torch.Tensor:
    x = torch.zeros(len(string), 1, len(SYMBOLS))
    x[torch.arange(len(string)), 0, [SYMBOLS.index(c) for c in string]] = 1
    return x


# ---- Experiment 4: the adding problem. Target only at the sequence end.


def adding(T: int, batch: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    """Length uniform in [T, T + T/10] (shared within a batch); X1 among the first 10 pairs,
    X2 among the first T/2 - 1 unmarked pairs; first and last markers are -1 unless marked."""
    length = rng.randint(T, T + T // 10)
    x = torch.zeros(length, batch, 2)
    target = torch.zeros(batch, 1)
    for b in range(batch):
        x[:, b, 0] = torch.empty(length).uniform_(-1, 1)
        x[0, b, 1] = x[-1, b, 1] = -1.0
        i1 = rng.randrange(10)
        i2 = rng.choice([i for i in range(T // 2 - 1) if i != i1])
        x[i1, b, 1] = x[i2, b, 1] = 1.0
        if i1 == 0:
            x[0, b, 0] = 0.0
        target[b, 0] = 0.5 + (x[i1, b, 0] + x[i2, b, 0]) / 4.0
    return x, target


# ---- Experiment 6: temporal order. Classify by the order of widely separated X/Y symbols.

ORDER_SYMBOLS = "abcdEBXY"
POSITIONS = {"6a": [(10, 20), (50, 60)], "6b": [(10, 20), (33, 43), (66, 76)]}


def temporal_order(task: str, batch: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    spots = POSITIONS[task]
    n_classes = 2 ** len(spots)
    length = rng.randint(100, 110)
    x = torch.zeros(length, batch, 8)
    target = torch.zeros(batch, n_classes)
    for b in range(batch):
        seq = ["E"] + [rng.choice("abcd") for _ in range(length - 2)] + ["B"]
        cls = 0
        for lo, hi in spots:
            sym = rng.choice("XY")
            seq[rng.randint(lo, hi)] = sym
            cls = cls * 2 + (sym == "Y")
        x[torch.arange(length), b, [ORDER_SYMBOLS.index(c) for c in seq]] = 1
        target[b, cls] = 1
    return x, target
