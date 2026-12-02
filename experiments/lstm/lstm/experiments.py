"""Experiments 1, 4 and 6 with the paper's architectures, learning rates, stopping rules and tests.

Training is plain gradient descent on squared error, one weight update per sequence (the paper
updates online). Long sequences can be batched with --set batch=N to save time; that changes the
update rule, so results are then labelled as batched.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import torch

from lstm import tasks
from lstm.model import OriginalLSTM, PlainRNN, n_weights


@dataclass
class Spec:
    name: str
    task: str                        # "reber", "adding" or "order"
    arg: object                      # T for adding, "6a"/"6b" for order
    model: dict
    lr: float
    init_range: float
    paper: dict
    batch: int = 1
    budget: int = 1_000_000          # sequences before a trial counts as failed
    trials: int = 10


SPECS = {
    "reber": Spec("Exp. 1: embedded Reber grammar, LSTM 3 blocks x 2 cells, lr 0.5", "reber", None,
                  dict(n_in=7, n_out=7, blocks=3, block_size=2, bias_all=False, out_gate_bias=(-1, -2, -3)),
                  lr=0.5, init_range=0.2, budget=100_000, trials=30,
                  paper={"weights": 276, "success": "100%", "sequences": "8,440"}),
    "reber-4x1": Spec("Exp. 1: embedded Reber grammar, LSTM 4 blocks x 1 cell, lr 0.1", "reber", None,
                      dict(n_in=7, n_out=7, blocks=4, block_size=1, bias_all=False, out_gate_bias=(-1, -2, -3, -4)),
                      lr=0.1, init_range=0.2, budget=200_000, trials=30,
                      paper={"weights": 264, "success": "100%", "sequences": "39,740"}),
    "adding-100": Spec("Exp. 4: adding problem, T = 100", "adding", 100, dict(n_in=2, n_out=1, blocks=2, block_size=2, bias_all=True,
                       in_gate_bias=(-3, -6)), lr=0.5, init_range=0.1,
                       paper={"weights": 93, "wrong": "1 of 2560", "sequences": "74,000"}),
    "adding-500": Spec("Exp. 4: adding problem, T = 500", "adding", 500, dict(n_in=2, n_out=1, blocks=2, block_size=2, bias_all=True,
                       in_gate_bias=(-3, -6)), lr=0.5, init_range=0.1, budget=2_000_000,
                       paper={"weights": 93, "wrong": "0 of 2560", "sequences": "209,000"}),
    "adding-1000": Spec("Exp. 4: adding problem, T = 1000", "adding", 1000, dict(n_in=2, n_out=1, blocks=2, block_size=2, bias_all=True,
                        in_gate_bias=(-3, -6)), lr=0.5, init_range=0.1, budget=3_000_000,
                        paper={"weights": 93, "wrong": "1 of 2560", "sequences": "853,000"}),
    "order-6a": Spec("Exp. 6a: temporal order, 2 relevant symbols", "order", "6a", dict(n_in=8, n_out=4, blocks=2, block_size=2,
                     bias_all=True, in_gate_bias=(-2, -4)), lr=0.5, init_range=0.1, trials=20,
                     paper={"weights": 156, "wrong": "1 of 2560", "sequences": "31,390"}),
    "order-6b": Spec("Exp. 6b: temporal order, 3 relevant symbols", "order", "6b", dict(n_in=8, n_out=8, blocks=3, block_size=2,
                     bias_all=True, in_gate_bias=(-2, -4, -6)), lr=0.1, init_range=0.1, budget=3_000_000,
                     paper={"weights": 308, "wrong": "2 of 2560", "sequences": "571,100"}),
    # Same tasks for a plain RNN with full BPTT: the paper says no earlier recurrent net solved them.
    "adding-100-rnn": Spec("Exp. 4 control: plain tanh RNN (full BPTT), T = 100", "adding", 100, dict(rnn_hidden=8, n_in=2, n_out=1),
                           lr=0.05, init_range=0.1, budget=300_000, trials=3, paper={"note": "never solved"}),
    "order-6a-rnn": Spec("Exp. 6a control: plain tanh RNN (full BPTT)", "order", "6a", dict(rnn_hidden=8, n_in=8, n_out=4),
                         lr=0.05, init_range=0.1, budget=300_000, trials=3, paper={"note": "never solved"}),
}


def build(spec: Spec) -> torch.nn.Module:
    kw = dict(spec.model)
    if "rnn_hidden" in kw:
        return PlainRNN(kw["n_in"], kw["n_out"], kw["rnn_hidden"], spec.init_range)
    return OriginalLSTM(**kw, init_range=spec.init_range)


def _sgd(model, loss, lr):
    model.zero_grad(set_to_none=True)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad


def _reber_correct(model, data) -> bool:
    """Success: at every step, the outputs for the legal next symbols are the most active ones."""
    with torch.no_grad():
        for string, allowed in data:
            y = model(tasks.one_hot(string[:-1]))[:, 0]
            for t, legal in enumerate(allowed):
                top = set(tasks.SYMBOLS[i] for i in y[t].topk(len(legal)).indices.tolist())
                if top != legal:
                    return False
    return True


def reber_trial(spec: Spec, seed: int, log) -> dict:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    train, test = tasks.reber_sets(random.Random(seed // 10))  # 3 data sets x 10 initialisations
    model = build(spec)
    for seen in range(1, spec.budget + 1):
        string, _ = rng.choice(train)
        x = tasks.one_hot(string)
        loss = ((model(x[:-1]) - x[1:]) ** 2).sum()
        _sgd(model, loss, spec.lr)
        if seen % 1000 == 0 and _reber_correct(model, train) and _reber_correct(model, test):
            return {"success": True, "sequences": seen}
    return {"success": False, "sequences": spec.budget}


def sequence_end_trial(spec: Spec, seed: int, log) -> dict:
    """Adding and temporal order: error only at the sequence end; stop when the average training
    error is below the threshold and the 2,000 most recent sequences were processed correctly."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = build(spec)
    tol, stop_err = (0.04, 0.01) if spec.task == "adding" else (0.3, 0.1)
    generator = tasks.adding if spec.task == "adding" else tasks.temporal_order
    sample = lambda b: generator(spec.arg, b, rng)
    recent, err_avg, seen = [], 1.0, 0

    def test_wrong() -> int:
        wrong = 0
        with torch.no_grad():
            for _ in range(2560 // 64):
                x, target = sample(64)
                wrong += int((~((model(x)[-1] - target).abs() < tol).all(dim=1)).sum())
        return wrong

    while seen < spec.budget:
        x, target = sample(spec.batch)
        y = model(x)[-1]
        loss = ((y - target) ** 2).sum()
        _sgd(model, loss, spec.lr)
        seen += spec.batch
        with torch.no_grad():
            ok = ((y - target).abs() < tol).all(dim=1).tolist()
            err_avg = 0.999 * err_avg + 0.001 * ((y - target) ** 2).mean().item()
        recent = (recent + ok)[-2000:]
        if len(recent) == 2000 and all(recent) and err_avg < stop_err:
            return {"success": True, "sequences": seen, "wrong_of_2560": test_wrong()}
        if seen % 50_000 < spec.batch:
            log(f"    {seen:,} sequences, running error {err_avg:.4f}")
    # Not stopped within the budget: still test it, to tell "nearly solved" from "never learned".
    return {"success": False, "sequences": seen, "wrong_of_2560": test_wrong(),
            "running_error": round(err_avg, 5)}


def run(name: str, trials: int | None = None, batch: int | None = None, budget: int | None = None,
        log=print) -> dict:
    spec = SPECS[name]
    if batch:
        spec.batch = batch
    if budget:
        spec.budget = budget
    trial_fn = reber_trial if spec.task == "reber" else sequence_end_trial
    results = []
    for k in range(trials or spec.trials):
        start = time.perf_counter()
        r = trial_fn(spec, seed=k, log=log)
        r["seconds"] = round(time.perf_counter() - start, 1)
        log(f"  trial {k + 1}: {r}")
        results.append(r)
    ok = [r for r in results if r["success"]]
    return {"name": spec.name, "weights": n_weights(build(spec)), "batch": spec.batch, "lr": spec.lr,
            "budget": spec.budget,
            "trials": len(results), "successes": len(ok),
            "mean_sequences_to_success": sum(r["sequences"] for r in ok) / len(ok) if ok else None,
            "mean_wrong_of_2560": (sum(r["wrong_of_2560"] for r in ok) / len(ok)) if ok and "wrong_of_2560" in ok[0] else None,
            "paper": spec.paper, "runs": results}
