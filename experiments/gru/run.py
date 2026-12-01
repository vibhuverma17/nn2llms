"""Chung, Gulcehre, Cho & Bengio (2014), "Empirical Evaluation of Gated Recurrent Neural Networks on
Sequence Modeling": tanh-RNN vs LSTM vs GRU on JSB Chorales.

    uv run python run.py reproduce                         # 3 units x 10 learning rates, ~1-2 h on a CPU
    uv run python run.py reproduce --candidates 3          # quicker
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gru.data import load_jsb  # noqa: E402
from gru.model import UNITS  # noqa: E402
from gru.train import lr_candidates, train  # noqa: E402

# Table 2: average negative log-probability per time step (train, test).
PAPER = {
    "Nottingham": {"tanh": (3.22, 3.13), "gru": (2.79, 3.23), "lstm": (3.08, 3.20)},
    "JSB Chorales": {"tanh": (8.82, 9.10), "gru": (6.94, 8.54), "lstm": (8.15, 8.67)},
    "MuseData": {"tanh": (5.64, 6.23), "gru": (5.06, 5.99), "lstm": (5.18, 6.23)},
    "Piano-midi": {"tanh": (5.64, 9.03), "gru": (4.93, 8.82), "lstm": (6.49, 9.03)},
    "Ubisoft A": {"tanh": (6.29, 6.44), "gru": (2.31, 3.59), "lstm": (1.44, 2.70)},
    "Ubisoft B": {"tanh": (7.61, 7.62), "gru": (0.38, 0.88), "lstm": (0.80, 1.26)},
}
PAPER_PARAMS = {"tanh": "≈20.1k", "lstm": "≈19.8k", "gru": "≈20.2k"}
WHY_NOT = {"Nottingham": "original host offline; no verified mirror of the split",
           "MuseData": "original host offline; no verified mirror of the split",
           "Piano-midi": "original host offline; no verified mirror of the split",
           "Ubisoft A": "Ubisoft's internal speech data, never released",
           "Ubisoft B": "Ubisoft's internal speech data, never released"}


def report(results: dict) -> str:
    lines = ["Chung et al. (2014) replication report: average NLL per time step (lower is better)", "",
             f"{'Dataset':14s} {'Unit':5s} {'Units':>5s} {'Params (paper/ours)':>22s}  {'Paper train/test':>17s}  Ours train/test"]
    for dataset, rows in PAPER.items():
        for kind in ("tanh", "lstm", "gru"):
            tr, te = rows[kind]
            if dataset == "JSB Chorales" and kind in results:
                r = results[kind]
                ours, params = f"{r['train']:.2f} / {r['test']:.2f}  (lr {r['lr']:.1e})", f"{r['params']:,}"
            elif dataset == "JSB Chorales":
                ours, params = "not run yet", "—"
            else:
                ours, params = f"n/a: {WHY_NOT[dataset]}", "—"
            lines.append(f"{dataset:14s} {kind:5s} {UNITS[kind]:5d} {PAPER_PARAMS[kind] + ' / ' + params:>22s}"
                         f"  {tr:7.2f} / {te:5.2f}  {ours}")
    if {"tanh", "lstm", "gru"} <= results.keys():
        best = min(("tanh", "lstm", "gru"), key=lambda k: results[k]["test"])
        lines += ["", f"Paper's JSB finding: GRU has the lowest test NLL. Ours: {best.upper()} lowest "
                      f"({'REPRODUCED' if best == 'gru' else 'NOT reproduced'})."]
    return "\n".join(lines)


def plot(results: dict, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for kind, r in results.items():
        a.plot([c["epoch"] for c in r["curve"]], [c["valid"] for c in r["curve"]], label=kind)
        b.plot([c["seconds"] for c in r["curve"]], [c["valid"] for c in r["curve"]], label=kind)
    a.set(xlabel="epoch", ylabel="validation NLL", title="Fig. 2 (JSB): per epoch")
    b.set(xlabel="wall-clock seconds", ylabel="validation NLL", title="Fig. 2 (JSB): per second")
    for ax in (a, b):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("reproduce")
    sp.add_argument("--kinds", nargs="+", default=["tanh", "lstm", "gru"])
    sp.add_argument("--candidates", type=int, default=10, help="learning rates tried per unit (paper: 10)")
    sp.add_argument("--max-epochs", type=int, default=200)
    sp.add_argument("--patience", type=int, default=20, help="epochs without validation gain before stopping")
    sp.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs")
    out.mkdir(exist_ok=True)
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    if args.cmd == "reproduce":
        data = load_jsb(Path("data"))
        for kind in args.kinds:
            print(f"== {kind} ({UNITS[kind]} units)")
            runs = [train(kind, data, lr, args.seed, args.max_epochs, args.patience)
                    for lr in lr_candidates(args.candidates, args.seed)]
            results[kind] = min(runs, key=lambda r: r["valid"])
            results_file.write_text(json.dumps(results, indent=2))
        plot(results, out / "fig2_learning_curves.png")
    print(report(results))


if __name__ == "__main__":
    main()
