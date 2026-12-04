"""Hochreiter & Schmidhuber (1997), "Long Short-Term Memory": Experiments 1, 4 and 6.

    uv run python run.py reproduce reber order-6a adding-100      # the quick ones (minutes to ~1 h)
    uv run python run.py reproduce adding-1000 --batch 32         # long lags: batching saves hours
    uv run python run.py reproduce adding-100-rnn order-6a-rnn    # plain-RNN controls that should fail
    uv run python run.py report
Experiments: reber, reber-4x1, adding-100, adding-500, adding-1000, order-6a, order-6b,
adding-100-rnn, order-6a-rnn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lstm.experiments import SPECS, run


def report(results: dict) -> str:
    header = ["Experiment", "Weights (paper/ours)", "Solved (ours)", "Sequences to success (paper / ours)",
              "Wrong of 2560 (paper / ours)"]
    rows = []
    for r in results.values():
        p = r["paper"]
        ours_seq = f"{r['mean_sequences_to_success']:,.0f}" if r["mean_sequences_to_success"] else "—"
        ours_wrong = f"{r['mean_wrong_of_2560']:.1f}" if r["mean_wrong_of_2560"] is not None else "—"
        batch = f" (batch {r['batch']})" if r["batch"] > 1 else ""
        rows.append([r["name"] + batch, f"{p.get('weights', '—')} / {r['weights']}",
                     f"{r['successes']} of {r['trials']} trials" + (f" (paper {p['success']})" if "success" in p else ""),
                     f"{p.get('sequences', p.get('note', '—'))} / {ours_seq}",
                     f"{p.get('wrong', '—')} / {ours_wrong}"])
    widths = [max(len(x[i]) for x in [header, *rows]) for i in range(len(header))]
    line = lambda row: "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip()
    return "\n".join(["LSTM (1997) replication report", "", line(header), line(["-" * w for w in widths]),
                      *map(line, rows)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("reproduce")
    sp.add_argument("names", nargs="+")
    sp.add_argument("--trials", type=int, help="default: the paper's trial count for each experiment")
    sp.add_argument("--batch", type=int, help="sequences per update (paper: 1)")
    sp.add_argument("--budget", type=int, help="sequences before a trial counts as failed (default: per experiment)")
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs/results.json")
    results = json.loads(out.read_text()) if out.exists() else {}
    if args.cmd == "reproduce":
        if unknown := set(args.names) - set(SPECS):
            raise SystemExit(f"Unknown experiment(s): {', '.join(sorted(unknown))}")
        out.parent.mkdir(parents=True, exist_ok=True)
        for name in args.names:
            print(f"== {name}: {SPECS[name].name}")
            results[name] = run(name, args.trials, args.batch, args.budget)
            out.write_text(json.dumps(results, indent=2))
    print(report(results))


if __name__ == "__main__":
    main()
