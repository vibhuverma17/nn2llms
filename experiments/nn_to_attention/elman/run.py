"""Elman (1990), "Finding Structure in Time": the four simulations.

    uv run python run.py reproduce                 # all four, ~5-10 min on a CPU
    uv run python run.py reproduce xor letters     # a subset
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from elman.report import format_report
from elman.simulations import SIMULATIONS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("reproduce")
    sp.add_argument("names", nargs="*", default=list(SIMULATIONS), help=f"any of: {', '.join(SIMULATIONS)}")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--lr", type=float, default=0.1, help="not given in the paper; 0.1 is an assumption")
    sp.add_argument("--out", type=Path, default=Path("runs"))
    sp = sub.add_parser("report")
    sp.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()

    results_file = args.out / "results.json"
    if args.cmd == "reproduce":
        if unknown := set(args.names) - set(SIMULATIONS):
            raise SystemExit(f"Unknown simulation(s): {', '.join(sorted(unknown))}")
        args.out.mkdir(parents=True, exist_ok=True)
        results = json.loads(results_file.read_text()) if results_file.exists() else {}
        for name in args.names:
            print(f"== {name}")
            results[name] = SIMULATIONS[name](args.out, np.random.default_rng(args.seed), args.lr)
            results_file.write_text(json.dumps(results, indent=2))
    print(format_report(results_file))


if __name__ == "__main__":
    main()
