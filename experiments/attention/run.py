"""Bahdanau, Cho & Bengio (2014), "Neural Machine Translation by Jointly Learning to Align and
Translate": RNNencdec vs RNNsearch on WMT'14 English->French.

    uv run python run.py reproduce --preset mac                  # 4 models at laptop size, ~12 h each
    uv run python run.py reproduce --preset paper                # paper sizes (~5 GPU-days per model)
    uv run python run.py reproduce --preset mac --models search-30 encdec-30
    uv run python run.py evaluate search-50 --preset mac --limit 500
    uv run python run.py report
Models: encdec-30, search-30, encdec-50, search-50 (trained on sentences up to 30 or 50 words).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from attention.config import PRESETS, make_config
from attention.data import load
from attention.evaluate import evaluate, plot
from attention.train import select_device, train

MODELS = ["encdec-30", "search-30", "encdec-50", "search-50"]
# Table 1: BLEU on newstest2014, all sentences / sentences without unknown words.
PAPER = {"rnnencdec-30": (13.93, 24.19), "rnnsearch-30": (21.50, 31.44), "rnnencdec-50": (17.82, 26.71),
         "rnnsearch-50": (26.75, 34.16), "rnnsearch-50*": (28.45, 36.15), "moses": (33.30, 35.63)}


def report(results: dict, preset: str) -> str:
    lines = [f"Bahdanau et al. (2014) replication report ({preset} preset)", "",
             f"{'Model':15s} {'Paper All':>10s} {'Ours All':>9s}   {'Paper No UNK':>13s} {'Ours No UNK':>12s}"]
    for name, (all_, nounk) in PAPER.items():
        r = results.get(name)
        if r:
            ours = (f"{r['bleu_all']:9.2f}", f"{r['bleu_no_unk']:12.2f}")
        elif name == "rnnsearch-50*":
            ours = ("  n/a", "  (trained until dev BLEU stopped improving; use --set hours=...)")
        elif name == "moses":
            ours = ("  n/a", "  (phrase-based SMT baseline, not a neural model)")
        else:
            ours = ("        —", "           —")
        lines.append(f"{name:15s} {all_:10.2f} {ours[0]}   {nounk:13.2f} {ours[1]}")
    checks = []
    for n in (30, 50):
        a, b = results.get(f"rnnencdec-{n}"), results.get(f"rnnsearch-{n}")
        if a and b:
            ok = b["bleu_all"] > a["bleu_all"]
            checks.append(f"  RNNsearch-{n} beats RNNencdec-{n}: {b['bleu_all']:.2f} vs {a['bleu_all']:.2f}  "
                          f"{'REPRODUCED' if ok else 'NOT reproduced'}")
    if checks:
        lines += ["", "Paper's main claim, Table 1:", *checks]
    if preset != "paper":
        lines += ["", "Laptop-size models on a fraction of the data: expect lower BLEU than the paper, and look at "
                      "the relative order and Fig. 2's shape (RNNencdec falling with length, RNNsearch holding up)."]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("reproduce", "train", "evaluate", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--preset", default="mac", choices=list(PRESETS))
        sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
        if name in ("train", "evaluate"):
            sp.add_argument("model", choices=MODELS)
        if name == "reproduce":
            sp.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
        if name in ("reproduce", "evaluate"):
            sp.add_argument("--limit", type=int, default=0, help="evaluate on the first N test sentences only")
    args = p.parse_args()

    out = Path("runs") / args.preset
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    names = {"reproduce": getattr(args, "models", []), "train": [getattr(args, "model", None)],
             "evaluate": [getattr(args, "model", None)], "report": []}[args.cmd]
    for model in names:
        kind, length = model.split("-")
        cfg = make_config(args.preset, [f"model={kind}", f"max_len={length}", f"output_dir={out}", *args.set])
        if args.cmd in ("reproduce", "train"):
            print(f"== training {cfg.name}")
            train(cfg)
        if args.cmd in ("reproduce", "evaluate"):
            print(f"== evaluating {cfg.name}")
            data, src, tgt = load(cfg)
            results[cfg.name] = evaluate(cfg, out / cfg.name / "best.pt", data, src, tgt,
                                         select_device(cfg.device), args.limit)
            out.mkdir(parents=True, exist_ok=True)
            results_file.write_text(json.dumps(results, indent=2))
    if results and args.cmd in ("reproduce", "evaluate"):
        for path in plot(results, out):
            print(f"figure: {path}")
    print(report(results, args.preset))


if __name__ == "__main__":
    main()
