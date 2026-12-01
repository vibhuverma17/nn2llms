"""Huang, Xu & Yu (2015), "Bidirectional LSTM-CRF Models for Sequence Tagging": the five taggers on
CoNLL-2000 chunking and CoNLL-2003 NER with word features only (Table 3).

    uv run python run.py reproduce                                  # 2 tasks x 5 models, Senna embeddings
    uv run python run.py reproduce --tasks chunking --kinds bilstm bilstm-crf
    uv run python run.py reproduce --embeddings random              # extra: no pre-trained embeddings
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bilstm.data import load, load_senna, normalize
from bilstm.model import KINDS
from bilstm.train import Vocab, train

# Table 3: Senna embeddings, word features only (F1 for chunking and NER, accuracy for POS).
TABLE3 = {"lstm": (94.63, 90.11, 75.31), "bilstm": (96.04, 93.80, 83.52), "crf": (94.23, 85.34, 77.41),
          "lstm-crf": (95.62, 93.13, 81.45), "bilstm-crf": (96.11, 94.40, 84.74)}
# Table 2: with the paper's engineered spelling and context features (random | Senna embeddings).
TABLE2 = {"lstm": ((97.10, 92.88, 79.82), (97.29, 92.99, 83.74)), "bilstm": ((97.30, 93.64, 81.11), (97.40, 93.92, 85.17)),
          "crf": ((97.30, 93.69, 83.02), (97.45, 93.83, 86.13)), "lstm-crf": ((97.45, 93.80, 84.10), (97.54, 94.27, 88.36)),
          "bilstm-crf": ((97.43, 94.13, 84.26), (97.55, 94.46, 88.83))}
TASK_COLUMN = {"chunking": 1, "ner": 2}


def embeddings_for(kind: str, data: dict, root: Path) -> tuple[Vocab, torch.Tensor]:
    if kind == "senna":
        words, vectors = load_senna(root)
        return Vocab(words), torch.tensor(vectors)
    words = ["UNKNOWN"] + sorted({normalize(w) for ws, _ in data["train"] for w in ws})
    return Vocab(words), torch.empty(len(words), 50).uniform_(-0.1, 0.1)


def report(results: dict) -> str:
    lines = ["Huang et al. (2015) replication report", "",
             "Table 3 (Senna embeddings, word features only): F1",
             f"{'Model':11s} {'Chunking paper':>15s} {'ours':>7s}   {'NER paper':>10s} {'ours':>7s}"]
    for kind in KINDS:
        ours = [results.get(f"{task}/senna/{kind}", {}).get("test_f1") for task in ("chunking", "ner")]
        fmt = lambda v: f"{v:7.2f}" if v is not None else "      —"
        lines.append(f"{kind:11s} {TABLE3[kind][1]:15.2f} {fmt(ours[0])}   {TABLE3[kind][2]:10.2f} {fmt(ours[1])}")
    lines += ["", "Paper's claim: BI-LSTM-CRF is best on both tasks, and BI-LSTM beats LSTM."]
    for task in ("chunking", "ner"):
        got = {k: results[f"{task}/senna/{k}"]["test_f1"] for k in KINDS if f"{task}/senna/{k}" in results}
        if len(got) == len(KINDS):
            best = max(got, key=got.get)
            ok = best == "bilstm-crf" and got["bilstm"] > got["lstm"]
            lines.append(f"  {task}: best {best}, BI-LSTM {got['bilstm']:.2f} vs LSTM {got['lstm']:.2f}  "
                         f"{'REPRODUCED' if ok else 'NOT reproduced'}")
    random_rows = [f"  {k}: {r['test_f1']:.2f}" for k, r in sorted(results.items()) if "/random/" in k]
    if random_rows:
        lines += ["", "Extra, random embeddings and word features only (no paper numbers):", *random_rows]
    lines += ["", "Not reproduced here:",
              "  Table 2 (all rows): needs the paper's 76K/341K engineered spelling and context features",
              "  POS tagging (all tables): Penn Treebank WSJ is licensed by the LDC"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("reproduce")
    sp.add_argument("--tasks", nargs="+", default=["chunking", "ner"], choices=["chunking", "ner"])
    sp.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    sp.add_argument("--embeddings", default="senna", choices=["senna", "random"])
    sp.add_argument("--epochs", type=int, default=10)
    sp.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs/results.json")
    results = json.loads(out.read_text()) if out.exists() else {}
    if args.cmd == "reproduce":
        out.parent.mkdir(parents=True, exist_ok=True)
        for task in args.tasks:
            data = load(task, Path("data"))
            vocab, vectors = embeddings_for(args.embeddings, data, Path("data"))
            for kind in args.kinds:
                print(f"== {task} / {args.embeddings} / {kind}")
                results[f"{task}/{args.embeddings}/{kind}"] = train(kind, data, vocab, vectors, args.seed, args.epochs)
                out.write_text(json.dumps(results, indent=2))
    print(report(results))


if __name__ == "__main__":
    main()
