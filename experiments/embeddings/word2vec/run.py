"""Mikolov et al. (2013a) "Efficient Estimation of Word Representations in Vector Space" and (2013b)
"Distributed Representations of Words and Phrases and their Compositionality": skip-gram vs CBOW, and
negative sampling with and without subsampling, on text8, scored on the word-analogy test set.

    uv run python run.py reproduce          # 5 runs, ~1-2 h on a CPU (estimate)
    uv run python run.py reproduce --runs sg-neg5-sub cbow-neg5-sub
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from word2vec.analogy import evaluate
from word2vec.data import Vocab, load_questions, load_text8
from word2vec.train import train

# All runs: 300-d vectors, words seen < 5 times dropped, 3 epochs, learning rate decayed linearly to 0.
# Subsampling: threshold 1e-4 with the released word2vec.c formula, as in its own text8 demo (demo-word.sh).
# The paper's 1e-5 was set for 1B words; on text8 it drops ~72% of tokens and the vectors learn almost nothing.
RUNS = {
    "sg-neg5-sub": dict(arch="skipgram", window=5, negative=5, sample=1e-4, formula="code", lr0=0.025),
    "sg-neg15-sub": dict(arch="skipgram", window=5, negative=15, sample=1e-4, formula="code", lr0=0.025),
    "sg-neg5": dict(arch="skipgram", window=5, negative=5, sample=0.0, lr0=0.025),
    "sg-neg15": dict(arch="skipgram", window=5, negative=15, sample=0.0, lr0=0.025),
    "cbow-neg5-sub": dict(arch="cbow", window=4, negative=5, sample=1e-4, formula="code", lr0=0.05),
}

# 2013b Table 1: skip-gram, 300-d, 1B words of Google News. (time min, syntactic, semantic, total)
PAPER_2013B = {"sg-neg5": (38, 63, 54, 59), "sg-neg15": (97, 63, 58, 61),
               "sg-neg5-sub": (14, 61, 58, 60), "sg-neg15-sub": (36, 61, 61, 61)}
# 2013a Table 5: 300-d, 783M words, 3 epochs, full test set. (semantic, syntactic, total)
PAPER_2013A = {"skipgram": (50.0, 55.9, 53.3), "cbow": (15.5, 53.1, 36.1)}
# 2013a Table 2: CBOW, 300-d, 30k-restricted questions, by training words.
PAPER_TABLE2 = {"24M": 23.2, "49M": 29.2, "98M": 35.3}


def report(results: dict) -> str:
    L = ["Mikolov et al. (2013a, 2013b) replication report: word-analogy accuracy (%)",
         "Ours: text8 (17M words, 71k-word vocabulary), 300-d, 3 epochs. Paper: Google News, 783M-1B words.", ""]
    L += ["2013b Table 1: skip-gram, negative sampling, with and without subsampling (full test set)",
          f"{'Run':15s} {'Paper min syn sem total':>24s}   {'Ours min syn sem total':>24s}"]
    for name in ("sg-neg5", "sg-neg15", "sg-neg5-sub", "sg-neg15-sub"):
        p = PAPER_2013B[name]
        r = results.get(name)
        ours = (f"{r['seconds'] / 60:5.1f} {r['full']['syntactic']:4.1f} {r['full']['semantic']:4.1f} "
                f"{r['full']['total']:5.1f}") if r else "not run yet"
        L.append(f"{name:15s} {p[0]:6d} {p[1]:4d} {p[2]:4d} {p[3]:5d}     {ours}")
    L += ["", "2013a Table 5: skip-gram vs CBOW, 3 epochs, 300-d (full test set)",
          f"{'Model':10s} {'Paper sem syn total':>20s}   {'Ours sem syn total':>20s}"]
    for arch, name in (("skipgram", "sg-neg5-sub"), ("cbow", "cbow-neg5-sub")):
        p, r = PAPER_2013A[arch], results.get(name)
        ours = f"{r['full']['semantic']:5.1f} {r['full']['syntactic']:5.1f} {r['full']['total']:5.1f}" if r else "not run yet"
        L.append(f"{arch:10s} {p[0]:6.1f} {p[1]:5.1f} {p[2]:5.1f}     {ours}   ({name})")
    L += ["", "2013a Table 2: CBOW 300-d, questions restricted to the 30k most frequent words",
          "Paper by training words: " + ", ".join(f"{k} {v}" for k, v in PAPER_TABLE2.items())]
    if "cbow-neg5-sub" in results:
        r = results["cbow-neg5-sub"]["top30k"]
        L.append(f"Ours (text8, 17M words x 3 epochs): {r['total']:.1f}  ({r['questions']} questions)")
    L += ["", "30k-restricted accuracy for every run (semantic / syntactic / total):"]
    for name, r in results.items():
        t = r["top30k"]
        L.append(f"  {name:15s} {t['semantic']:5.1f} / {t['syntactic']:5.1f} / {t['total']:5.1f}")
    claims = []
    if {"sg-neg5-sub", "cbow-neg5-sub"} <= results.keys():
        sg, cb = results["sg-neg5-sub"]["full"], results["cbow-neg5-sub"]["full"]
        claims.append(("2013a: skip-gram is much better than CBOW on semantic questions",
                       sg["semantic"] > cb["semantic"] + 5))
        claims.append(("2013a: CBOW is about as good or better on syntactic questions",
                       cb["syntactic"] >= sg["syntactic"] - 3))
    if {"sg-neg5", "sg-neg5-sub"} <= results.keys():
        a, b = results["sg-neg5"], results["sg-neg5-sub"]
        claims.append(("2013b: subsampling makes training faster", b["seconds"] < a["seconds"]))
        claims.append(("2013b: subsampling improves semantic accuracy", b["full"]["semantic"] > a["full"]["semantic"]))
    if {"sg-neg5", "sg-neg15"} <= results.keys():
        claims.append(("2013b: 15 negatives beat 5 (no subsampling)",
                       results["sg-neg15"]["full"]["total"] > results["sg-neg5"]["full"]["total"]))
    if claims:
        L += ["", "Paper's claims:"] + [f"  {c:66s} {'REPRODUCED' if ok else 'NOT reproduced'}" for c, ok in claims]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("reproduce")
    sp.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    sp.add_argument("--epochs", type=int, default=3)
    sp.add_argument("--dim", type=int, default=300)
    sp.add_argument("--batch", type=int, default=1024, help="pairs per batched SGD step")
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs")
    out.mkdir(exist_ok=True)
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    if args.cmd == "reproduce":
        words = load_text8(Path("data"))
        vocab = Vocab(words)
        corpus = vocab.encode(words)
        sections = load_questions(Path("data"))
        print(f"text8: {len(words):,} words, vocabulary {len(vocab):,}")
        (out / "vocab.txt").write_text("\n".join(vocab.words))
        for name in args.runs:
            cfg = RUNS[name]
            print(f"== {name}: {cfg}")
            vectors, info = train(corpus, vocab.counts, dim=args.dim, epochs=args.epochs, batch=args.batch,
                                  device=args.device, seed=args.seed, **cfg)
            torch.save(vectors, out / f"{name}.pt")
            results[name] = {**cfg, **info, "full": evaluate(vectors, vocab, sections),
                             "top30k": evaluate(vectors, vocab, sections, restrict=30000)}
            print(f"   {info['seconds'] / 60:.1f} min  full {results[name]['full']}  top30k {results[name]['top30k']}")
            results_file.write_text(json.dumps(results, indent=2))
    print(report(results))


if __name__ == "__main__":
    main()
