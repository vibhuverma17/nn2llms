"""Reimers & Gurevych (2019), "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks":
averaged BERT vectors and the [CLS] vector make poor sentence embeddings; fine-tuning BERT as a siamese
network on NLI fixes that (Table 1), and further training on STSb helps more (Table 2).

    uv run python run.py baselines     # untrained BERT (mean, CLS) and averaged word2vec vectors, ~5 min
    uv run python run.py nli           # SBERT-NLI-base: one epoch over SNLI + MultiNLI (several hours on a GPU)
    uv run python run.py stsb          # Table 2: STSb regression from BERT, and from our SBERT-NLI
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from sbert.data import STS, load_nli, load_sts
from sbert.model import SentenceEncoder
from sbert.train import sts_spearman, train_nli, train_sts

# Table 1: Spearman ρ × 100, cosine similarity, no STS training data used.
PAPER_T1 = {
    "Avg. GloVe embeddings": [55.14, 70.66, 59.73, 68.25, 63.66, 58.02, 53.76, 61.32],
    "Avg. BERT embeddings": [38.78, 57.98, 57.98, 63.15, 61.06, 46.35, 58.40, 54.81],
    "BERT CLS-vector": [20.16, 30.01, 20.09, 36.88, 38.08, 16.50, 42.63, 29.19],
    "SBERT-NLI-base": [70.97, 76.53, 73.19, 79.09, 74.30, 77.03, 72.91, 74.89],
}
# Table 2: STSb test, mean ± std over 10 seeds.
PAPER_T2 = {"SBERT-STSb-base": (84.67, 0.19), "SBERT-NLI-STSb-base": (85.35, 0.17)}


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def evaluate_all(model) -> dict:
    scores = {name: sts_spearman(model, load_sts(name)) for name in STS}
    scores["Avg."] = float(np.mean(list(scores.values())))
    return scores


class AvgWordVectors:
    """Average of word vectors, the paper's 'Avg. GloVe' baseline, here with our own word2vec vectors
    from the word2vec experiment (text8 is lower-case letters only, so words are matched the same way)."""

    def __init__(self, vectors: torch.Tensor, words: list[str]) -> None:
        self.v, self.index = vectors, {w: i for i, w in enumerate(words)}

    def encode(self, sentences: list[str]) -> torch.Tensor:
        out = []
        for s in sentences:
            ids = [self.index[w] for w in re.findall(r"[a-z]+", s.lower()) if w in self.index]
            out.append(self.v[ids].mean(0) if ids else torch.zeros(self.v.shape[1]))
        return torch.stack(out)


def report(res: dict) -> str:
    cols = list(STS) + ["Avg."]
    L = ["Reimers & Gurevych (2019) replication report: Spearman ρ × 100 of cosine similarity", "",
         "Table 1 (no STS training data)", f"{'Model':34s} " + " ".join(f"{c:>7s}" for c in cols)]
    rows = [("Avg. GloVe embeddings", None), ("Avg. BERT embeddings", "avg_bert"), ("BERT CLS-vector", "cls_bert"),
            ("SBERT-NLI-base", "sbert_nli")]
    for paper_name, key in rows:
        L.append(f"{paper_name + ' (paper)':34s} " + " ".join(f"{x:7.2f}" for x in PAPER_T1[paper_name]))
        if key and key in res:
            L.append(f"{'  ours':34s} " + " ".join(f"{res[key][c]:7.2f}" for c in cols))
    if "avg_word2vec" in res:
        L.append(f"{'Avg. word2vec, text8 (ours, extra)':34s} " + " ".join(f"{res['avg_word2vec'][c]:7.2f}" for c in cols))
    if "sbert_nli" in res and "nli_info" in res:
        i = res["nli_info"]
        L.append(f"  SBERT-NLI trained on {i['pairs']:,} pairs ({i['seconds'] / 3600:.1f} h)")
    L += ["", "Table 2: STSb test after training on STSb (regression objective, 4 epochs, one seed)",
          f"{'Model':24s} {'Paper':>14s} {'Ours':>8s}"]
    for name, key in (("SBERT-STSb-base", "sbert_stsb"), ("SBERT-NLI-STSb-base", "sbert_nli_stsb")):
        m, s = PAPER_T2[name]
        L.append(f"{name:24s} {m:8.2f} ± {s:.2f} {(f'{res[key]:8.2f}' if key in res else 'not run'):>8s}")
    claims = []
    if {"avg_bert", "cls_bert", "sbert_nli"} <= res.keys():
        claims += [("Avg. BERT embeddings are poor; the CLS vector is even worse",
                    res["cls_bert"]["Avg."] < res["avg_bert"]["Avg."] < 65),
                   ("SBERT-NLI beats averaged BERT by a wide margin (> 15 points on average)",
                    res["sbert_nli"]["Avg."] - res["avg_bert"]["Avg."] > 15),
                   ("SBERT-NLI is within 3 points of the paper on average",
                    abs(res["sbert_nli"]["Avg."] - PAPER_T1["SBERT-NLI-base"][-1]) < 3)]
    if {"sbert_stsb", "sbert_nli_stsb"} <= res.keys():
        claims.append(("NLI first, then STSb, beats STSb alone", res["sbert_nli_stsb"] > res["sbert_stsb"]))
    if claims:
        L += ["", "Paper's claims:"] + [f"  {c:72s} {'REPRODUCED' if ok else 'NOT reproduced'}" for c, ok in claims]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines")
    b.add_argument("--word2vec", default="../word2vec/runs/sg-neg5.pt", help="vectors from the word2vec experiment")
    n = sub.add_parser("nli")
    n.add_argument("--fraction", type=float, default=1.0, help="share of the ~943k NLI pairs to train on")
    n.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("stsb")
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs")
    out.mkdir(exist_ok=True)
    f = out / "results.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    save = lambda: f.write_text(json.dumps(res, indent=2))
    dev = device()
    if args.cmd == "baselines":
        enc = SentenceEncoder().to(dev)
        res["avg_bert"] = evaluate_all(enc)
        enc.pooling = "cls"
        res["cls_bert"] = evaluate_all(enc)
        w2v = Path(args.word2vec)
        if w2v.exists():
            words = (w2v.parent / "vocab.txt").read_text().split("\n")
            res["avg_word2vec"] = evaluate_all(AvgWordVectors(torch.load(w2v), words))
        save()
    elif args.cmd == "nli":
        pairs = load_nli(args.seed)
        pairs = pairs[:int(len(pairs) * args.fraction)]
        print(f"== SBERT-NLI-base: {len(pairs):,} pairs")
        enc = SentenceEncoder().to(dev)
        info = train_nli(enc, pairs, seed=args.seed, dev=load_sts("STSb", "validation"),
                         checkpoint=out / "nli-checkpoint.pt")
        enc.bert.save_pretrained(out / "sbert-nli")
        enc.tok.save_pretrained(out / "sbert-nli")
        res["nli_info"] = info
        res["sbert_nli"] = evaluate_all(enc)
        save()
    elif args.cmd == "stsb":
        train, dev_set, test = (load_sts("STSb", s) for s in ("train", "validation", "test"))
        for key, start in (("sbert_stsb", "bert-base-uncased"), ("sbert_nli_stsb", str(out / "sbert-nli"))):
            if key in res or not Path(start).exists() and start != "bert-base-uncased":
                continue
            print(f"== {key} from {start}")
            enc = SentenceEncoder(start).to(dev)
            res[key + "_info"] = train_sts(enc, train, seed=args.seed, dev=dev_set)
            res[key] = sts_spearman(enc, test)
            save()
    print(report(res))


if __name__ == "__main__":
    main()
