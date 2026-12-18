"""Devlin et al. (2018), "BERT: Pre-training of Deep Bidirectional Transformers for Language
Understanding": fine-tune the released BERT-base on five GLUE tasks (Table 1, dev scores), check what
pre-training is worth, and compare fine-tuning with frozen features for NER (Table 7).

    uv run python run.py glue                 # 5 tasks x 4 learning rates, plus no-pre-training baselines
    uv run python run.py ner                  # fine-tuning, then the 6 feature-based variants
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bert import glue as glue_mod
from bert import ner as ner_mod
from bert.data import GLUE, load_conll2003, load_glue

# Table 1 (GLUE test server) for BERT-base, and dev scores where the paper gives them (Tables 5 and 6).
PAPER_TEST = {"rte": 66.4, "mrpc": 88.9, "stsb": 85.8, "cola": 52.1, "sst2": 93.5}
PAPER_DEV = {"mrpc": 86.7, "sst2": 92.7}   # Table 5 BERT-base (Table 6 gives SST-2 92.9); MRPC dev is accuracy
METRIC = {"rte": "accuracy", "mrpc": "F1 (accuracy)", "stsb": "Spearman", "cola": "Matthews corr.", "sst2": "accuracy"}
# Table 7: CoNLL-2003 NER dev F1, BERT-base, averaged over 5 restarts
PAPER_NER = {"finetune": (96.4, 92.4), "embeddings": 91.0, "second_to_last": 95.6, "last": 94.9,
             "weighted_sum_last_four": 95.9, "concat_last_four": 96.1, "weighted_sum_all_12": 95.5}
LRS = [5e-5, 4e-5, 3e-5, 2e-5]


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def report(res: dict) -> str:
    L = ["Devlin et al. (2018) replication report: BERT-base (uncased for GLUE, cased for NER)", "",
         "GLUE: fine-tuning, batch 32, 3 epochs, best of 4 learning rates on dev (Sec. 4.1)",
         f"{'Task':6s} {'Metric':15s} {'Paper test':>10s} {'Paper dev':>10s} {'Ours dev':>9s} {'best lr':>8s}"
         f"  {'all lrs (dev)':28s} {'no pre-training':>15s}"]
    for task in GLUE:
        runs = res.get("glue", {}).get(task, {})
        pre = {k: v for k, v in runs.items() if not k.startswith("scratch")}
        if pre:
            best = max(pre.values(), key=lambda r: r["main"])
            ours = f"{best['main']:9.1f} {best['lr']:8.0e}"
            if task == "mrpc":
                ours = f"{best['dev']['f1']:5.1f} ({best['dev']['accuracy']:.1f})"[:9].rjust(9) + f" {best['lr']:8.0e}"
            all_lrs = " ".join(f"{pre[k]['main']:.1f}" for k in sorted(pre, key=float, reverse=True))
        else:
            ours, all_lrs = f"{'not run':>9s} {'':8s}", ""
        scratch = runs.get("scratch")
        dev = f"{PAPER_DEV[task]:10.1f}" if task in PAPER_DEV else f"{'—':>10s}"
        L.append(f"{task:6s} {METRIC[task]:15s} {PAPER_TEST[task]:10.1f} {dev} {ours}  {all_lrs:28s} "
                 f"{(f'{scratch['main']:.1f}' if scratch else '—'):>15s}")
    if "mrpc" in res.get("glue", {}):
        L.append("  (paper dev for MRPC is accuracy; ours shows F1 then accuracy)")
    ner = res.get("ner", {})
    L += ["", "CoNLL-2003 NER (Table 7): dev F1 (test F1)", f"{'System':28s} {'Paper':>14s} {'Ours':>16s}"]
    ft = ner.get("finetune")
    L.append(f"{'Fine-tuning':28s} {'96.4 (92.4)':>14s} "
             f"{(f'{ft['dev_f1']:.1f} ({ft['test_f1']:.1f})' if ft else 'not run'):>16s}")
    for v in ner_mod.FEATURES:
        r = ner.get(v)
        L.append(f"{'Feature: ' + v:28s} {PAPER_NER[v]:14.1f} "
                 f"{(f'{r['dev_f1']:.1f} ({r['test_f1']:.1f})' if r else 'not run'):>16s}")
    claims = []
    g = res.get("glue", {})
    if all(t in g for t in GLUE):
        pairs = [(t, max(v["main"] for k, v in g[t].items() if not k.startswith("scratch"))) for t in GLUE]
        claims.append(("Fine-tuned BERT-base is within 3 points of the paper on every task",
                       all(abs(s - (PAPER_DEV.get(t, PAPER_TEST[t]) if t != "mrpc" else PAPER_TEST[t])) < 3 or
                           s > PAPER_TEST[t] for t, s in pairs)))
    if any("scratch" in v for v in g.values()):
        claims.append(("Pre-training is what matters: the same network from scratch is far worse",
                       all(max(v["main"] for k, v in runs.items() if not k.startswith("scratch")) - runs["scratch"]["main"] > 5
                           for runs in g.values() if "scratch" in runs)))
    feat = {k: v for k, v in ner.items() if k in ner_mod.FEATURES}
    if ft and len(feat) == len(ner_mod.FEATURES):
        best = max(feat.values(), key=lambda r: r["dev_f1"])
        claims.append(("Concat-last-four is the best feature-based variant", best["variant"] == "concat_last_four"))
        claims.append(("Best feature-based variant is within ~1 F1 of fine-tuning", ft["dev_f1"] - best["dev_f1"] < 1.0))
        claims.append(("Embeddings alone are clearly the worst", min(feat.values(), key=lambda r: r["dev_f1"])["variant"] == "embeddings"))
    if claims:
        L += ["", "Paper's claims:"] + [f"  {c:72s} {'REPRODUCED' if ok else 'NOT reproduced'}" for c, ok in claims]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("glue")
    g.add_argument("--tasks", nargs="+", default=list(GLUE), choices=list(GLUE))
    g.add_argument("--lrs", nargs="+", type=float, default=LRS)
    g.add_argument("--scratch", nargs="*", default=["mrpc", "sst2"], help="tasks to also train from random init")
    g.add_argument("--epochs", type=int, default=3)
    g.add_argument("--seed", type=int, default=0)
    n = sub.add_parser("ner")
    n.add_argument("--variants", nargs="*", default=list(ner_mod.FEATURES))
    n.add_argument("--skip-finetune", action="store_true")
    n.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()

    out = Path("runs")
    out.mkdir(exist_ok=True)
    f = out / "results.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    save = lambda: f.write_text(json.dumps(res, indent=2))
    dev = device()
    if args.cmd == "glue":
        for task in args.tasks:
            data = load_glue(task)
            print(f"== {task}: {len(data['train']):,} train, {len(data['dev']):,} dev")
            runs = res.setdefault("glue", {}).setdefault(task, {})
            for lr in args.lrs:
                if str(lr) in runs:
                    continue
                print(f"  lr {lr:.0e}")
                runs[str(lr)] = glue_mod.finetune(task, data, name="bert-base-uncased", lr=lr, epochs=args.epochs,
                                                  batch=32, device=dev, seed=args.seed)
                save()
            if task in (args.scratch or []) and "scratch" not in runs:
                lr = max((v for k, v in runs.items() if not k.startswith("scratch")), key=lambda r: r["main"])["lr"]
                print(f"  no pre-training (random init), lr {lr:.0e}")
                runs["scratch"] = glue_mod.finetune(task, data, name="bert-base-uncased", lr=lr, epochs=args.epochs,
                                                    batch=32, device=dev, seed=args.seed, pretrained=False)
                save()
    elif args.cmd == "ner":
        data = load_conll2003(Path("data"))
        ner = res.setdefault("ner", {})
        if not args.skip_finetune and "finetune" not in ner:
            print("== NER fine-tuning (bert-base-cased)")
            ner["finetune"] = ner_mod.finetune(data, name="bert-base-cased", lr=5e-5, epochs=4, batch=32,
                                               device=dev, seed=args.seed)
            save()
        if args.variants:
            feats = ner_mod.extract(data, name="bert-base-cased", device=dev, out=out / "ner_features")
            for v in args.variants:
                if v in ner:
                    continue
                print(f"== NER feature-based: {v}")
                ner[v] = ner_mod.feature_based(data, feats, v, lr=1e-3, epochs=10, batch=32, device=dev, seed=args.seed)
                save()
    print(report(res))


if __name__ == "__main__":
    main()
