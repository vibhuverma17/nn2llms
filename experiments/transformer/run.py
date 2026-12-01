"""Vaswani et al. (2017), "Attention Is All You Need": the Transformer on WMT'14 English->German.

    uv run python run.py reproduce --preset mac                        # base model, laptop scale
    uv run python run.py reproduce --preset base                       # the paper's base model (8-GPU-class)
    uv run python run.py reproduce --preset mac --experiments table3   # every Table 3 variant
    uv run python run.py reproduce --preset mac --experiments A-h1 E-learned
    uv run python run.py evaluate base --preset mac --limit 300        # quick partial BLEU
    uv run python run.py report --preset mac
Experiments: base, big, and the Table 3 rows A-h1 ... E-learned (see transformer/config.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformer.config import PRESETS, TABLE3, make_config
from transformer.data import PAD, load
from transformer.evaluate import bleu, load_model
from transformer.train import dev_perplexity, select_device, train

# Table 2: BLEU on newstest2014, and training cost in FLOPs.
TABLE2 = [("ByteNet", "23.75", "", ""), ("Deep-Att + PosUnk", "", "39.2", "1.0e20 (En-Fr)"),
          ("GNMT + RL", "24.6", "39.92", "2.3e19 / 1.4e20"), ("ConvS2S", "25.16", "40.46", "9.6e18 / 1.5e20"),
          ("MoE", "26.03", "40.56", "2.0e19 / 1.2e20"), ("Deep-Att + PosUnk Ensemble", "", "40.4", "8.0e20 (En-Fr)"),
          ("GNMT + RL Ensemble", "26.30", "41.16", "1.8e20 / 1.1e21"), ("ConvS2S Ensemble", "26.36", "41.29", "7.7e19 / 1.2e21"),
          ("Transformer (base)", "27.3", "38.1", "3.3e18"), ("Transformer (big)", "28.4", "41.8", "2.3e19")]


def report(results: dict, preset: str) -> str:
    fmt = lambda v, f="{:.2f}": f.format(v) if v is not None else "—"
    lines = [f"Vaswani et al. (2017) replication report ({preset} preset)", "",
             "Table 2: BLEU on newstest2014 (English->German; ours use averaged checkpoints)",
             f"{'Model':28s} {'EN-DE':>7s} {'EN-FR':>7s} {'Cost (FLOPs)':>17s}   Ours EN-DE (tokenized / sacreBLEU)"]
    for name, de, fr, cost in TABLE2:
        key = {"Transformer (base)": "base", "Transformer (big)": "big"}.get(name)
        r = results.get(key, {}) if key else {}
        ours = (f"{fmt(r.get('test_bleu'))} / {fmt(r.get('test_sacrebleu'))}" if r.get("test_bleu") is not None
                else ("not run yet" if key else "n/a: another system"))
        lines.append(f"{name:28s} {de:>7s} {fr:>7s} {cost:>17s}   {ours}")
    lines += ["", "Table 3: variations, on newstest2013 (dev), no checkpoint averaging",
              f"{'Row':10s} {'Paper PPL':>9s} {'BLEU':>6s} {'Params':>7s}   {'Ours PPL':>8s} {'BLEU':>6s} {'Params':>7s}"]
    for name, (_, (ppl, b, params)) in TABLE3.items():
        r = results.get(name, {})
        lines.append(f"{name:10s} {ppl:9.2f} {b:6.1f} {fmt(params, '{}M'):>7s}   {fmt(r.get('dev_ppl')):>8s} "
                     f"{fmt(r.get('dev_bleu'), '{:.1f}'):>6s} {fmt(r.get('params'), '{:.0f}M'):>7s}")
    if "A-h1" in results and "base" in results:
        ok = results["A-h1"]["dev_bleu"] < results["base"]["dev_bleu"]
        lines.append(f"\nPaper: single-head attention is ~0.9 BLEU worse than the best setting. Ours: "
                     f"{results['A-h1']['dev_bleu']:.1f} vs {results['base']['dev_bleu']:.1f}  "
                     f"{'REPRODUCED' if ok else 'NOT reproduced'}")
    if "E-learned" in results and "base" in results:
        gap = abs(results["E-learned"]["dev_bleu"] - results["base"]["dev_bleu"])
        lines.append(f"Paper: learned positions give nearly identical results (25.7 vs 25.8). Ours: gap {gap:.1f} BLEU")
    lines += ["", "Not reproduced: English-French (36M pairs, 32k word-pieces; same code with a different dataset) and "
                  "English constituency parsing (Table 4: Penn Treebank WSJ is licensed by the LDC)."]
    if preset != "base":
        lines.append(f"Note: the {preset} preset shrinks model, data and steps; compare directions, not exact numbers.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("reproduce", "evaluate", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--preset", default="mac", choices=list(PRESETS))
        sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
        if name == "evaluate":
            sp.add_argument("experiment", choices=list(TABLE3))
        if name == "reproduce":
            sp.add_argument("--experiments", nargs="+", default=["base"], help="names, or 'table3' for every row")
        if name in ("reproduce", "evaluate"):
            sp.add_argument("--limit", type=int, default=0, help="BLEU on the first N sentences only")
    args = p.parse_args()

    out = Path("runs") / args.preset
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    names = {"reproduce": [n for e in getattr(args, "experiments", []) for n in (TABLE3 if e == "table3" else [e])],
             "evaluate": [getattr(args, "experiment", None)], "report": []}[args.cmd]
    if unknown := [n for n in names if n not in TABLE3]:
        raise SystemExit(f"Unknown experiment(s): {unknown}")
    for name in names:
        cfg = make_config(args.preset, [*TABLE3[name][0], f"output_dir={out}", *args.set])
        if args.cmd == "reproduce":
            print(f"== training {name}")
            train(cfg, name)
        print(f"== evaluating {name}")
        device = select_device(cfg.device)
        data, text, bpe = load(cfg)
        pad = bpe.token_to_id(PAD)
        last = load_model(cfg, out / name, bpe.get_vocab_size(), pad, device, average=1)
        r = {"params": sum(q.numel() for q in last.parameters()) / 1e6,
             "dev_ppl": dev_perplexity(last, data["valid"], pad, bpe.token_to_id("<s>"), device, cfg.micro_tokens),
             "dev_bleu": bleu(last, data["valid"], text["valid"], bpe, cfg, device, args.limit)["bleu"]}
        if name in ("base", "big"):
            averaged = load_model(cfg, out / name, bpe.get_vocab_size(), pad, device, average=cfg.average_last)
            test = bleu(averaged, data["test"], text["test"], bpe, cfg, device, args.limit)
            r.update(test_bleu=test["bleu"], test_sacrebleu=test["sacrebleu"], samples=test["samples"])
        results[name] = r
        out.mkdir(parents=True, exist_ok=True)
        results_file.write_text(json.dumps(results, indent=2))
    print(report(results, args.preset))


if __name__ == "__main__":
    main()
