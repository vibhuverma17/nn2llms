"""Print every result in the paper next to ours."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from alexnet.paper import ABLATIONS, BASELINES, ENSEMBLE, REPORTED


def load_results(runs: Path) -> dict[str, dict]:
    results = {p.parent.name: json.loads(p.read_text()) for p in runs.glob("*/results.json")}
    if (runs / "ensemble5.json").exists():
        results["ensemble5"] = json.loads((runs / "ensemble5.json").read_text())
    return results


def _pair(a: float | None, b: float | None) -> str:
    fmt = lambda v: "  —  " if v is None else f"{v:5.1f}"
    return f"{fmt(a)} / {fmt(b)}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def format_report(runs: Path) -> str:
    runs = Path(runs)
    results = load_results(runs)
    ten = {name: r["ten_crop"] for name, r in results.items()}
    out = [f"AlexNet replication report: {runs.resolve()}",
           "Error rates in %, top-1 / top-5. Ours: validation set, 10-patch test (Sec. 4.1)."]

    if not results:
        out.append("No finished runs yet. Train with `uv run python run.py reproduce`.")
    else:
        data = yaml.safe_load((runs / next(iter(results)) / "config.yaml").read_text())
        if data["data"]["dataset"] == "fake":
            out.append("!! SYNTHETIC DATA: these runs only check the pipeline; the numbers mean nothing.")
        elif data["model"]["num_classes"] != 1000:
            out.append("!! Not ILSVRC-2012: our numbers are on a different dataset and not comparable.")

    rows = []
    for r in REPORTED:
        ours = ten.get(r.experiment) if r.experiment else None
        if ours:
            status = _pair(ours["top1_err"], ours["top5_err"])
        elif r.experiment:
            members = " + ".join(ENSEMBLE) if r.experiment == "ensemble5" else r.experiment
            status = f"not run yet ({members})"
        else:
            status = f"n/a: {r.why_not}"
        rows.append([r.source, r.model, r.split, _pair(r.top1, r.top5), status])
    out += ["", "Reported results",
            _table(["Source", "Model", "Split", "Paper", "Ours"], rows)]

    rows = []
    for a in ABLATIONS:
        base, without = ten.get("main"), ten.get(a.without)
        if base and without:
            ours = _pair(without["top1_err"] - base["top1_err"], without["top5_err"] - base["top5_err"])
        else:
            ours = f"not run yet (main, {a.without})"
        rows.append([a.source, a.feature, _pair(a.top1_reduction, a.top5_reduction), ours, a.note])
    out += ["", "Ablations: error reduction from each feature (error without it minus error with it)",
            _table(["Source", "Feature", "Paper", "Ours", "Note"], rows)]

    rows = []
    for name, desc in BASELINES:
        base, other = ten.get("main"), ten.get(name)
        if base and other:
            ours = _pair(other["top1_err"] - base["top1_err"], other["top5_err"] - base["top5_err"])
            rows.append([desc, _pair(other["top1_err"], other["top5_err"]), ours])
        else:
            rows.append([desc, f"not run yet (main, {name})", ""])
    out += ["", "Baselines (not in the paper): error, and how much higher it is than AlexNet's (main)",
            _table(["Baseline", "Error", "Minus AlexNet"], rows)]

    rows = [[name, _pair(r["centre"]["top1_err"], r["centre"]["top5_err"]),
             _pair(r["ten_crop"]["top1_err"], r["ten_crop"]["top5_err"])]
            for name, r in sorted(results.items())]
    if rows:
        out += ["", "All runs: centre patch vs 10 patches (paper, ILSVRC-2010 test: 39.0/18.3 vs 37.5/17.0)",
                _table(["Run", "Centre", "10-patch"], rows)]
    return "\n".join(out)
