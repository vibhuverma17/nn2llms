"""Print every result in the paper next to ours, and check each claim the paper makes."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from resnet.paper import (GROUPS, NOT_REPRODUCED, PLAIN_DEPTHS, RESNET110_SEEDS, RESNET_DEPTHS,
                          TABLE6_OTHERS, TABLE6_RESNET, TABLE6_RESNET110_MEAN_STD)


def load_results(runs: Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in Path(runs).glob("*/results.json")}


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def _mean_response(r: dict) -> float:
    return statistics.fmean(r["responses"])


def _monotonic(values: list[float], rising: bool) -> bool:
    return all((b > a) if rising else (b < a) for a, b in zip(values, values[1:]))


# (source, claim, runs needed, check)
CLAIMS = [
    ("Fig. 1", "plain-56 has higher training error than plain-20", ["plain20", "plain56"],
     lambda r: r["plain56"]["train_err"] > r["plain20"]["train_err"]),
    ("Fig. 1", "plain-56 has higher test error than plain-20", ["plain20", "plain56"],
     lambda r: r["plain56"]["test_err"] > r["plain20"]["test_err"]),
    ("Fig. 6", "plain nets: training error rises with depth 20 -> 56", [f"plain{d}" for d in PLAIN_DEPTHS],
     lambda r: _monotonic([r[f"plain{d}"]["train_err"] for d in PLAIN_DEPTHS], rising=True)),
    ("Fig. 6", "ResNets: test error falls with depth 20 -> 110", [f"resnet{d}" for d in RESNET_DEPTHS],
     lambda r: _monotonic([r[f"resnet{d}"]["test_err"] for d in RESNET_DEPTHS], rising=False)),
    ("Sec. 4.2", "ResNet-56 has lower training error than plain-56", ["plain56", "resnet56"],
     lambda r: r["resnet56"]["train_err"] < r["plain56"]["train_err"]),
    ("Fig. 6", "plain-110 error is above 60%", ["plain110"],
     lambda r: r["plain110"]["test_err"] > 60),
    ("Sec. 4.2", "ResNet-1202 reaches training error below 0.1%", ["resnet1202"],
     lambda r: r["resnet1202"]["train_err"] < 0.1),
    ("Sec. 4.2", "ResNet-1202 tests worse than ResNet-110 (overfitting)", ["resnet110", "resnet1202"],
     lambda r: r["resnet1202"]["test_err"] > r["resnet110"]["test_err"]),
    ("Fig. 7", "ResNets have smaller layer responses than plain nets", ["plain20", "resnet20", "plain56", "resnet56"],
     lambda r: all(_mean_response(r[f"resnet{d}"]) < _mean_response(r[f"plain{d}"]) for d in (20, 56))),
    ("Fig. 7", "deeper ResNets have smaller responses (20 > 56 > 110)", ["resnet20", "resnet56", "resnet110"],
     lambda r: _monotonic([_mean_response(r[f"resnet{d}"]) for d in (20, 56, 110)], rising=False)),
]


def format_report(runs: Path) -> str:
    runs = Path(runs)
    res = load_results(runs)
    out = [f"ResNet CIFAR-10 replication report: {runs.resolve()}",
           "Error rates in %. Training error: last 1,000 iterations (augmented batches). Test error: 10k test set."]
    if not res:
        out.append("No finished runs yet. Start with: uv run python run.py reproduce --experiments fig1")
    elif any(r["fake_data"] for r in res.values()):
        out.append("!! SYNTHETIC DATA: these runs only check the pipeline; the numbers mean nothing.")

    fmt = lambda v: "—" if v is None else f"{v:.2f}"
    rows = []
    for depth, params, err in TABLE6_RESNET:
        r = res.get(f"resnet{depth}")
        ours_params = f"{r['params'] / 1e6:.2f}M" if r else "—"
        ours = fmt(r["test_err"]) if r else f"not run yet (resnet{depth})"
        if depth == 110:
            seeds = [res[n]["test_err"] for n in RESNET110_SEEDS if n in res]
            mean, std = TABLE6_RESNET110_MEAN_STD
            paper = f"{err} ({mean}±{std})"
            if len(seeds) > 1:
                ours = f"{min(seeds):.2f} ({statistics.fmean(seeds):.2f}±{statistics.stdev(seeds):.2f}, {len(seeds)} runs)"
        else:
            paper = f"{err}"
        rows.append([f"ResNet-{depth}", f"{params}M", ours_params, paper, ours])
    rows += [[name, "", "", err, "n/a: another method"] for name, err in TABLE6_OTHERS]
    out += ["", "Table 6: CIFAR-10 test error",
            _table(["Model", "Params (paper)", "Params (ours)", "Paper", "Ours"], rows)]

    rows = []
    for d in (*PLAIN_DEPTHS, 110):
        p, q = res.get(f"plain{d}"), res.get(f"resnet{d}")
        rows.append([str(d),
                     f"{fmt(p['train_err'])} / {fmt(p['test_err'])}" if p else "not run yet",
                     f"{fmt(q['train_err'])} / {fmt(q['test_err'])}" if q else "not run yet"])
    out += ["", "Figs. 1 and 6: plain vs residual at equal depth and parameters (train / test error, ours;"
            " the paper gives these only as curves)", _table(["Depth", "Plain", "ResNet"], rows)]

    rows = []
    for source, claim, needed, check in CLAIMS:
        missing = [n for n in needed if n not in res]
        verdict = f"not run yet ({', '.join(missing)})" if missing else ("REPRODUCED" if check(res) else "NOT reproduced")
        rows.append([source, claim, verdict])
    out += ["", "Claims in the paper", _table(["Source", "Claim", "Ours"], rows)]

    rows = [[name, f"{_mean_response(r):.3f}", f"{max(r['responses']):.3f}"]
            for name, r in sorted(res.items())]
    if rows:
        out += ["", "Fig. 7: std of layer responses (after BN, before ReLU/addition), test set",
                _table(["Run", "Mean std", "Max std"], rows)]

    rows = [[s, m, metric, value, f"n/a: {why}"] for s, m, metric, value, why in NOT_REPRODUCED]
    out += ["", "ImageNet and detection results (paper only)",
            _table(["Source", "Model", "Metric", "Paper", "Ours"], rows)]
    out += ["", f"Experiment groups: {', '.join(f'{k} ({len(v)} runs)' for k, v in GROUPS.items())}"]
    return "\n".join(out)
