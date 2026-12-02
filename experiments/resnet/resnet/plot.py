"""Redraw Figs. 1, 6 and 7 from our runs: dashed lines are training error, solid lines test error."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {20: "#d29922", 32: "#2da44e", 44: "#cf222e", 56: "#0969da", 110: "#8250df", 1202: "#57606a"}


def _history(runs: Path) -> dict[str, list[dict]]:
    return {p.parent.name: [json.loads(line) for line in p.read_text().splitlines()]
            for p in runs.glob("*/history.jsonl")}


def _curves(ax, hist: dict, names: list[str], title: str, train: bool = True, test: bool = True) -> bool:
    drawn, top = False, 20.0
    for name in names:
        if name not in hist:
            continue
        depth = int("".join(c for c in name.split("_")[0] if c.isdigit()))
        x = [h["iter"] / 1e4 for h in hist[name]]
        color = COLORS.get(depth, "#000000")
        series = [k for k, on in (("train_err", train), ("test_err", test)) if on]
        for key in series:
            values = [h[key] for h in hist[name]]
            top = max(top, max(values[len(values) // 4:]))
            ax.plot(x, values, "--" if key == "train_err" else "-", color=color,
                    linewidth=1 if key == "train_err" else 2,
                    label=f"{name} {'train' if key == 'train_err' else 'test'}")
        drawn = True
    # The paper's figures use 0-20%; widen only when a curve would be cut off.
    ax.set(title=title, xlabel="iter. (1e4)", ylabel="error (%)", ylim=(0, min(100, top * 1.05)))
    ax.grid(alpha=0.3)
    if drawn:
        ax.legend(fontsize=8)
    return drawn


def plot_all(runs: Path) -> list[Path]:
    runs = Path(runs)
    hist = _history(runs)
    figdir = runs / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    saved = []

    if {"plain20", "plain56"} <= hist.keys():
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
        _curves(a, hist, ["plain20", "plain56"], "Fig. 1: training error (plain)", test=False)
        _curves(b, hist, ["plain20", "plain56"], "Fig. 1: test error (plain)", train=False)
        saved.append(_save(fig, figdir / "fig1.png"))

    panels = [(n, t) for n, t in (
        ([f"plain{d}" for d in (20, 32, 44, 56)], "Fig. 6 left: plain"),
        ([f"resnet{d}" for d in (20, 32, 44, 56, 110)], "Fig. 6 middle: ResNet"),
        (["resnet110", "resnet1202"], "Fig. 6 right: 110 vs 1202 layers")) if any(x in hist for x in n)]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
        for ax, (names, title) in zip(axes[0], panels):
            _curves(ax, hist, names, title)
        saved.append(_save(fig, figdir / "fig6.png"))

    results = {p.parent.name: json.loads(p.read_text()) for p in runs.glob("*/results.json")}
    names = [n for n in ("plain20", "plain56", "resnet20", "resnet56", "resnet110") if n in results]
    if names:
        fig, (a, b) = plt.subplots(2, 1, figsize=(8, 7))
        for name in names:
            std = results[name]["responses"]
            style = "-" if name.startswith("resnet") else ":"
            depth = results[name]["depth"]
            a.plot(range(1, len(std) + 1), std, style, color=COLORS[depth], label=name)
            b.plot(range(1, len(std) + 1), sorted(std, reverse=True), style, color=COLORS[depth], label=name)
        a.set(title="Fig. 7: std of layer responses (original order)", xlabel="layer index", ylabel="std")
        b.set(title="Fig. 7: sorted by magnitude", xlabel="layer index (sorted)", ylabel="std")
        for ax in (a, b):
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        saved.append(_save(fig, figdir / "fig7.png"))
    return saved


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
