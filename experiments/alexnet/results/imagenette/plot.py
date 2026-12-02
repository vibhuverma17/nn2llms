"""Draw the Imagenette learning curves from the runs' metrics.jsonl files.

    uv run --with matplotlib python results/imagenette/plot.py [RUNS_DIR]

RUNS_DIR defaults to this folder. Writes curves.png next to this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
RUNS = [  # (run, label, colour)
    ("main", "AlexNet (paper recipe)", "#0969da"),
    ("one_gpu", "one-GPU net, half the kernels", "#8250df"),
    ("no_overlap", "no overlapping pooling", "#cf222e"),
    ("no_lrn", "no LRN", "#d29922"),
    ("no_pca", "no PCA colour noise", "#2da44e"),
    ("no_dropout", "no dropout", "#bc4c00"),
    ("lenet5", "LeNet-5 baseline", "#57606a"),
]


def history(runs: Path, name: str) -> list[dict] | None:
    path = runs / name / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None


def main() -> None:
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, label, color in RUNS:
        h = history(runs, name)
        if h:
            a.plot([r["epoch"] + 1 for r in h], [r["val"]["top1_err"] for r in h],
                   color=color, linewidth=2.2 if name == "main" else 1.3, label=label)
    a.set(title="Validation top-1 error", xlabel="epoch", ylabel="error (%)", ylim=(0, 100))

    for name, label, color in [r for r in RUNS if r[0] in ("main", "no_dropout")]:
        h = history(runs, name)
        if h:
            x = [r["epoch"] + 1 for r in h]
            a_train = [100 - r["train"]["top1"] for r in h]
            b.plot(x, a_train, "--", color=color, linewidth=1.3, label=f"{label}: train")
            b.plot(x, [r["val"]["top1_err"] for r in h], "-", color=color, linewidth=2, label=f"{label}: validation")
    b.set(title="Dropout and overfitting: train vs validation error", xlabel="epoch",
          ylabel="top-1 error (%)", ylim=(0, 100))

    for ax in (a, b):
        ax.axvline(30, color="#999", linewidth=0.8, linestyle=":")
        ax.axvline(45, color="#999", linewidth=0.8, linestyle=":")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "curves.png", dpi=120)
    print(HERE / "curves.png")


if __name__ == "__main__":
    main()
