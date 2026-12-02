"""Validation F1 per epoch for the five taggers, chunking and NER.

uv run --with matplotlib python results/senna/plot.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).parent
results = json.loads((here / "results.json").read_text())
kinds = ["crf", "lstm", "lstm-crf", "bilstm", "bilstm-crf"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (task, title) in zip(axes, [("chunking", "Chunking (CoNLL-2000)"), ("ner", "NER (CoNLL-2003)")]):
    for kind in kinds:
        run = results[f"{task}/senna/{kind}"]
        curve = run["curve"]
        ax.plot([c["epoch"] for c in curve], [c["valid_f1"] for c in curve], marker="o", ms=3,
                label=kind)
    ax.set(title=title, xlabel="epoch", ylabel="validation F1")
    ax.grid(alpha=0.3)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(here / "curves.png", dpi=130)
