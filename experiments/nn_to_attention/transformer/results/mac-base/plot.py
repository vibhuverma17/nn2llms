"""Dev perplexity per wordpiece (newstest2013) during training.

uv run --with matplotlib python results/mac-base/plot.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).parent
rows = [json.loads(line) for line in (here / "history.jsonl").read_text().splitlines() if line.strip()]
steps, ppl = [r["step"] for r in rows], [r["dev_ppl"] for r in rows]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(steps, ppl, marker="o", ms=3, label="ours (mac preset, 9.6M parameters)")
ax.axhline(4.92, color="gray", ls="--", label="paper base model (65M), after 100k steps")
ax.set(yscale="log", xlabel="training step", ylabel="dev perplexity per wordpiece (log scale)",
       title="Transformer, English→German: dev perplexity")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig(here / "perplexity.png", dpi=130)
