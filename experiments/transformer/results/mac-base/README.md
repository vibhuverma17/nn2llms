# Transformer base at laptop scale: English→German

The paper's base Transformer, shrunk to fit one Mac, trained on WMT'14 English→German and evaluated
on newstest2014. Run on a Mac mini (Apple M6, 32 GB, MPS) on 2026-12-02, seed 0:

```bash
uv run python run.py reproduce --preset mac
uv run python run.py report --preset mac
```

| | Paper (base) | Ours (`mac` preset) |
|---|---|---|
| Model | 6 layers, d_model 512, d_ff 2048, 8 heads, 65M parameters | 3 layers, d_model 256, d_ff 1024, 4 heads, **9.6M** parameters |
| Data | all ~4.5M sentence pairs, 37k shared BPE | **0.98M** pairs (a sample), 16k shared BPE, sentences up to 100 tokens |
| Training | 100k steps × ~25k target tokens (~2.5B tokens), 8 P100 GPUs, 12 h | 30k steps × ~8k target tokens (**~240M tokens**, about 1/10), one Mac, ~2.3 h of compute |

Everything else is the paper's: post-norm residual blocks, sinusoidal positions, shared embeddings,
Adam (0.9, 0.98, 1e-9) with the warm-up schedule, dropout 0.1, label smoothing 0.1, the last 5
checkpoints averaged, beam 4 with length penalty 0.6.

The run was interrupted by a power cut at step 17,600 and resumed from the step-17,000 checkpoint
(see the note in `train.log`). The Mac then slept between short wake-ups, so the remaining steps took
about 5 hours of wall time instead of 1. Neither affects the result. Evaluation took another 70 minutes.

![Dev perplexity per wordpiece during training](perplexity.png)

## Conclusions

| | Paper (base) | Ours |
|---|---|---|
| Test BLEU, newstest2014 (tokenized, compound splitting) | **27.3** | **18.48** |
| Test BLEU, sacreBLEU (detokenized) | — | 18.17 |
| Dev perplexity per wordpiece, newstest2013 | 4.92 | 8.70 |
| Dev BLEU, newstest2013 (no averaging) | 25.8 | 18.5 |

**1. The method works at a fraction of the scale.** A 9.6M-parameter Transformer trained for about
2.3 hours of compute on one Mac reaches 18.5 BLEU. That is about two-thirds of the paper's 27.3, with
a model 7× smaller and a tenth of the training tokens. For scale: the best systems submitted to the
WMT'14 English→German task scored around 20 BLEU. The attention-only design trains cleanly from scratch
with the paper's recipe, and needs no recurrence at any point.

**2. It was still improving when it stopped.** Dev perplexity fell from 551 at step 1,000 to 8.70 at
step 30,000, and was still dropping in the last few thousand steps (8.92 → 8.70). The gap to the
paper (8.70 vs 4.92) is the expected cost of a smaller model, less data and fewer steps, not a sign
that something is broken. The paper's own Table 3 shows the same direction: its 2-layer and
d_model 256 variants are clearly worse than base (perplexity 6.11 and 5.75).

**3. The translations are fluent but make the errors you'd expect from a small model.** From the
first test sentences (all five are in `results.json`):

| Source meaning | Reference | Ours |
|---|---|---|
| "Gutach: even more safety for pedestrians" | Gutach : **Noch mehr** Sicherheit für Fußgänger | Gutach : **Verringerung der** Sicherheit für Fußgänger |
| "...not even 100 metres apart..." | Sie stehen keine 100 Meter voneinander entfernt | Sie sind nicht einmal 100 Meter **apart** |
| "...Gutach's mayor gave a clear answer..." | ...Gutachs Bürgermeister... | ...Gutacht ' s **Mayor**... |

- Grammar and word order are mostly right.
- Rare words are left in English ("apart", "Mayor", "Town Hall"). These come through as BPE pieces
  shared by both languages, so copying them is an easy fallback for a model that hasn't learned the
  translation.
- Meaning can flip: "even more safety" became "reduced safety". BLEU still gives this sentence partial
  credit for "Sicherheit für Fußgänger", which is one of the metric's known blind spots.

**4. Not tested here: Table 3's variations.** Each variant (heads, key size, depth, dropout, label
smoothing, learned positions) is another full run of about 2.5 hours. `--experiments table3` runs
all of them.

Not reproduced: English→French (36M pairs) and constituency parsing (Penn Treebank is licensed by the LDC).

## Files

- `report.txt`: `run.py report --preset mac` output, Tables 2 and 3 next to ours
- `results.json`: BLEU, sacreBLEU, dev perplexity, parameter count, and the first five test translations
- `history.jsonl`: dev perplexity every 1,000 steps
- `config.json`: the exact settings
- `train.log`: the training log, including the resume after the power cut
- `perplexity.png`, drawn by `plot.py`: `uv run --with matplotlib python results/mac-base/plot.py`

Checkpoints and the dataset are not included.
