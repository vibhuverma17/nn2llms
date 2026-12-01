# Bahdanau, Cho & Bengio (2014): attention for translation

*Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015
(`paper/bahdanau_2014.pdf`). The paper that introduced attention. Instead of squeezing a source
sentence into one vector, the decoder takes a fresh weighted average of all the encoder's states
at every step.

![Attention weights over the source words changing for each output word](../../gifs/attention.gif)

## What is reproduced

English→French on WMT'14, evaluated on newstest2014 (3,003 sentences), for four models:

| Model | Paper BLEU, all | Paper BLEU, no UNK |
|---|---|---|
| RNNencdec-30 | 13.93 | 24.19 |
| RNNsearch-30 | 21.50 | 31.44 |
| RNNencdec-50 | 17.82 | 26.71 |
| RNNsearch-50 | **26.75** | **34.16** |

It also reproduces two figures:
- **Fig. 2, BLEU vs. sentence length:** the encoder–decoder collapses on long sentences; RNNsearch-50 doesn't.
- **Fig. 3, alignment heatmaps:** which source words each output word attended to.

```bash
uv sync
uv run python run.py reproduce --preset mac      # laptop-size models, 12 h budget each (4 models)
uv run python run.py reproduce --preset paper    # paper sizes: about 5 GPU-days per model
uv run python run.py evaluate search-50 --preset mac --limit 500   # quick partial BLEU
uv run python run.py report --preset mac
```

| Preset | Sizes (n / m / l / n′) | Vocab | Data | Budget per model |
|---|---|---|---|---|
| `paper` | 1000 / 620 / 500 / 1000 | 30k | all WMT'14 fr-en (~40M pairs) | 120 h |
| `mac` | 256 / 256 / 256 / 256 | 20k | 1M pairs from 3 shards | 12 h |

The `mac` preset keeps the method and shrinks the scale. Expect much lower BLEU than the paper.
What should still show up is the relative order (RNNsearch above RNNencdec) and Fig. 2's shape.

## Paper → code

- `attention/model.py`: Appendix A exactly:
  - Cho et al.'s gated units throughout.
  - A bidirectional encoder for RNNsearch. RNNencdec instead gets one context vector c = tanh(V h_T).
  - The alignment model e = v·tanh(W s + U h), and a single maxout output layer.
  - Appendix B.1's initialization: orthogonal recurrent weights, N(0, 0.001²) for W_a and U_a, N(0, 0.01²) for all other weights.
- `attention/train.py`: Adadelta (ρ 0.95, ε 1e-6), gradient norm ≤ 1, and batches of 80 cut from length-sorted groups of 1,600.
- `attention/evaluate.py`: beam search, and BLEU on Moses-tokenized text (like multi-bleu.perl), both for all sentences and with no unknown words.

## Differences from the paper

- **Training data:** the paper uses a 348M-word subset picked by Axelrod et al.'s data selection,
  hosted on a LIUM page that's offline. We sample the full WMT'14 corpus instead.
- **Validation set:** newstest2013 only (the paper adds 2012).
- **Beam search:** the beam size isn't stated, so 12 is assumed (GroundHog's default). Finished
  hypotheses are ranked by log-probability per word.
- **RNNsearch-50\*** (trained until the dev set stopped improving) needs a longer `--set hours=...`.
- **Moses** (phrase-based statistical translation) is a baseline from outside the paper's methods, so it isn't rerun.
