# Attention replication

Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*,
ICLR 2015 (arXiv 2014). The paper is in `paper/bahdanau_2014.pdf`. It introduced attention: instead
of squeezing a source sentence into one vector, the decoder takes a fresh weighted average of all
the encoder's states at every step.

![Attention weights over the source words changing for each output word](../../../gifs/nn_to_attention/attention.gif)

**Results so far: [RNNencdec-50 vs RNNsearch-50 at laptop scale, English→French](results/mac-50/).**
With the same size, data and 6-hour budget, RNNsearch reaches **17.3 BLEU** against the encoder–decoder's
**4.8** (paper: 26.75 vs 17.82). The encoder–decoder falls 4× from short to long sentences, while
RNNsearch stays flat.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). The `mac` preset: hidden size 256, a 20k vocabulary,
1M of the WMT'14 pairs, sentences up to 50 words. Two models at 6 h each, then about 15 min of
evaluation, one run.

**In short:** the fixed-length sentence vector is the bottleneck. Attention removes it, and the model
learns word alignments with no one telling it what they are.

Where attention sits in the story that leads to LLMs:
[Before and after the Transformer](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-attention).
The GIF comes from `gifs/make_gifs.py` at the repo root.

## Quick start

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

The `mac` preset keeps the method and shrinks the scale. Expect much lower BLEU than the paper, but
the same order (RNNsearch above RNNencdec) and the same shape in Fig. 2.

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

## Paper → code

- `attention/model.py`: Appendix A exactly:
  - Cho et al.'s gated units throughout.
  - A bidirectional encoder for RNNsearch. RNNencdec instead gets one context vector c = tanh(V h_T).
  - The alignment model e = v·tanh(W s + U h), and a single maxout output layer.
  - Appendix B.1's initialization: orthogonal recurrent weights, N(0, 0.001²) for W_a and U_a, N(0, 0.01²) elsewhere.
- `attention/train.py`: Adadelta (ρ 0.95, ε 1e-6), gradient norm ≤ 1, and batches of 80 cut from length-sorted groups of 1,600.
- `attention/evaluate.py`: beam search, and BLEU on Moses-tokenized text (like multi-bleu.perl), both for all sentences and with no unknown words.

## Differences from the paper

- **Training data:** the paper uses a 348M-word subset picked by Axelrod et al.'s data selection,
  hosted on a LIUM page that's offline. We sample the full WMT'14 corpus instead.
- **Validation set:** newstest2013 only (the paper adds 2012).
- **Beam search:** the beam size isn't stated, so 12 is assumed (GroundHog's default). Finished
  hypotheses are ranked by log-probability per word.
- **RNNsearch-50\*** (trained until the dev set stopped improving) needs a longer `--set hours=...`.
- **Moses** (phrase-based statistical translation) comes from outside the paper's methods, so it isn't rerun.
