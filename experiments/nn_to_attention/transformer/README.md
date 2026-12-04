# Transformer replication

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser & Polosukhin, *Attention Is All You Need*,
NeurIPS 2017. The paper is in `paper/vaswani_2017.pdf`. It removed recurrence entirely: the encoder
and decoder are stacks of multi-head self-attention and feed-forward layers, so every position is
processed in parallel and any two tokens are one attention step apart.

![The Transformer's encoder and decoder sub-layers lighting up in order](../../../gifs/nn_to_attention/transformer.gif)

**Results so far: [the base model at laptop scale, English→German](results/mac-base/).** A 9.6M-parameter
Transformer reaches **18.5 BLEU** on newstest2014 (paper's 65M base model: 27.3), with a tenth of the
paper's training tokens, and was still improving when it stopped.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). The `mac` preset: 3 layers, d_model 256, 1M of the 4.5M
WMT'14 pairs, 30k steps of ~8k tokens, otherwise the paper's recipe. About 2.3 h of training compute
and 70 min of evaluation, one run.

**In short:** attention alone, with no recurrence, learns to translate from scratch even at a small
scale. Most of the gap to the paper is model size, data and training time.

Where the Transformer sits in the story that leads to LLMs:
[Before and after the Transformer](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-bridge).
The GIF comes from `gifs/make_gifs.py` at the repo root.

## Quick start

```bash
uv sync
uv run python run.py reproduce --preset mac                        # base model at laptop scale
uv run python run.py reproduce --preset mac --experiments table3   # every Table 3 variant
uv run python run.py reproduce --preset base                       # the paper's base model (GPU)
uv run python run.py evaluate base --preset mac --limit 300        # quick partial BLEU
uv run python run.py report --preset mac
```

| Preset | N / d_model / d_ff / h | Vocab | Data | Steps × tokens per step |
|---|---|---|---|---|
| `base` | 6 / 512 / 2048 / 8 | 37k shared BPE | all ~4.5M pairs | 100k × 25k + 25k |
| `big` | 6 / 1024 / 4096 / 16 | 37k shared BPE | all ~4.5M pairs | 300k × 25k + 25k |
| `mac` | 3 / 256 / 1024 / 4 | 16k shared BPE | 1M pairs | 30k × 8k + 8k |

The paper trained the base model in 12 hours on 8 P100 GPUs and the big model in 3.5 days, so
`base` and `big` need a rented GPU. The `mac` preset keeps the method and shrinks model, data and
steps. Data (0.8 GB from Hugging Face) downloads, is tokenized and BPE-encoded on first use, and
is cached in `data/`.

## What is reproduced

- **Table 2:** BLEU on newstest2014 English→German, with the base model at 27.3 and the big model
  at 28.4. The report lists the other systems' numbers for comparison.
- **Table 3:** all 19 variations of the base model, rows (A) to (E) plus `big`: (A) number of heads,
  (B) key size, (C) depth and width, (D) dropout and label smoothing, (E) learned instead of
  sinusoidal positions. Each reports development perplexity per wordpiece, development BLEU and
  parameter count. Two of the paper's claims are checked automatically: single-head attention is
  about 0.9 BLEU worse, and learned positions match sinusoids.

## Paper → code

- `transformer/model.py`: Sec. 3 exactly:
  - scaled dot-product attention with h heads of size d_k and d_v
  - post-norm residual sub-layers, LayerNorm(x + Dropout(Sublayer(x)))
  - ReLU feed-forward layers
  - sinusoidal or learned positions, with dropout on embeddings + positions
  - one weight matrix shared by both embeddings and the output softmax, scaled by √d_model
- **Parameter counts** match Table 3 within 2–4M for every variant. The gap is constant and scales
  with d_model, so it comes from the vocabulary size alone, not the architecture.
- `transformer/train.py`: Adam (0.9, 0.98, 10⁻⁹), the warm-up schedule
  lrate = d_model^−0.5 · min(step^−0.5, step · 4000^−1.5), label smoothing 0.1, and batches of
  ~25k source + ~25k target tokens grouped by length.
- `transformer/evaluate.py`: the test model averages the last 5 checkpoints (base) or 20 (big),
  decoding uses beam 4 with length penalty 0.6 and at most input + 50 tokens, and BLEU is tokenized
  with compound splitting, the paper's convention, plus detokenized sacreBLEU alongside.

## Differences from the paper

- **Vocabulary:** the paper says "about 37,000" BPE tokens, but its parameter counts suggest nearer
  41k. We use 37k, so our models are 2–4M parameters smaller.
- **BPE implementation:** Hugging Face `tokenizers` on Moses-tokenized text, not the original subword-nmt.
- **Unstated details:** weight initialization (Xavier uniform) and attention-weight dropout (none).
- **Checkpoints and batches:** checkpoints are saved every 1,500 steps, the paper's "10 minutes" at
  0.4 s/step. Large batches use gradient accumulation when one pass doesn't fit in memory.
- **Not reproduced:**
  - English→French: 36M pairs and a 32k word-piece vocabulary need a different data module.
  - English constituency parsing (Table 4): the Penn Treebank WSJ corpus is licensed by the LDC.
