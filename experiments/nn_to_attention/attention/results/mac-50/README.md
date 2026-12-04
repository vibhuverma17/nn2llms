# RNNencdec-50 vs RNNsearch-50 at laptop scale: English→French

The paper's two 50-word models, shrunk to fit one Mac, trained on WMT'14 English→French and
evaluated on newstest2014 (3,003 sentences). Run on a Mac mini (Apple M6, 32 GB, MPS) on
2026-12-02/03, seed 0:

```bash
uv run python run.py reproduce --preset mac --models encdec-50 search-50 --set hours=6
uv run python run.py report --preset mac
```

| | Paper | Ours (`mac` preset, 6 h each) |
|---|---|---|
| Model | hidden 1000, embeddings 620, 30k vocab per language | hidden 256, embeddings 256, 20k vocab per language: **16.9M** (encdec) and **17.7M** (search) parameters |
| Data | 348M words, selected subset of WMT'14 | **1M** sentence pairs sampled from 3 shards, up to 50 words |
| Training | about 5 days per model on one GPU | **6 h** per model: 196k updates (encdec), 134k updates (search; attention makes each update slower) |

Everything else is the paper's: gated recurrent units, a bidirectional encoder and alignment model
for RNNsearch, a maxout output layer, Adadelta, batches of 80, gradient clipping at 1, and beam search.
Only the 50-word models were trained. The 30-word pair would take another 12 hours.

## Conclusions

| BLEU on newstest2014 | Paper, all | Ours, all | Paper, no UNK | Ours, no UNK |
|---|---|---|---|---|
| RNNencdec-50 | 17.82 | **4.82** | 26.71 | **8.36** |
| RNNsearch-50 | 26.75 | **17.33** | 34.16 | **24.76** |

"No UNK" scores only the sentences without an out-of-vocabulary word: 406 of 3,003 here, because
our vocabulary is smaller.

![BLEU by source sentence length](figures/fig2_bleu_by_length.png)

**1. Attention wins, by more than in the paper.** With the same budget, data and size, RNNsearch
scores 3.6× the BLEU of the encoder–decoder (17.3 vs 4.8). In the paper the ratio was 1.5×. A small
model makes the bottleneck worse: a 256-number vector has to hold the whole sentence, while
RNNsearch can look up any source word when it needs it.

**2. Fig. 2's shape reproduces.** The encoder–decoder falls steadily with length, from 8.4 BLEU on
1–10-word sentences to 2.0 on 51–60 words, a 4× drop. RNNsearch stays flat at 16–18 and is even
slightly better on long sentences. That is the paper's central claim: the fixed-length vector is the
bottleneck, and attention removes it.

**3. The model learns alignments with no alignment supervision.** Each row of Fig. 3 shows where the
decoder looked while writing one French word.

![RNNsearch alignments](figures/fig3_alignments.png)

- The alignments are mostly diagonal, because English and French word order is close.
- Where the order changes, attention follows: "privacy issues" → "protection de la vie privée" looks at
  "privacy" for all four French words.
- Where the translation goes wrong ("American Civil Liberties Union" → "Union des droits de l'homme
  de l'Union européenne"), the attention is spread thinly across the whole name instead of picking
  out single words.

**4. The gap to the paper is scale, plus a vocabulary problem.** Both models learned from a fraction
of the paper's data, model size and training time, and both were still improving at 6 h (validation
NLL 2.97 and 2.44). From the first test sentences (all five are in `results.json`):

| Source | Reference | RNNencdec-50 | RNNsearch-50 |
|---|---|---|---|
| A black box in your car ? | Une boîte noire dans votre voiture ? | Une voiture de tourisme dans votre voiture ? | Une case noire dans votre voiture ? |
| ...jumped from a helicopter above Bogota , the capital of Colombia... | ...d' un hélicoptère au-dessus de Bogota , la capitale colombienne... | ...d' un pont au-dessus de l' île de La Colombie-Britannique , en 2001 . | ...d' un hélicoptère au-dessus de la `<unk>` , du capitale de la Colombie , du jeudi . |

- RNNencdec produces fluent French that drifts away from the source. It invents a bridge, an island
  and a year, and long sentences repeat ("l' autoroute de l' autoroute de l' autoroute").
- RNNsearch stays with the source, word for word, but makes small grammar mistakes.
- Names, rare words and numbers become `<unk>` because the vocabulary has 20k words. The paper had the
  same problem, which is why it reports a no-UNK score, and the subword vocabularies of later systems fixed it.
- Some training text uses the typographic apostrophe (l ’) while the references use the straight one
  (l'). Neither model knows which one the references use, so both lose a little BLEU on every elision.

Not run: the 30-word models, RNNsearch-50\* (trained until convergence), and Moses.

## Files

- `report.txt`: `run.py report --preset mac` output, Table 1 next to ours
- `results.json`: BLEU (all, no UNK, by length), five test translations per model, and the attention
  weights behind Fig. 3
- `history-rnnencdec-50.jsonl`, `history-rnnsearch-50.jsonl`: training and validation NLL every 2,000 updates
- `train.log`: the run's log, with repeated sacreBLEU warnings removed. The scoring is on purpose
  tokenized, like the paper's multi-bleu.perl.
- `figures/`: Fig. 2 (BLEU by length) and Fig. 3 (alignments)

Checkpoints and the dataset are not included.
