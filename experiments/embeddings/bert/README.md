# BERT replication

Devlin, Chang, Lee & Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language
Understanding*, arXiv:1810.04805, 2018 (`paper/devlin_2018.pdf`). Pre-training BERT from scratch took
4 days on 16 TPUs, so this experiment starts from the released BERT-base and reproduces what the
paper does with it.

**Status: run.** On the GPU of an M-series Mac mini, bfloat16: GLUE took about 3 h (SST-2 alone
2 h), NER about 1.5 h. Numbers are in `results/results.json`; the full report is `results/report.txt`.

## Quick start

```bash
uv sync
uv run python run.py glue      # 5 GLUE tasks x 4 learning rates, plus two runs without pre-training
uv run python run.py ner       # CoNLL-2003 NER: fine-tuning, then 6 frozen-feature variants
uv run python run.py report
```

## What it reproduces

- **Table 1 (GLUE):** fine-tuning on RTE, MRPC, STS-B, CoLA and SST-2, with batch 32, 3 epochs and the
  best of four learning rates. Scores are on dev, because GLUE's test labels are hidden. MRPC and
  SST-2 are also trained from random weights, to show what pre-training is worth.
- **Table 7 (NER):** fine-tuning vs frozen features fed to a two-layer BiLSTM: embeddings, last layer,
  second-to-last layer, weighted sum or concatenation of the last four, and weighted sum of all 12.

## Paper → code

- `bert/glue.py`: one linear layer on BERT's [CLS] vector, all weights trained, Adam with warm-up.
- `bert/ner.py`: a linear layer on each word's first WordPiece for fine-tuning, and feature extraction
  plus a BiLSTM tagger for the feature-based rows.
- `bert/data.py`: GLUE from Hugging Face, and the same CoNLL-2003 copy the BiLSTM-CRF replication uses.

## Results

### GLUE (Table 1)

Dev scores, best of four learning rates (5e-5, 4e-5, 3e-5, 2e-5), one seed. The paper reports GLUE test
scores, which need the hidden test labels, and gives dev scores only for MRPC and SST-2.

| Task | Metric | Paper test | Paper dev | Ours dev | Best lr | No pre-training |
|---|---|---|---|---|---|---|
| RTE | accuracy | 66.4 | — | 69.0 | 5e-5 | — |
| MRPC | F1 (accuracy) | 88.9 | 86.7 (accuracy) | 90.5 (86.5) | 5e-5 | 78.4 |
| STS-B | Spearman | 85.8 | — | 88.6 | 4e-5 | — |
| CoLA | Matthews corr. | 52.1 | — | 58.5 | 5e-5 | — |
| SST-2 | accuracy | 93.5 | 92.7 | 92.8 | 5e-5 | 82.0 |

- Where the paper gives dev scores, we match them: MRPC accuracy 86.5 vs 86.7, SST-2 92.8 vs 92.7.
- Dev scores run above the paper's test scores on the other tasks, as expected: dev sets are where the
  learning rate was chosen, and GLUE's test sets are slightly harder.
- **Pre-training is the point.** The same network trained from random weights loses 12 points on
  MRPC and 11 on SST-2.
- RTE (2.5k training examples) is the most sensitive to the learning rate: 62.1 to 69.0. SST-2 (67k)
  barely moves: 92.2 to 92.8.

### CoNLL-2003 NER (Table 7)

Dev F1 (test F1 in brackets). Fine-tuning uses bert-base-cased; the feature-based rows freeze BERT and
train a two-layer BiLSTM on the chosen layers.

| System | Paper dev | Ours dev (test) |
|---|---|---|
| Fine-tuning | 96.4 (test 92.4) | 95.2 (91.3) |
| Features: embeddings only | 91.0 | 88.5 (84.1) |
| Features: second-to-last layer | 95.6 | 93.8 (89.6) |
| Features: last layer | 94.9 | 93.8 (89.3) |
| Features: weighted sum of last four | 95.9 | 94.4 (89.8) |
| Features: concatenation of last four | 96.1 | 93.7 (89.1) |
| Features: weighted sum of all 12 | 95.5 | 93.8 (90.1) |

**The paper's claims**

| Claim | Result |
|---|---|
| Fine-tuned BERT-base is within a few points of the paper on every task | Reproduced |
| Without pre-training the same network is far worse | Reproduced: −12 (MRPC), −11 (SST-2) |
| The embedding layer alone is clearly the worst feature | Reproduced: 5 points behind the others |
| The best feature-based variant is close to fine-tuning | Reproduced: 94.4 vs 95.2 (paper 96.1 vs 96.4) |
| Concatenating the last four layers is the best feature-based variant | Not reproduced: weighted sum of the last four is best; the five upper-layer variants are within 0.7 |

**What to take from it.** BERT's frozen features are already nearly as good as fine-tuning the
whole network: an extra model can sit on top of a fixed BERT and lose little. Our NER scores are about
1 point below the paper's, which used document context (Sec. 5.3) and a tuned tagger; we tag
sentence by sentence.
