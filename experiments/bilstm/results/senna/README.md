# BiLSTM-CRF: the five taggers of Table 3, one run each

The paper's Table 3: five taggers with Senna embeddings and word features only, on chunking
(CoNLL-2000) and named-entity recognition (CoNLL-2003). Run on a Mac mini (Apple M6, 32 GB, CPU)
on 2026-12-02, seed 0:

```bash
uv run python run.py reproduce
uv run python run.py report
```

Everything is the paper's setup: 50-d Senna embeddings, 300 LSTM units per direction, SGD at
learning rate 0.1, up to 10 epochs, keeping the best validation epoch. The ten runs took 55 minutes
in all (14–66 seconds per epoch).

![Validation F1 per epoch, five taggers, chunking and NER](curves.png)

## Conclusions

Test F1, paper vs ours:

| Model | Chunking: paper | ours | NER: paper | ours |
|---|---|---|---|---|
| CRF | 85.34 | 86.52 | 77.41 | 74.74 |
| LSTM | 90.11 | 89.29 | 75.31 | 77.18 |
| LSTM-CRF | 93.13 | 93.02 | 81.45 | 83.36 |
| BI-LSTM | 93.80 | 93.15 | 83.52 | 84.57 |
| BI-LSTM-CRF | **94.40** | **93.83** | **84.74** | **86.05** |

**1. The paper's ranking reproduces on both tasks.** BI-LSTM-CRF is best on both, and every
model lands within about 2.5 points of the paper's number. The order is the same as the paper's
except that on NER our LSTM edges past the CRF (77.2 vs 74.7) instead of trailing it.

**2. Reading in both directions is the biggest single gain.** BI-LSTM beats LSTM by 3.9 points on
chunking and 7.4 on NER (paper: 3.7 and 8.2). A one-direction LSTM labels each word having seen only
the words before it. That hurts most for names, where the word after often decides the tag
("Washington *said*" vs "Washington *state*").

**3. A CRF on top helps further, but by less.** Adding the CRF layer gains 3.7 / 6.2 points over the
plain LSTM, and 0.7 / 1.5 over the BI-LSTM. Scoring the whole tag sequence stops invalid sequences
like `O I-PER`. Once the network can already see both sides of each word, there are fewer of those
mistakes left to fix. The smaller gain on BI-LSTM (0.7 on chunking) is about the size one run
can't settle.

**4. Features learned from context beat a model with no context.** The CRF alone, with word features
only, is the weakest model on chunking (86.5) and close to the weakest on NER (74.7). Everything
with an LSTM in it does better.

**5. NER validation scores are about 5 points above test** for every model (e.g. 91.1 vs 86.1 for
BI-LSTM-CRF). CoNLL-2003's test set is known to be harder than its development set (newer articles,
more unseen names), and the paper's numbers show a similar gap. The ranking is the same on both.

**6. The models train fast and plateau early.** Most reach their best validation F1 within 4–9
epochs, so the paper's 10-epoch cap is enough. The CRF's curve is the noisiest (see the drop at
epoch 5 on chunking): with a linear model on fixed embeddings, single SGD steps at learning rate 0.1
move it a lot.

Not reproduced: Table 2's engineered spelling and context features (76K for chunking, 341K for NER)
and POS tagging, which needs the LDC-licensed Penn Treebank.

## Files

- `report.txt`: `run.py report` output, paper vs ours and the paper's claims checked
- `results.json`: validation and test F1 for every run, and validation F1 and wall time per epoch
- `train.log`: the training log (one line per epoch)
- `curves.png`, drawn by `plot.py`: `uv run --with matplotlib python results/senna/plot.py`

Embeddings, datasets and checkpoints are not included.
