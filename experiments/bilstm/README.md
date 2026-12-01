# Huang, Xu & Yu (2015): Bidirectional LSTM-CRF

*Bidirectional LSTM-CRF Models for Sequence Tagging*, arXiv:1508.01991 (`paper/huang_2015.pdf`).
A bidirectional LSTM reads each sentence in both directions, so every word's representation sees
its left and right context; a CRF layer on top scores whole tag sequences.

This paper stands in for Schuster & Paliwal (1997) and Graves & Schmidhuber (2005), the original
bidirectional RNN papers. Both test only on the TIMIT speech corpus, which is sold by the LDC.

![Forward and backward LSTMs reading a sentence, then concatenated](../../gifs/bilstm.gif)

## What is reproduced

Table 3: the five taggers with Senna embeddings and word features only, on two free datasets.

| Model | Chunking F1 (CoNLL-2000) | NER F1 (CoNLL-2003) |
|---|---|---|
| LSTM | 90.11 | 75.31 |
| BI-LSTM | 93.80 | 83.52 |
| CRF | 85.34 | 77.41 |
| LSTM-CRF | 93.13 | 81.45 |
| BI-LSTM-CRF | **94.40** | **84.74** |

```bash
uv sync
uv run python run.py reproduce                      # 2 tasks x 5 models (estimate: 1-2 h on a CPU)
uv run python run.py reproduce --embeddings random  # extra: without pre-trained embeddings
uv run python run.py report
```

Data downloads on first use:
- **CoNLL-2000:** a GitHub mirror of the original files.
- **CoNLL-2003:** the zip that the Hugging Face loader uses.
- **Senna:** a 194 MB archive from ronan.collobert.com (only the embeddings are kept), under Senna's non-commercial licence.

## Paper → code

- `bilstm/model.py`: the five taggers, with 50-d embeddings, a 300-unit LSTM per direction, and a
  linear-chain CRF (forward algorithm and Viterbi, checked against brute force).
- `bilstm/train.py`: SGD at learning rate 0.1, up to 10 epochs, keeping the best validation epoch,
  and chunk-level F1 computed the way conlleval does.
- `bilstm/data.py`: the BIO2 tagging the paper uses (CoNLL-2003's IOB1 tags are converted), and
  1,000 training sentences held out for chunking validation, since CoNLL-2000 has no validation set.

## Not reproduced

- **Table 2 (all rows):** needs the paper's engineered spelling and context features (76K for
  chunking, 341K for NER) wired directly to the outputs.
- **POS tagging (all tables):** the Penn Treebank WSJ corpus is licensed by the LDC.
- **Gradient clipping:** we clip the gradient norm at 5, which the paper doesn't mention; it keeps
  plain SGD at 0.1 stable on whole-sentence losses.
