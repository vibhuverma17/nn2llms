# BiLSTM-CRF replication

Huang, Xu & Yu, *Bidirectional LSTM-CRF Models for Sequence Tagging*, arXiv:1508.01991, 2015. The
paper is in `paper/huang_2015.pdf`. A bidirectional LSTM reads each sentence in both directions, so
every word's representation sees its left and right context; a CRF layer on top scores whole tag
sequences.

This paper stands in for Schuster & Paliwal (1997) and Graves & Schmidhuber (2005), the original
bidirectional RNN papers. Both test only on the TIMIT speech corpus, which is sold by the LDC.

![Forward and backward LSTMs reading a sentence, then concatenated](../../../gifs/nn_to_attention/bilstm.gif)

**Results so far: [the five taggers of Table 3, one run each](results/senna/).** The paper's ranking
reproduces on both tasks: BI-LSTM-CRF is best (93.83 chunking F1, 86.05 NER F1; paper 94.40 and
84.74), and every model lands within about 2.5 points of the paper.

**Setup:** Mac mini (Apple M6, 32 GB), CPU. The paper's models and training (Senna embeddings, SGD,
10 epochs) on the full CoNLL-2000 and CoNLL-2003 datasets, seed 0, 55 minutes for all ten runs.

**In short:** reading a sentence in both directions is the big win (+4 to +7 F1). A CRF on top that
scores the whole tag sequence adds a little more.

Where bidirectional networks sit in the story that leads to LLMs:
[Before and after the Transformer](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-bi).
The GIF comes from `gifs/make_gifs.py` at the repo root.

## Quick start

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

## What is reproduced

Table 3: the five taggers with Senna embeddings and word features only, on two free datasets.

| Model | Chunking F1 (CoNLL-2000) | NER F1 (CoNLL-2003) |
|---|---|---|
| LSTM | 90.11 | 75.31 |
| BI-LSTM | 93.80 | 83.52 |
| CRF | 85.34 | 77.41 |
| LSTM-CRF | 93.13 | 81.45 |
| BI-LSTM-CRF | **94.40** | **84.74** |

## Paper → code

- `bilstm/model.py`: the five taggers, with 50-d embeddings, a 300-unit LSTM per direction, and a
  linear-chain CRF (forward algorithm and Viterbi, checked against brute force).
- `bilstm/train.py`: SGD at learning rate 0.1, up to 10 epochs, keeping the best validation epoch,
  and chunk-level F1 as conlleval computes it.
- `bilstm/data.py`: the BIO2 tagging the paper uses (CoNLL-2003's IOB1 tags are converted), and
  1,000 training sentences held out for chunking validation, since CoNLL-2000 has no validation set.

## Not reproduced

- **Table 2 (all rows):** needs the paper's engineered spelling and context features (76K for
  chunking, 341K for NER) wired directly to the outputs.
- **POS tagging (all tables):** the Penn Treebank WSJ corpus is licensed by the LDC.
- **Gradient clipping:** we clip the gradient norm at 5, which the paper doesn't mention. It keeps
  plain SGD at 0.1 stable on whole-sentence losses.
