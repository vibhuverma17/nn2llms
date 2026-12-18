# BERT replication

Devlin, Chang, Lee & Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language
Understanding*, arXiv:1810.04805, 2018 (`paper/devlin_2018.pdf`). Pre-training BERT from scratch took
4 days on 16 TPUs, so this experiment starts from the released BERT-base and reproduces what the
paper does with it.

**Status: code only, not run yet.**

## Quick start

```bash
uv sync
uv run python run.py glue      # 5 GLUE tasks x 4 learning rates, plus two runs without pre-training
uv run python run.py ner       # CoNLL-2003 NER: fine-tuning, then 6 frozen-feature variants
uv run python run.py report
```

## What it will reproduce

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
