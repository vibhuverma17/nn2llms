# Sentence-BERT replication

Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*,
arXiv:1908.10084, 2019 (`paper/reimers_2019.pdf`). One BERT encodes each sentence on its own, and the
mean of its token vectors is the sentence embedding. Fine-tuning it as a siamese network on NLI pairs
makes those embeddings good for comparing sentences with cosine similarity.

**Status: code only, not run yet.**

## Quick start

```bash
uv sync
uv run python run.py baselines   # untrained BERT (mean and [CLS]) and averaged word2vec vectors
uv run python run.py nli         # SBERT-NLI-base: one epoch over SNLI + MultiNLI (several hours on a GPU)
uv run python run.py stsb        # Table 2: STSb training, from BERT and from SBERT-NLI
uv run python run.py report
```

## What it will reproduce

- **Table 1:** Spearman correlation on STS12-16, STSb and SICK-R for averaged BERT vectors, the [CLS]
  vector and SBERT-NLI-base. Averaged GloVe is replaced by averaged word2vec vectors from the word2vec
  experiment.
- **Table 2:** STSb test after training on STSb with the regression objective, starting from BERT and
  from SBERT-NLI.

## Paper → code

- `sbert/model.py`: mean pooling over BERT's token vectors, and the softmax head on (u, v, |u − v|).
- `sbert/train.py`: the classification objective on NLI (batch 16, learning rate 2e-5, 10% warm-up,
  one epoch) and the cosine regression objective on STSb (4 epochs).
- `sbert/data.py`: SNLI, MultiNLI and the seven STS test sets from Hugging Face.
