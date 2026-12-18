# word2vec replication

Mikolov, Chen, Corrado & Dean, *Efficient Estimation of Word Representations in Vector Space*,
arXiv:1301.3781, 2013 (`paper/mikolov_2013a.pdf`), and Mikolov, Sutskever, Chen, Corrado & Dean,
*Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS 2013
(`paper/mikolov_2013b.pdf`). Skip-gram and CBOW, trained with negative sampling and subsampling of
frequent words, scored on the papers' word-analogy test ("king − man + woman ≈ queen").

**Status: code only, not run yet.**

## Quick start

```bash
uv sync
uv run python run.py reproduce     # 5 runs on text8 (17M words), roughly 1-2 h on a CPU (estimate)
uv run python run.py report
```

## What it will reproduce

- **2013b Table 1:** skip-gram with 5 or 15 negative samples, with and without subsampling.
- **2013a Table 5:** skip-gram vs CBOW at 300 dimensions and 3 epochs.
- **2013a Table 2:** CBOW accuracy on questions restricted to the 30k most frequent words.

## Paper → code

- `word2vec/model.py`: skip-gram and CBOW with negative sampling, with the papers' SGD update written
  out by hand as in the original word2vec.c, applied a batch of pairs at a time.
- `word2vec/train.py`: subsampling, the random window, and the learning rate decayed linearly to 0.
- `word2vec/analogy.py`: the analogy test, with the three question words excluded and exact match only.

## Known issue

The paper's subsampling threshold (10⁻⁵) was set for a 1-billion-word corpus. On text8 it discards
about 72% of the words, and a first test learned almost nothing. Without subsampling, training
works. `train.py` can also use the released word2vec.c formula, which keeps more words; the threshold
for the final runs still has to be chosen.
