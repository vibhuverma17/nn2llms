# word2vec replication

Mikolov, Chen, Corrado & Dean, *Efficient Estimation of Word Representations in Vector Space*,
arXiv:1301.3781, 2013 (`paper/mikolov_2013a.pdf`), and Mikolov, Sutskever, Chen, Corrado & Dean,
*Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS 2013
(`paper/mikolov_2013b.pdf`). Skip-gram and CBOW, trained with negative sampling and subsampling of
frequent words, scored on the papers' word-analogy test ("king − man + woman ≈ queen").

**Status: run.** Five runs on text8, 3 epochs each, about 4 h in total on the CPU of an M-series Mac mini
(sharing the machine with a GPU job). Numbers are in `results/results.json`; the full report is `results/report.txt`.

## Quick start

```bash
uv sync
uv run python run.py reproduce     # 5 runs on text8 (17M words), about 4 h on a CPU
uv run python run.py report
```

## What it reproduces

- **2013b Table 1:** skip-gram with 5 or 15 negative samples, with and without subsampling.
- **2013a Table 5:** skip-gram vs CBOW at 300 dimensions and 3 epochs.
- **2013a Table 2:** CBOW accuracy on questions restricted to the 30k most frequent words.

## Paper → code

- `word2vec/model.py`: skip-gram and CBOW with negative sampling, with the papers' SGD update written
  out by hand as in the original word2vec.c, applied a batch of pairs at a time.
- `word2vec/train.py`: subsampling, the random window, and the learning rate decayed linearly to 0.
- `word2vec/analogy.py`: the analogy test, with the three question words excluded and exact match only.

## Results

Word-analogy accuracy (%) on the full test set (19,544 questions). Ours: text8, 17M words. Paper:
Google News, 783M–1B words, about 50× more text.

**2013b Table 1: skip-gram, negative sampling**

| Run | Paper: min / syn / sem / total | Ours: min / syn / sem / total |
|---|---|---|
| 5 negatives | 38 / 63 / 54 / 59 | 44.6 / 30.0 / 12.7 / 22.1 |
| 15 negatives | 97 / 63 / 58 / 61 | 84.0 / 31.1 / 15.5 / 24.0 |
| 5 negatives + subsampling | 14 / 61 / 58 / 60 | 25.8 / 28.5 / 12.5 / 21.3 |
| 15 negatives + subsampling | 36 / 61 / 61 / 61 | 50.3 / 29.6 / 15.9 / 23.4 |

**2013a Table 5: skip-gram vs CBOW (with subsampling)**

| Model | Paper: sem / syn / total | Ours: sem / syn / total |
|---|---|---|
| Skip-gram | 50.0 / 55.9 / 53.3 | 12.5 / 28.5 / 21.3 |
| CBOW | 15.5 / 53.1 / 36.1 | 12.5 / 28.4 / 21.2 |

**2013a Table 2: CBOW, questions restricted to the 30k most frequent words.** The paper gets 23.2 /
29.2 / 35.3 with 24M / 49M / 98M training words. Ours gets **31.0** with 17M words seen 3 times,
which fits that curve. On the same restricted set, the best run (skip-gram, 15 negatives) reaches 36.0.

**The papers' claims**

| Claim | Result |
|---|---|
| Subsampling makes training faster | Reproduced: 1.7× faster for both 5 and 15 negatives |
| 15 negatives beat 5 | Reproduced: +1.9 points without subsampling, +2.1 with it |
| CBOW is as good as skip-gram on syntactic questions | Reproduced: 28.4 vs 28.5 |
| Skip-gram is much better than CBOW on semantic questions | Not reproduced: 12.5 for both |
| Subsampling improves accuracy on rare (semantic) words | Not reproduced: a wash here, −0.2 / +0.4 |

**What to take from it.** The absolute numbers are far below the paper's because text8 is about 50×
smaller, and most semantic questions are about countries, capitals and currencies, which text8 mentions
rarely. The cheap tricks still work: subsampling cuts training time with no loss, and more negative
samples help. The two claims that fail are both about semantic questions, where our corpus is too small
to separate the methods.

## Change from the paper: subsampling threshold

The paper's subsampling threshold (10⁻⁵) was set for a 1-billion-word corpus. On text8 it discards
about 72% of the words, and a first test learned almost nothing (about 0.5% on the analogy test). The
runs above use 10⁻⁴ with the formula from the released word2vec.c, which is what the authors' own
text8 demo script (`demo-word.sh`) uses.
