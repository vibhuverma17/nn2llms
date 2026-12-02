# Elman SRN: all four simulations, one run

All four simulations from the paper, run on a Mac mini (Apple M6, 32 GB, CPU, NumPy) on
2026-12-02, with seed 0 and learning rate 0.1:

```bash
uv run python run.py reproduce
uv run python run.py report
```

The networks, input streams and pass counts are the paper's (see the main README for the
reconstructed parts). The whole run takes about 30 seconds.

![Hidden-unit clusters of the 29 words](figures/fig7_clusters.png)

## Conclusions

**1. Prediction alone finds the structure in the three small tasks.** All four checks pass:

| Simulation | What should happen | Ours |
|---|---|---|
| Temporal XOR (Fig. 3) | error drops on every third bit, the one that is predictable | 0.385 on the XOR bit vs 0.498 on the random bits |
| Letter sequences (Fig. 4) | consonants unpredictable, vowels predictable | 0.278 vs 0.005 |
| Letter sequences (Fig. 5) | at a consonant, the "is a consonant" bit is predictable, the "high" bit is not | 0.004 vs 0.505 |
| Letters in words (Fig. 6) | error peaks at word onsets: word boundaries emerge | 0.351 at onsets vs 0.182 inside words |

The XOR effect is weaker than in the paper's figure: the network learns the predictable bit only
partly (error 0.385, not near 0), but the difference from the random bits is clear.

**2. Next-word prediction is close to the paper's.** Against the true next-word probabilities the
outputs have a cosine of 0.875 (paper 0.916) and per-unit RMS error 0.034 (paper 0.053). The
error against the actual next word is 0.892 (paper 0.88). The paper's error measure is ambiguous,
so treat these as rough comparisons.

**3. The word categories emerge, but not in the tidy tree the paper shows.** The automatic checks
score all three clustering claims as not reproduced. The figure above shows what actually happened:

- **Nouns and verbs do separate.** Every verb except `eat` and `smash` forms one branch (red). The
  human, animal and inanimate nouns form another (brown, purple). The top-level split fails only
  because the food nouns (`sandwich`, `bread`, `cookie`), the fragile nouns (`plate`, `glass`), `eat`
  and `smash` sit apart from everything. Those words only ever appear in a few templates
  ("eat food", "smash fragile"), so their contexts are unlike those of any other word. This is why
  the noun/verb purity is 0.66, not 1.
- **Animate vs inanimate is partial.** Humans group tightly (`man`, `boy`, `woman`, `girl`) and sit
  next to the small animals (`mouse`, `dog`, `cat`). But `rock`, `car` and `book` join that branch
  before the "monster" animals (`monster`, `dragon`, `lion`) do.
- **ZOG (Fig. 8) behaves like a noun, not specifically like MAN.** Used in MAN's place, ZOG joins
  the noun branch, but next to the inanimate nouns (`rock`, `car`, `book`), not the humans. Its
  nearest single word is `dog`.

With one seed we can't tell whether the paper's cleaner tree comes from a different seed or
learning rate (neither is given), more training, or the parts of the lexicon and grammar we had
to reconstruct. What holds is the paper's main point: the hidden states sort the words by how they
are used, with no word-class labels given.

## Files

- `report.txt`: `run.py report` output, every paper result next to ours
- `results.json`: all the measured numbers
- `train.log`: the training log
- `figures/`: Figs. 3–8 (`fig3_xor.png`, `fig4_5_letters.png`, `fig6_words.png`, `fig7_clusters.png`, `fig8_zog.png`)
