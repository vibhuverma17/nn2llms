# GRU vs LSTM vs tanh RNN on JSB Chorales, one run

The paper's polyphonic-music experiment (Table 2, Fig. 2) on JSB Chorales, the one music dataset
with a verified copy of the original split. Run on a Mac mini (Apple M6, 32 GB, CPU) on
2026-12-02, seed 0:

```bash
uv run python run.py reproduce
uv run python run.py report
```

The paper's setup: three units at about the same parameter count (tanh 100, LSTM 36, GRU 46),
RMSProp, 10 learning rates drawn log-uniformly from exp(−12) to exp(−6) for each unit, the best one
picked by validation NLL, early stopping. The 30 runs took about an hour in all (around 100
seconds each).

![Validation NLL per epoch and per second, best learning rate of each unit](figures/fig2_learning_curves.png)

## Conclusions

Average negative log-likelihood per time step on the test set (lower is better):

| Unit | Parameters (paper / ours) | Paper train / test | Ours train / test |
|---|---|---|---|
| tanh | ≈20.1k / 27.8k | 8.82 / 9.10 | 7.76 / 8.54 |
| LSTM | ≈19.8k / 21.4k | 8.15 / 8.67 | 7.91 / 8.53 |
| GRU | ≈20.2k / 22.8k | **6.94 / 8.54** | 7.86 / **8.49** |

**1. GRU comes out best, as in the paper, but the three units are effectively tied.** Test NLL is
8.49 (GRU), 8.53 (LSTM) and 8.54 (tanh): a spread of 0.05. Within each unit, the two best learning
rates already differ by 0.01–0.04, so one run can't separate the three. The report marks the
ranking as reproduced; the honest reading is "no clear winner on JSB".

**2. Our tanh RNN is much stronger than the paper's** (8.54 vs 9.10 test NLL), and that is what
closes the gap. The gated units land close to the paper (LSTM 8.53 vs 8.67, GRU 8.49 vs 8.54).
The likeliest reason is size: with the paper's 100 units on an 88-note roll, our tanh net has
27.8k parameters, not the paper's ≈20.1k, so it has about 25% more than the gated units. The
paper's counts don't fit any obvious way of counting a 100-unit tanh RNN on 88 inputs and outputs.
JSB chorales are also short (a few dozen steps), so the long-range memory that gates provide
matters less here. We use the paper's training (RMSProp, weight noise, gradient norm clipped to 1).

The paper itself found JSB to be the dataset where the units were closest. Its large gaps appear
on the Ubisoft speech data, which was never released.

**3. Gated units are much more sensitive to the learning rate.** At the best learning rates (around
6e-4 to 1e-3) all three units reach about 8.5. At the smallest learning rates they fall apart very
differently: tanh ends at 9.3, GRU at 10.8, LSTM at 11.2. The gates start out half-closed and need
larger updates to learn when to open. The full list of 30 runs is in `train.log`.

**4. Per second, the plain RNN learns fastest early on** (right panel). The paper's Fig. 2 makes the
same point: tanh is cheapest per step. GRU reaches the same validation NLL as the LSTM sooner
than the LSTM does, both per epoch and per second, and stops early at epoch 91 where the
LSTM runs to 147. That matches the paper's view that the GRU is at least as good as the LSTM and
simpler.

Not reproduced: Nottingham, MuseData and Piano-midi (the original host is offline and there's no
verified mirror of the split), and the Ubisoft speech datasets (never released).

## Files

- `report.txt`: `run.py report` output, Table 2 next to ours
- `results.json`: for each unit, the chosen learning rate, epochs, train/validation/test NLL,
  parameter count and the validation curve
- `train.log`: every one of the 30 learning-rate runs
- `figures/fig2_learning_curves.png`: Fig. 2, validation NLL per epoch and per second
