# LSTM (1997): Reber, adding and temporal order, short trials

Three of the paper's experiments and the plain-RNN controls, run on a Mac mini (Apple M6, 32 GB,
CPU) on 2026-12-02:

```bash
uv run python run.py reproduce reber --trials 3
uv run python run.py reproduce adding-100 --trials 2 --budget 300000
uv run python run.py reproduce order-6a --trials 3 --budget 300000
uv run python run.py reproduce adding-100-rnn order-6a-rnn --trials 1
uv run python run.py report
```

The networks, weight counts (276, 93 and 156, exactly the paper's), initialisation, gate biases,
learning rates and stopping rules are the paper's. Two things are cut to save time:
- **Trials:** 2–3 per task instead of the paper's 10–30, and 1 per control.
- **Budget:** a trial that hasn't met the stopping rule after 300k sequences (100k for Reber) counts
  as failed, and is then tested on 2,560 new sequences anyway.

Run times: 80 s per Reber trial, 28 min per adding trial (full budget), 1.5–4 min per order trial,
10 min per control.

## Conclusions

| Experiment | Paper | Ours |
|---|---|---|
| Exp. 6a: temporal order, 2 symbols ~40 steps apart | solved, 31,390 sequences, 1 wrong of 2,560 | **3 of 3 solved**, 27,351 sequences on average, **0 wrong** in every trial |
| Exp. 4: adding problem, T = 100 | solved, 74,000 sequences, 1 wrong of 2,560 | stopping rule not met in 300k, but **3 and 8 wrong** of 2,560 |
| Control: plain RNN, adding T = 100 | never solved | 2,157 of 2,560 wrong |
| Control: plain RNN, temporal order | never solved | 2,560 of 2,560 wrong |
| Exp. 1: embedded Reber grammar | 100% solved, 8,440 sequences | **0 of 3 solved** in 100k |

**1. The paper's central claim holds: LSTM bridges long time lags that a plain RNN can't.** On
the same two tasks, with error only at the end of each sequence:
- **Temporal order:** the LSTM classifies by the order of two symbols separated by ~40 distractors.
  It was perfect on all 3 trials, faster than the paper. The plain RNN with full backprop through
  time gets every test sequence wrong.
- **Adding problem:** the LSTM adds two marked numbers out of a 100–110-step sequence, with 99.7–99.9%
  of test sequences within ±0.04. The plain RNN gets 84% wrong: it learns roughly the average and
  nothing more.

**2. The adding problem is solved, but the stopping rule is too strict for our runs.** Its running
squared error falls to 0.0001 by 100k sequences, but the paper stops only after 2,000 *consecutive*
training sequences are all within ±0.04. With 3–8 errors per 2,560, a run of 2,000 clean sequences is
unlikely, so both trials ran their full 300k. The paper's own net makes 1 error in 2,560, which would
pass the rule about half the time. Ours is a little less precise, which is the only gap.

**3. Embedded Reber does not reproduce, and the cause is state drift.** 0 of 3 trials (and 0 of 13
more in debugging) learned the task, where the paper reports 100%. We checked, in order:
- *The task and network are right.* The generator's legal-next-symbol sets match the grammar, and
  the network has the paper's 276 weights and connectivity.
- *The update rule matters, but isn't enough.* The paper updates the weights after every symbol;
  this code makes one update per string. Reber is the only task here with error at every step, so
  it's the only one where that differs. With true online updates (`diagnostics/reber_online.py`, the
  paper's truncated RTRL), the inner grammar is learned in ~15k strings, which the per-string
  version never manages. The long-lag part still fails: the net always predicts P at the end
  (0 of 6 seeds in 100k strings).
- *The cell state drifts.* After training, |s| reaches 5–17 in the cells. The 1997 cell has no forget
  gate, so s only accumulates over a string. At those values h(s) is flat (slope below 0.01), so the
  error that should teach a cell to hold the first T/P never gets through. The paper's own remedy for
  drift, negative input-gate biases, didn't help either (0 of 6).

The paper doesn't give enough detail (exact online update, error scaling, or any drift handling it
used for this experiment) to close the gap. Gers et al. (2000) introduced the forget gate largely
because of this drift problem, and PyTorch's `nn.LSTM` (which has one) learns the inner grammar
within 10k strings on the same data.

## Files

- `report.txt`: `run.py report` output, every experiment next to the paper's numbers
- `results.json`: every trial: success, sequences, test errors of 2,560, running error, time
- `train.log`: the training log
- `diagnostics/reber_online.py`: the Reber trial with true online updates (truncated RTRL), used
  for conclusion 3
