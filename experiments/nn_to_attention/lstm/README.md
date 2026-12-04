# LSTM replication

Hochreiter & Schmidhuber, *Long Short-Term Memory*, Neural Computation 9(8), 1735–1780, 1997.
The paper is in `paper/hochreiter_schmidhuber_1997.pdf`. The original LSTM: memory cells whose state
is updated by addition (the "constant error carousel"), so error can flow back over 1,000 steps
without vanishing.

![An LSTM cell's gates acting in turn on the cell state](../../../gifs/nn_to_attention/lstm.gif)

**Results so far: [Reber, adding and temporal order, short trials](results/short/).** On temporal
order the LSTM is perfect in 3 of 3 trials (0 wrong of 2,560) and the plain RNN gets every sequence
wrong. On the 100-step adding problem the LSTM makes 3–8 errors in 2,560 against the plain RNN's
2,157. Embedded Reber does not reproduce (0 of 3): without a forget gate the cell state drifts until
the error signal can't get through.

**Setup:** Mac mini (Apple M6, 32 GB), CPU. The paper's networks and training on Exps. 1, 4 (T = 100)
and 6a, 2–3 trials per task instead of 10–30, and at most 300k sequences per trial. About 2.5 h in all.

**In short:** an additive cell state lets error flow back across 100 steps where a plain RNN learns
nothing. The 1997 cell without a forget gate is fragile, though: its state can drift until it stops
learning.

Where the LSTM sits in the story that leads to LLMs:
[Before and after the Transformer](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-lstm).
The GIF comes from `gifs/make_gifs.py` at the repo root.

## Quick start

```bash
uv sync
uv run python run.py reproduce reber order-6a adding-100       # roughly 30 min to a few hours
uv run python run.py reproduce adding-100-rnn order-6a-rnn     # the controls: should fail
uv run python run.py reproduce adding-1000 --batch 32          # long lags: batching saves many hours
uv run python run.py reproduce adding-100 --budget 300000       # cap sequences per trial (failed trials are still tested)
uv run python run.py report
```

The run times above are estimates. CPU is fastest for these tiny networks.

## What is reproduced

| Experiment | Task | Paper (Tables 1, 7, 9) |
|---|---|---|
| `reber`, `reber-4x1` | Exp. 1: predict the next symbol of the embedded Reber grammar | solved in 100% of trials after 8,440 (3×2 cells, lr 0.5) / 39,740 (4×1, lr 0.1) sequences |
| `adding-100`, `-500`, `-1000` | Exp. 4: add two marked real numbers in a sequence of 100–1,100 steps | ≤1 wrong of 2,560 test sequences; 74,000 / 209,000 / 853,000 training sequences |
| `order-6a`, `order-6b` | Exp. 6: classify by the order of 2 or 3 widely separated symbols | 1 and 2 wrong of 2,560; 31,390 and 571,100 sequences |
| `adding-100-rnn`, `order-6a-rnn` | Control: the same tasks for a plain tanh RNN with full backprop through time | the paper: no earlier recurrent net solved them |

## Paper → code

- `lstm/model.py`: the 1997 cell. There is **no forget gate** (Gers et al. added it in 2000).
  Cell input is squashed to [−2, 2] and cell output to [−1, 1]. Gates and cells see the input and
  every cell and gate. The output layer sees only the cells.
- **Truncated gradient:** errors stop at the cells' and gates' net inputs, so the only path back in
  time is the cell state.
- **Weight counts match the paper exactly:** 264, 276, 93, 156 and 308.
- `lstm/tasks.py`: the three task generators as specified in Sec. 5.
- `lstm/experiments.py`: each experiment's initialization, gate biases, learning rate, stopping
  rule (e.g. average error < 0.01 and the last 2,000 sequences correct) and 2,560-sequence test.

## Differences from the paper

- **Update rule:** one weight update per sequence (plain gradient descent on squared error), while
  the paper updates online inside each sequence. `--batch N` makes the long-lag tasks practical,
  and results are then labelled as batched.
- **Adding-problem batching:** with `--batch` > 1, every sequence in a batch has the same length.
- **4×1 Reber model:** the paper gives output-gate biases −1, −2, −3 for three blocks; the fourth
  (−4) is an assumption.
- **Trial counts:** the paper averages 10–30 trials. `--trials` trades accuracy of the average for time.
