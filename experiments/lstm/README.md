# Hochreiter & Schmidhuber (1997): Long Short-Term Memory

*Neural Computation* 9(8), 1735–1780 (`paper/hochreiter_schmidhuber_1997.pdf`). The original
LSTM: memory cells whose state is updated by addition (the "constant error carousel"), so error
can flow back over 1,000 steps without vanishing.

![An LSTM cell's gates acting in turn on the cell state](../../gifs/lstm.gif)

## What is reproduced

| Experiment | Task | Paper (Tables 1, 7, 9) |
|---|---|---|
| `reber`, `reber-4x1` | Exp. 1: predict the next symbol of the embedded Reber grammar | solved in 100% of trials after 8,440 (3×2 cells, lr 0.5) / 39,740 (4×1, lr 0.1) sequences |
| `adding-100`, `-500`, `-1000` | Exp. 4: add two marked real numbers in a sequence of 100–1,100 steps | ≤1 wrong of 2,560 test sequences; 74,000 / 209,000 / 853,000 training sequences |
| `order-6a`, `order-6b` | Exp. 6: classify by the order of 2 or 3 widely separated symbols | 1 and 2 wrong of 2,560; 31,390 and 571,100 sequences |
| `adding-100-rnn`, `order-6a-rnn` | Control: the same tasks for a plain tanh RNN with full backprop through time | the paper: no earlier recurrent net solved them |

```bash
uv sync
uv run python run.py reproduce reber order-6a adding-100       # roughly 30 min to a few hours
uv run python run.py reproduce adding-100-rnn order-6a-rnn     # the controls: should fail
uv run python run.py reproduce adding-1000 --batch 32          # long lags: batching saves many hours
uv run python run.py report
```

Run times are estimates (not measured); CPU is fastest for these tiny networks.

## Paper → code

- `lstm/model.py`: the 1997 cell. There is **no forget gate** (Gers et al. added it in 2000).
  Cell input is squashed to [−2, 2] and cell output to [−1, 1]. Gates and cells see the input and
  every cell and gate. The output layer sees only the cells.
- **Truncated gradient:** errors stop at the cells' and gates' net inputs, so the only path back in
  time is the cell state.
- **Weight counts match the paper exactly:** 264, 276, 93, 156 and 308.
- `lstm/tasks.py`: the three task generators as specified in Sec. 5.
- `lstm/experiments.py`: each experiment's initialization, gate biases, learning rate,
  stopping rule (e.g. average error < 0.01 and the last 2,000 sequences correct) and 2,560-sequence test.

## Differences from the paper

- **Update rule:** one weight update per sequence (plain gradient descent on squared error). The
  paper updates online inside each sequence. `--batch N` is available to make the long-lag tasks
  practical, and results are then labelled as batched.
- **Adding-problem batching:** with `--batch` > 1, every sequence in a batch has the same length.
- **4×1 Reber model:** the paper gives output-gate biases −1, −2, −3 for three blocks; the fourth
  (−4) is an assumption.
- **Trial counts:** the paper averages 10–30 trials. `--trials` trades accuracy of the average for time.
