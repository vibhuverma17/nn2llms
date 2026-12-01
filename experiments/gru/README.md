# Chung, Gulcehre, Cho & Bengio (2014): RNN vs LSTM vs GRU

*Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling*, arXiv:1412.3555
(`paper/chung_2014.pdf`). The standard comparison of the tanh RNN, the LSTM and the GRU (Cho et
al., 2014) at equal parameter budgets.

This paper stands in for Cho et al. (2014), the paper that introduced the GRU: Cho's only
experiments are statistical machine translation scored with Moses, which cannot be replicated
from the paper alone.

![A GRU cell: reset gate, candidate, update gate, then the blended new state](../../gifs/gru.gif)

## What is reproduced

Polyphonic music modeling on **JSB Chorales** (Boulanger-Lewandowski et al. 2012 split, quarter
notes, 88-note piano roll): average negative log-likelihood per time step for the three units.

| Unit | Units (Table 1) | Paper JSB train / test (Table 2) |
|---|---|---|
| tanh | 100 | 8.82 / 9.10 |
| LSTM | 36 | 8.15 / 8.67 |
| GRU | 46 | **6.94 / 8.54** (best) |

```bash
uv sync
uv run python run.py reproduce     # 3 units x 10 learning rates; roughly 1-2 h on a CPU (estimate)
uv run python run.py report        # Table 2 next to ours, plus Fig. 2 learning curves in runs/
```

## Paper → code

- `gru/model.py`: tanh unit; LSTM as in Graves (2013), with diagonal peephole weights; GRU as in
  Cho et al. Each drives one logistic output per note and predicts each frame from the earlier ones.
- `gru/train.py`: the paper's training setup:
  - RMSProp, with weight noise (std 0.075) on every update
  - the gradient norm clipped to 1
  - the learning rate picked from 10 log-uniform draws exp(U(−12, −6)) by validation NLL
  - early stopping on validation NLL

## Differences from the paper

- **Other datasets:** Nottingham, MuseData and Piano-midi aren't reproduced. Their original host
  is offline and no verified mirror of the split was found. The Ubisoft speech sets were never
  released. The report lists all their paper numbers.
- **Parameter counts:** with the paper's unit counts on an 88-note roll, our models have 27.8k
  (tanh), 21.4k (LSTM) and 22.8k (GRU) parameters, against the paper's ≈20k each. The paper's
  input sizes (93–108) don't match the standard data either, so it likely encoded the notes differently.
- **Unstated settings:** batch size (we use one sequence per update), RMSProp decay (0.9) and the
  early-stopping patience (20 epochs).
