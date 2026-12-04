# Short run: plain vs ResNet, 20 and 56 layers, 10k iterations

A shortened version of the paper's CIFAR-10 experiment (Sec. 4.2, Figs. 1 and 6), run on a
Mac mini (Apple M6, 32 GB) on 2026-12-01:

```bash
uv run python run.py reproduce --experiments fig1,resnet20,resnet56 \
    --set train.iterations=10000 train.eval_every=500 train.output_dir=runs/short
```

Everything matches the paper's setup except the length: 10,000 of the 64,000 iterations, all at
learning rate 0.1, so the learning-rate drops at 32k and 48k never happen. Each run took 3–10 minutes.

![Training (dashed) and test (solid) error](figures/fig6.png)

## Results at 10,000 iterations

| Depth | Plain: train / test error | ResNet: train / test error | Parameters |
|---|---|---|---|
| 20 | 14.05% / 19.11% | 11.46% / 15.27% | 0.27M |
| 56 | **42.89% / 44.57%** | 11.16% / 15.90% | 0.85M |

**The degradation problem is reproduced.** Plain-56 has 3× the *training* error of plain-20
(42.9% vs 14.1%), even though it has every layer plain-20 has plus 36 more. Its curve stays above
plain-20's for the whole run. The extra layers make the network harder to optimize, not more
capable.

**Shortcuts remove it.** ResNet-56 has the same layers and parameters as plain-56, plus identity
shortcuts, and trains to 11.2% training error, slightly below ResNet-20.

**Layer responses (Fig. 7) match the paper.** The mean std of each 3×3 layer's output after BN is
0.93 for plain-20, 1.49 for plain-56, 0.83 for ResNet-20 and 0.56 for ResNet-56. ResNets respond
more weakly than their plain counterparts, and the deeper ResNet more weakly still: each residual
layer makes only a small edit to the signal. In plain-56 the first layers reach a std of 12.8.

![Layer response std](figures/fig7.png)

## What this short run cannot show

- **The paper's final numbers.** Table 6 reports 8.75% (ResNet-20) and 6.97% (ResNet-56) test error
  after the full 64k-iteration schedule. Ours are around 15–16% because the learning rate never drops.
- **"Deeper ResNets are better."** At 10k iterations ResNet-56 and ResNet-20 are within noise of each
  other (test 15.9% vs 15.3%). The paper's gain from depth appears after the learning-rate drops.
- **The size of the plain-net gap.** Early in training the gap is much larger than in the paper's
  final curves, because plain-56 is still far from converged.

## Files

- `train.log`: the full training log (download progress removed)
- `report.txt`: `run.py report` output, every paper result and claim next to ours
- `figures/`: Figs. 1, 6 and 7 redrawn from these runs
- `<run>/history.jsonl`: training and test error every 500 iterations; `results.json`: final
  numbers and layer-response stds; `config.yaml`: the exact settings
