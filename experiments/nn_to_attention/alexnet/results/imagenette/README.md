# AlexNet on Imagenette: every experiment, at small scale

The paper's network and training recipe, run on [Imagenette](https://github.com/fastai/imagenette)
instead of ILSVRC-2012, on a Mac mini (Apple M6, 32 GB, MPS), 2026-12-01/02:

```bash
bash scripts/get_imagenette.sh
uv run python run.py reproduce --config configs/imagenette.yaml
```

Imagenette is 10 easy-to-separate ImageNet classes: 9,469 training and 3,925 validation images,
against the paper's 1,000 classes and 1.28M images. Everything else is the paper's: architecture
(apart from the 10-way output), N(0, 0.01) weights with biases of 1, SGD with momentum 0.9 and
weight decay 5e-4, batch 128, learning rate 0.01, random 224 crops and flips, PCA colour noise,
dropout, and the 10-patch test. The schedule is shorter: 55 epochs, learning rate ÷10 at epochs 30
and 45. Each run took 40–100 minutes.

**The absolute numbers are not comparable with the paper's.** Ten classes are far easier than 1,000
(chance is 90% top-1 error, and top-5 error is close to trivial), so we compare *differences*:
does each feature help, by roughly how much, and does the recipe beat what came before.
All errors below are top-1, validation set, 10-patch test.

![Validation error for every run, and train vs validation error with and without dropout](curves.png)

## Conclusions

**1. The recipe beats the CNN that came before it, by a wide margin.** AlexNet reaches **18.2%**
error. LeNet-5 (LeCun et al., 1998), trained on the same images with the same optimizer and the
same augmentation, reaches **49.6%**: 31 points worse. LeNet-5 is not overfitting; it gets only
52% of the *training* images right. It is too small (2 conv layers, 62k parameters, tanh, 32x32
input) to fit the data. AlexNet (5 conv layers, 57M parameters, ReLU, 224x224 input) fits it, and
its regularisers keep it from overfitting. This is the paper's central claim, that a much bigger
network trained this way wins, and it holds even on 10 classes and 9.5k images.

**2. Run-to-run noise is about ±0.4 points,** so only effects bigger than about 1 point can be
trusted from one run. Four successful seeds of the same recipe gave 18.2, 18.5, 18.7 and 19.0
(mean 18.6, standard deviation 0.33).

**3. The paper's ablations, one by one** (error without the feature minus the seed mean, 18.6):

| Feature (paper section) | Paper | Ours | Verdict |
|---|---|---|---|
| Two-GPU net vs one GPU with half the kernels (3.2) | 1.7 | **2.6** | holds (see caveat) |
| Overlapping pooling, z=3 vs z=2 (3.4) | 0.4 | **3.2** | holds, and larger than in the paper |
| Local response normalisation (3.3) | 1.4 | 0.6 | same direction, too small to separate from noise |
| PCA colour augmentation (4.1) | over 1 | 0.1 | not reproduced: no effect at this scale |
| Dropout (4.2) | "substantial overfitting" without it | **1.9**, and train/validation gap 21.5 vs 8.6 | holds |

- *One-GPU net:* this run sat at chance for 9 epochs before it started learning (the stall in point
  4), which cost it training time at the high learning rate. Part of its gap may come from that.
- *Dropout:* without it the network learns *faster* at first (lower validation error up to epoch
  30), then memorises the training set: 99.1% training accuracy against 77.6% on validation, and a
  validation loss that bottoms out at epoch 30 and climbs from 0.82 to 1.09. With dropout the gap
  is 89.4% vs 80.8%. That is the "substantial overfitting" the paper describes (right panel above).
- *PCA colour noise:* plausible that it doesn't help here. With 10 classes the network is not
  short of training signal in the way a 1,000-class network is, and the paper itself reports this
  as its smallest augmentation gain.

**4. Averaging networks helps, by less than in the paper.** Averaging the predictions of the 4
successful seeds gives **17.6%**, 1.0 point below the average single network (18.6) and 0.6 below
the best one. The paper gains 2.6 points from 5 networks (40.7 → 38.1). We averaged 4, not 5,
networks (see point 6), and on an easy 10-class task there is less error left to remove.

**5. The 10-patch test helps every run,** by 0.6–1.7 points (centre patch vs 10 patches, last table
of `report.txt`), as the paper reports (39.0 → 37.5 on ILSVRC-2010).

**6. The paper's initialisation sometimes fails to start.** Every AlexNet run first collapses to
predicting all 10 classes equally (loss ln 10 = 2.303, 10% accuracy). Most escape within 2–9
epochs. **3 of 12 starts never did**: seed 2 and the first no-dropout run (seed 0) stayed at chance
for all 55 epochs, and a no-dropout retry with seed 6 was still at chance after 15 epochs, our
cut-off. The no-dropout result above comes from the next seed (9). Two more retries for the 5th
ensemble member (seeds 5 and 7) were stopped early, at 5 and 13 epochs, so that it would only take
one run per experiment; they are inconclusive. All five are in `failed/`, and none feed the
conclusions above. The paper does not mention this. The likely cause is tiny weights (std 0.01)
combined with biases of 1 in fc6 and fc7: the 4096-wide layers start with large, nearly equal
activations, the first updates push the logits to a constant, and the gradient that remains is too
weak to break the symmetry. The LeNet-5 baseline, with PyTorch's default initialisation, learned
from the first epoch.

## Files

- `report.txt`: `run.py report` output, every paper result and ablation next to ours
- `ensemble4.json`: centre-patch and 10-patch error of the 4-network average
- `<run>/metrics.jsonl`: training and validation loss/accuracy every epoch; `results.json`: final
  centre-patch and 10-patch errors; `config.yaml`: the exact settings
- `failed/<run>_seed<n>/`: the starts that never left chance, or were stopped, with configs and metrics
- `curves.png`, drawn by `plot.py`: `uv run --with matplotlib python results/imagenette/plot.py`

Checkpoints and the dataset are not included.
