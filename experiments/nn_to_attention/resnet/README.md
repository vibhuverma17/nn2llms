# ResNet on CIFAR-10: replication

He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition*, 2015
(`paper/resnet_he_2015.pdf`). This project reproduces the paper's CIFAR-10 experiments
(Sec. 4.2, Table 6, Figs. 1, 6 and 7). The ImageNet and detection results are printed for
reference only, because they would take weeks on one Mac.

![A residual block: x goes through F and around it on a skip path](../../../gifs/nn_to_attention/residual.gif)

**The question it tests:** on CIFAR-10, a plain 56-layer network ends up with *higher training
error* than a 20-layer one. This is the degradation problem. With identity shortcuts
(F(x) + x), and the same number of parameters, deeper networks become better instead.

**Results so far:** [10k-iteration run of plain vs ResNet at 20 and 56 layers](results/short-10k/). The degradation problem is reproduced: plain-56 has 3× plain-20's training error, while ResNet-56 trains as well as ResNet-20.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). Full CIFAR-10 and the paper's networks, but 10k of the
64k iterations (learning rate never drops), one run per network, 3–10 minutes per run.

**In short:** adding layers can make a network *harder to train*, not just harder to generalise.
Identity shortcuts remove the problem at no extra parameter cost.

## Quick start

```bash
uv sync
uv run python run.py reproduce --smoke                  # fake data, checks everything in ~1 min
uv run python run.py benchmark                          # real time per network on this Mac
uv run python run.py reproduce --experiments fig1       # Fig. 1: plain-20 vs plain-56
uv run python run.py reproduce --experiments fig6       # Fig. 6: plain and ResNet 20-56, ResNet-110
uv run python run.py report                             # every paper result vs ours
```

CIFAR-10 (170 MB) downloads automatically into `data/` the first time; no account is needed.
Runs resume from their last checkpoint (every 1,000 iterations) and finished runs are skipped,
so you can stop and restart freely. To run it in the background:

```bash
PYTHONUNBUFFERED=1 nohup caffeinate -i uv run python run.py reproduce --experiments fig6 > train.log 2>&1 &
tail -f train.log
```

Avoid training this while `../alexnet` is training: both use the same GPU and slow each other down.

## Time on this Mac

Measured with `run.py benchmark` on a Mac mini (Apple M6, 32 GB), batch 128, float32:

| Network | Speed | One run (64k iterations) |
|---|---|---|
| plain/ResNet-20 | 47 it/s | ~0.4 h |
| plain/ResNet-32 | 31 it/s | ~0.6 h |
| plain/ResNet-44 | 22 it/s | ~0.8 h |
| plain/ResNet-56 | 17.5 it/s | ~1.0 h |
| plain/ResNet-110 | 8.1 it/s | ~2.2 h |
| ResNet-1202 | 0.73 it/s | ~24 h |

| Goal | Runs | Time |
|---|---|---|
| **Fig. 1**: plain-20 vs plain-56 (`--experiments fig1`) | 2 | **~1.5 hours** |
| Fig. 6: plain vs ResNet 20–56, plus ResNet-110 (`fig6`) | 9 | ~8 hours |
| Everything except ResNet-1202 | 14 | ~19 hours |
| Fully end to end (`all`) | 15 | ~45 hours |

Testing every 1,000 iterations adds a few percent. Every network fits in 32 GB, including ResNet-1202.

### Run Fig. 1 (~1.5 hours)

```bash
cd resnet
uv sync
uv run python run.py reproduce --smoke     # 1-minute pipeline check on fake data
PYTHONUNBUFFERED=1 nohup caffeinate -i uv run python run.py reproduce --experiments fig1 > fig1.log 2>&1 &
tail -f fig1.log
```

When it finishes, the log ends with the report, and the curves are in `runs/figures/fig1.png`.
The claim checks in the report should say `REPRODUCED` for "plain-56 has higher training error
than plain-20".

## Experiment groups

| Group | Runs | Reproduces |
|---|---|---|
| `fig1` | plain20, plain56 | Fig. 1: the deeper plain net has higher training and test error |
| `fig6` | plain20/32/44/56, resnet20/32/44/56/110 | Fig. 6 left and middle; Table 6 ResNet rows up to 110 |
| `table6` | resnet20–110, ResNet-110 × 5 seeds, resnet1202 | Table 6, including "best (mean±std)" for ResNet-110 |
| `all` | all of the above + plain110 | Fig. 6 right (110 vs 1202) and "plain-110 error is above 60%" |

`run.py benchmark` prints the real time per network and per group on your machine. ResNet-1202
(19.4M parameters) is by far the slowest, so check its time before including it.

## Outputs

- `runs/<name>/history.jsonl`: training and test error every 1,000 iterations (the Fig. 6 curves)
- `runs/<name>/results.json`: final errors, parameter count, and the Fig. 7 layer-response stds
- `runs/figures/fig1.png`, `fig6.png`, `fig7.png`: our versions of the paper's figures
- `run.py report`: Table 6 next to ours, plain vs ResNet at each depth, a pass/fail check of
  every claim in the paper, and the ImageNet/detection tables for reference

## Paper → code

| Paper (Sec. 4.2) | Code |
|---|---|
| 6n+2 layers: 3×3 conv, then 3 stages of 2n 3×3 convs with 16/32/64 filters on 32/16/8 maps | `resnet/model.py` |
| Stride-2 convs for subsampling; global average pool, 10-way fc | `CifarNet` |
| Identity shortcuts with zero-padding (option A), so plain and residual have equal parameters | `Block.shortcut` |
| BN after every conv, He initialization, no dropout | `model.py` |
| Per-pixel mean subtracted; pad 4, random 32×32 crop, random flip; test on the original image | `resnet/data.py` |
| SGD, batch 128, momentum 0.9, weight decay 1e-4; lr 0.1, ÷10 at 32k and 48k, stop at 64k | `resnet/config.py`, `train.py` |
| ResNet-110: lr 0.01 until training error < 80%, then 0.1 | `optim.warmup_lr`, set for depth ≥ 110 |
| Fig. 7: std of each 3×3 layer's output after BN, before ReLU/addition | `layer_response_std` |
| Table 6 and every other number in the paper | `resnet/paper.py`, `resnet/report.py` |

**Remaining differences from the paper:**

- **GPUs:** the paper splits each batch of 128 across two GPUs; here it runs on one.
- **Training error:** the paper doesn't define exactly how its training-error curves were
  measured. We average over the augmented training batches of the last 1,000 iterations.
- **Warm-up:** applied to every network of depth ≥ 110. The paper describes it for ResNet-110
  and says ResNet-1202 was "trained as described above".
