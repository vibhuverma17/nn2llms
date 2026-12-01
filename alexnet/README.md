# AlexNet replication

Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural
Networks*, NeurIPS 2012. The paper is in `paper/alexnet_krizhevsky_2012.pdf`.

## Quick start

```bash
uv sync
uv run python run.py reproduce --config configs/smoke.yaml        # whole pipeline on fake data, ~1 min
bash scripts/get_imagenette.sh                                    # 10-class ImageNet subset, 330 MB
uv run python run.py reproduce --config configs/imagenette.yaml   # every experiment, small scale
uv run hf auth login                                              # once, after accepting the terms (see Data)
uv run python run.py reproduce --download                         # the paper itself: data -> train -> report
uv run python run.py report                                       # every paper result vs ours
```

`reproduce` prepares the data, computes the training-set statistics, trains every experiment,
evaluates the 5-CNN ensemble and prints the report. It skips finished runs and resumes
unfinished ones, so you can stop it and start it again.

## Data: ILSVRC-2012

The paper trains on ILSVRC-2012: 1,281,167 training images and 50,000 validation images in
1,000 classes. Every source is gated behind ImageNet's terms, so you have to accept them once
with your own account. Both routes below write the same output: `data/imagenet/{train,val}/<wnid>/*.JPEG`
as 256x256 centre crops (Sec. 2).

**Option A: Hugging Face (recommended)**

1. Open https://huggingface.co/datasets/ILSVRC/imagenet-1k while logged in and accept the terms.
   Access is granted immediately.
2. Create a read token at https://huggingface.co/settings/tokens, then run `uv run hf auth login`.
3. Run `uv run python run.py download`, or `run.py reproduce --download` to go straight on to training.

This downloads about 150 GB: 294 training shards and 14 validation shards. Each shard is converted,
then deleted, so peak disk use is about 40 GB. It resumes shard by shard if interrupted.

**Option B: image-net.org tar files**

Register at https://image-net.org, then download these three files into one directory:

| File | Size |
|---|---|
| `ILSVRC2012_img_train.tar` | 138 GB, 1,281,167 images |
| `ILSVRC2012_img_val.tar` | 6.3 GB, 50,000 images |
| `ILSVRC2012_devkit_t12.tar.gz` | labels |

Then run `uv run python run.py prepare --archives DIR`, or `run.py reproduce --archives DIR`.
Peak disk use is about 185 GB, and this Mac has 284 GB free.

After either route, `run.py stats` (which `reproduce` runs automatically) computes the paper's
per-pixel mean image and RGB PCA from the training set.

## Paper → code

| Paper | Code |
|---|---|
| Sec. 2: shorter side to 256, centre 256x256 crop | `alexnet/imagenet.py` |
| Sec. 2: subtract the training-set mean from each pixel | `alexnet/stats.py`, `SubtractMean` |
| Sec. 3.1: ReLU after every layer | `alexnet/model.py` |
| Sec. 3.2: two-GPU connectivity (conv2/4/5 grouped) | `groups=2` |
| Sec. 3.3: LRN, k=2, n=5, α=1e-4, β=0.75 | `paper_lrn` (PyTorch's α is scaled by n to match) |
| Sec. 3.4: overlapping max-pool, z=3, s=2 | `pool_kernel: 3` |
| Sec. 4.1: random 224 crops + flips, 10-patch test | `alexnet/transforms.py` |
| Sec. 4.1: PCA colour noise, σ=0.1 | `PCALighting`, eigenvectors from `stats.py` |
| Sec. 4.2: dropout 0.5 in fc6 and fc7 | `model.py` |
| Sec. 5: SGD, batch 128, momentum 0.9, wd 5e-4, lr 0.01 ÷10 on plateau, 90 epochs | `alexnet/optim.py`, config |
| Sec. 5: weights N(0, 0.01), bias 1 in conv2/4/5 and fc6/7 | `AlexNet.reset_parameters` |
| Tables 1, 2, ablations | `alexnet/paper.py`, `alexnet/report.py` |

**Remaining differences from the paper:**

- **Input size:** the paper says 224x224 inputs, but 224 with no padding doesn't give its 55x55
  conv1 maps. We pad conv1 by 2 pixels, which gives both.
- **Learning rate:** the paper lowered it by hand. We divide by 10 after 5 epochs without
  improvement, which is the paper's stated rule automated.
- **Image resizing:** the resampling filter isn't stated. We use bicubic.

## Experiments (`alexnet/paper.py`)

| Run | Change | Paper result it checks |
|---|---|---|
| `main` | none | Table 2, 1 CNN: 40.7 / 18.2 |
| `seed1`–`seed4` | random seed | Table 2, 5 CNNs (with `main`): 38.1 / 16.4 |
| `one_gpu` | half the kernels, no grouping | Sec. 3.2: −1.7 / −1.2 |
| `no_lrn` | no LRN | Sec. 3.3: −1.4 / −1.2 |
| `no_overlap` | pool z=2 | Sec. 3.4: −0.4 / −0.3 |
| `no_pca` | no colour noise | Sec. 4.1: over 1% top-1 |
| `no_dropout` | no dropout | Sec. 4.2: overfitting, no number given |

The report also lists the results that can't be reproduced, with the reason for each:

- ILSVRC-2012 test set results (labels never released)
- Models pre-trained on the 15M-image Fall 2011 release
- ILSVRC-2010 results (a different dataset)
- The Fall 2009 result (the authors' own split)
- The CIFAR-10 networks (architecture not given)

## Can this Mac mini train it?

Measured on this machine (Apple M6, 32 GB) with `run.py benchmark`, batch 128:

| Setting | img/s | One 90-epoch ImageNet run |
|---|---|---|
| float32 (paper) | 218 | ~6.1 days |
| float32, channels-last | 360 | ~3.7 days |
| bfloat16 AMP | 546 | ~2.4 days |
| without LRN (for reference) | 1,222 | ~1.1 days |

**Yes.** The network uses about 61M parameters and a few GB of memory, which fits in 32 GB easily.

- **One run:** the paper's single CNN takes about 4 days at the paper's float32 precision
  (`channels_last` changes the memory layout, not the maths), or about 2.5 days with
  `--set train.amp=true`. The original took 5–6 days on two GTX 580s.
- **Everything:** all 10 runs (5-model ensemble plus 5 ablations) take roughly 25–40 days.
  Start with `--experiments main`, then add the ablations you care about.
- **Data loading:** pre-resizing to 256x256 is what lets the CPU keep up with the GPU.
- **Precision:** LRN is the slowest layer on Apple GPUs, and bfloat16 is the main lever. It isn't
  the paper's precision, but it changes results very little.
- **Imagenette:** the full experiment set runs in a few hours, which makes a good check of the
  setup before committing days to ImageNet. Those numbers aren't comparable to the paper's.
