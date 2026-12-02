"""Every quantitative result in the paper, and the experiments that reproduce them.

All numbers are error rates in percent, as the paper reports them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reported:
    source: str
    model: str
    split: str
    top1: float | None
    top5: float | None
    experiment: str | None = None
    why_not: str = ""


@dataclass(frozen=True)
class Ablation:
    source: str
    feature: str
    without: str
    top1_reduction: float | None
    top5_reduction: float | None
    note: str = ""


_PRETRAINED = "needs pre-training on ImageNet Fall 2011 (15M images, 22k classes) plus a 6th conv layer"
_TEST_LABELS = "ILSVRC-2012 test labels were never released"
_ILSVRC2010 = "ILSVRC-2010 data; point data.root at it to run the same pipeline"
_CIFAR_NET = "the four-layer CIFAR-10 network is not specified in the paper"

REPORTED = [
    Reported("Table 2", "1 CNN", "ILSVRC-2012 val", 40.7, 18.2, experiment="main"),
    Reported("Table 2", "5 CNNs (averaged)", "ILSVRC-2012 val", 38.1, 16.4, experiment="ensemble5"),
    Reported("Table 2", "5 CNNs (averaged)", "ILSVRC-2012 test", None, 16.4, why_not=_TEST_LABELS),
    Reported("Table 2", "1 CNN*", "ILSVRC-2012 val", 39.0, 16.6, why_not=_PRETRAINED),
    Reported("Table 2", "7 CNNs*", "ILSVRC-2012 val", 36.7, 15.4, why_not=_PRETRAINED),
    Reported("Table 2", "7 CNNs* (competition entry)", "ILSVRC-2012 test", None, 15.3, why_not=_TEST_LABELS),
    Reported("Table 2", "SIFT + FVs (runner-up)", "ILSVRC-2012 test", None, 26.2, why_not="another team's method"),
    Reported("Table 1", "CNN", "ILSVRC-2010 test", 37.5, 17.0, why_not=_ILSVRC2010),
    Reported("Footnote 5", "CNN, single centre patch", "ILSVRC-2010 test", 39.0, 18.3, why_not=_ILSVRC2010),
    Reported("Table 1", "Sparse coding (ILSVRC-2010 winner)", "ILSVRC-2010 test", 47.1, 28.2, why_not="another team's method"),
    Reported("Table 1", "SIFT + FVs", "ILSVRC-2010 test", 45.7, 25.7, why_not="another team's method"),
    Reported("Sec. 6", "CNN + 6th conv layer", "ImageNet Fall 2009", 67.4, 40.9,
             why_not="10,184-class Fall 2009 release with the authors' own 50/50 split"),
    Reported("Sec. 6", "Best prior result", "ImageNet Fall 2009", 78.1, 60.9, why_not="another team's method"),
    Reported("Sec. 3.3", "4-layer CNN with LRN (13% without)", "CIFAR-10 test", 11.0, None, why_not=_CIFAR_NET),
    Reported("Fig. 1", "ReLU reaches 25% train error 6x faster than tanh", "CIFAR-10 train", None, None,
             why_not=_CIFAR_NET),
]

ABLATIONS = [
    Ablation("Sec. 3.2", "Two-GPU net vs one-GPU net with half the kernels", "one_gpu", 1.7, 1.2),
    Ablation("Sec. 3.3", "Local response normalization", "no_lrn", 1.4, 1.2),
    Ablation("Sec. 3.4", "Overlapping pooling (z=3) vs z=2", "no_overlap", 0.4, 0.3),
    Ablation("Sec. 4.1", "PCA colour augmentation", "no_pca", 1.0, None, "paper: 'over 1%' top-1"),
    Ablation("Sec. 4.2", "Dropout", "no_dropout", None, None, "paper: 'substantial overfitting' without it"),
]

ENSEMBLE = ["main", "seed1", "seed2", "seed3", "seed4"]

EXPERIMENTS: dict[str, list[str]] = {
    "main": [],
    **{name: [f"train.seed={i}"] for i, name in enumerate(ENSEMBLE[1:], start=1)},
    # Footnote 2: the one-GPU net keeps 256 kernels in conv5.
    "one_gpu": ["model.groups=1", "model.conv_channels=[48,128,192,192,256]"],
    "no_lrn": ["model.use_lrn=false"],
    "no_overlap": ["model.pool_kernel=2"],
    "no_pca": ["data.pca_std=0"],
    "no_dropout": ["model.dropout=0"],
    # Not in the paper: the pre-AlexNet CNN, trained on the same data with the same optimizer.
    "lenet5": ["model.arch=lenet5"],
}

# Baselines that AlexNet is compared against: (run name, description).
BASELINES = [("lenet5", "LeNet-5 (LeCun et al., 1998): 2 conv layers, tanh, average pooling, 32x32 input")]
