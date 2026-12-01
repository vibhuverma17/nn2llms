"""Every quantitative result in the paper, and the experiments that reproduce them.
All numbers are error rates in percent."""

from __future__ import annotations

PLAIN_DEPTHS = (20, 32, 44, 56)
RESNET_DEPTHS = (20, 32, 44, 56, 110)
RESNET110_SEEDS = ("resnet110", "resnet110_s1", "resnet110_s2", "resnet110_s3", "resnet110_s4")


def _net(depth: int, residual: bool, seed: int = 0) -> list[str]:
    overrides = [f"model.depth={depth}", f"model.residual={str(residual).lower()}"]
    if depth >= 110:
        # Sec. 4.2: lr 0.01 until training error < 80% (about 400 iterations), then 0.1.
        overrides.append("optim.warmup_lr=0.01")
    if seed:
        overrides.append(f"train.seed={seed}")
    return overrides


EXPERIMENTS: dict[str, list[str]] = {
    **{f"plain{d}": _net(d, False) for d in (*PLAIN_DEPTHS, 110)},
    **{f"resnet{d}": _net(d, True) for d in (*RESNET_DEPTHS, 1202)},
    **{name: _net(110, True, seed) for seed, name in enumerate(RESNET110_SEEDS) if seed},
}

GROUPS = {
    "fig1": ["plain20", "plain56"],
    "fig6": [*(f"plain{d}" for d in PLAIN_DEPTHS), *(f"resnet{d}" for d in RESNET_DEPTHS)],
    "table6": [*(f"resnet{d}" for d in RESNET_DEPTHS), *RESNET110_SEEDS[1:], "resnet1202"],
}
GROUPS["all"] = list(dict.fromkeys([*GROUPS["fig6"], *GROUPS["table6"], "plain110"]))

# Table 6: CIFAR-10 test error. (depth, params in millions, error)
TABLE6_RESNET = [(20, 0.27, 8.75), (32, 0.46, 7.51), (44, 0.66, 7.17), (56, 0.85, 6.97),
                 (110, 1.7, 6.43), (1202, 19.4, 7.93)]
TABLE6_RESNET110_MEAN_STD = (6.61, 0.16)
TABLE6_OTHERS = [("Maxout", "9.38"), ("NIN", "8.81"), ("DSN", "8.22"),
                 ("FitNet, 19 layers, 2.5M", "8.39"), ("Highway, 19 layers, 2.3M", "7.54 (7.72±0.16)"),
                 ("Highway, 32 layers, 1.25M", "8.80")]

_IMAGENET = "ImageNet ResNets take weeks on one Mac; ../alexnet has the ImageNet data pipeline"
_DETECTION = "needs a Faster R-CNN detection pipeline on PASCAL VOC / COCO"

# (source, model, metric, paper value, why it is not reproduced here)
NOT_REPRODUCED = [
    ("Table 2", "plain-18 / ResNet-18", "ImageNet val top-1, 10-crop", "27.94 / 27.88", _IMAGENET),
    ("Table 2", "plain-34 / ResNet-34", "ImageNet val top-1, 10-crop", "28.54 / 25.03", _IMAGENET),
    ("Table 3", "VGG-16", "ImageNet val top-1 / top-5, 10-crop", "28.07 / 9.33", "another method"),
    ("Table 3", "GoogLeNet", "ImageNet val top-5, 10-crop", "9.15", "another method"),
    ("Table 3", "PReLU-net", "ImageNet val top-1 / top-5, 10-crop", "24.27 / 7.38", "another method"),
    ("Table 3", "plain-34", "ImageNet val top-1 / top-5, 10-crop", "28.54 / 10.02", _IMAGENET),
    ("Table 3", "ResNet-34 A", "ImageNet val top-1 / top-5, 10-crop", "25.03 / 7.76", _IMAGENET),
    ("Table 3", "ResNet-34 B", "ImageNet val top-1 / top-5, 10-crop", "24.52 / 7.46", _IMAGENET),
    ("Table 3", "ResNet-34 C", "ImageNet val top-1 / top-5, 10-crop", "24.19 / 7.40", _IMAGENET),
    ("Table 3", "ResNet-50", "ImageNet val top-1 / top-5, 10-crop", "22.85 / 6.71", _IMAGENET),
    ("Table 3", "ResNet-101", "ImageNet val top-1 / top-5, 10-crop", "21.75 / 6.05", _IMAGENET),
    ("Table 3", "ResNet-152", "ImageNet val top-1 / top-5, 10-crop", "21.43 / 5.71", _IMAGENET),
    ("Table 4", "VGG (ILSVRC'14)", "ImageNet test top-5, single model", "8.43", "another method"),
    ("Table 4", "GoogLeNet (ILSVRC'14)", "ImageNet val top-5, single model", "7.89", "another method"),
    ("Table 4", "VGG (v5)", "ImageNet val top-1 / top-5, single model", "24.4 / 7.1", "another method"),
    ("Table 4", "PReLU-net", "ImageNet val top-1 / top-5, single model", "21.59 / 5.71", "another method"),
    ("Table 4", "BN-inception", "ImageNet val top-1 / top-5, single model", "21.99 / 5.81", "another method"),
    ("Table 4", "ResNet-34 B", "ImageNet val top-1 / top-5, single model", "21.84 / 5.71", _IMAGENET),
    ("Table 4", "ResNet-34 C", "ImageNet val top-1 / top-5, single model", "21.53 / 5.60", _IMAGENET),
    ("Table 4", "ResNet-50", "ImageNet val top-1 / top-5, single model", "20.74 / 5.25", _IMAGENET),
    ("Table 4", "ResNet-101", "ImageNet val top-1 / top-5, single model", "19.87 / 4.60", _IMAGENET),
    ("Table 4", "ResNet-152", "ImageNet val top-1 / top-5, single model", "19.38 / 4.49", _IMAGENET),
    ("Table 5", "VGG (ILSVRC'14)", "ImageNet test top-5, ensemble", "7.32", "another method"),
    ("Table 5", "GoogLeNet (ILSVRC'14)", "ImageNet test top-5, ensemble", "6.66", "another method"),
    ("Table 5", "VGG (v5)", "ImageNet test top-5, ensemble", "6.8", "another method"),
    ("Table 5", "PReLU-net", "ImageNet test top-5, ensemble", "4.94", "another method"),
    ("Table 5", "BN-inception", "ImageNet test top-5, ensemble", "4.82", "another method"),
    ("Table 5", "ResNet (ILSVRC'15)", "ImageNet test top-5, ensemble", "3.57", _IMAGENET),
    ("Table 7", "VGG-16 / ResNet-101", "PASCAL VOC 07 test mAP", "73.2 / 76.4", _DETECTION),
    ("Table 7", "VGG-16 / ResNet-101", "PASCAL VOC 12 test mAP", "70.4 / 73.8", _DETECTION),
    ("Table 8", "VGG-16 / ResNet-101", "COCO val mAP@.5", "41.5 / 48.4", _DETECTION),
    ("Table 8", "VGG-16 / ResNet-101", "COCO val mAP@[.5,.95]", "21.2 / 27.2", _DETECTION),
]
