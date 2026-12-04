from __future__ import annotations

from pathlib import Path

import torch
from torchvision import transforms as T

from alexnet.config import DataConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGENET_EIGVAL = torch.tensor([0.2175, 0.0188, 0.0045])
IMAGENET_EIGVEC = torch.tensor([
    [-0.5675, 0.7192, 0.4009],
    [-0.5808, -0.0045, -0.8140],
    [-0.5836, -0.6948, 0.4203],
])


class PCALighting:
    def __init__(self, std: float, eigval: torch.Tensor, eigvec: torch.Tensor) -> None:
        self.std, self.eigval, self.eigvec = std, eigval, eigvec

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return img
        alpha = torch.randn(3) * self.std
        rgb = self.eigvec @ (alpha * self.eigval)
        return img + rgb.view(3, 1, 1)


class SubtractMean:
    def __init__(self, mean: torch.Tensor) -> None:
        self.mean = mean

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return img * 255.0 - self.mean


class StackCrops:
    def __call__(self, crops) -> torch.Tensor:
        return torch.stack(crops)


def load_stats(cfg: DataConfig) -> dict | None:
    if not cfg.stats_file:
        return None
    path = Path(cfg.stats_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Create it with: uv run python run.py stats"
        )
    return torch.load(path, map_location="cpu")


def _normalize(cfg: DataConfig, stats: dict | None):
    if cfg.normalization == "paper":
        if stats is not None:
            return SubtractMean(stats["mean_image"])
        return SubtractMean(torch.tensor(IMAGENET_MEAN).view(3, 1, 1) * 255.0)
    if cfg.normalization == "standard":
        return T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    raise ValueError(f"Unknown normalization {cfg.normalization!r}")


def _to_256(cfg: DataConfig) -> list:
    return [T.Resize(cfg.resize), T.CenterCrop(cfg.resize), T.ToTensor()]


def build_train_transform(cfg: DataConfig):
    stats = load_stats(cfg)
    eigval = stats["eigval"] if stats is not None else IMAGENET_EIGVAL
    eigvec = stats["eigvec"] if stats is not None else IMAGENET_EIGVEC
    return T.Compose([
        *_to_256(cfg),
        PCALighting(cfg.pca_std, eigval, eigvec),
        _normalize(cfg, stats),
        T.RandomCrop(cfg.crop),
        T.RandomHorizontalFlip(),
    ])


def build_eval_transform(cfg: DataConfig, ten_crop: bool = False):
    stats = load_stats(cfg)
    crop = [T.TenCrop(cfg.crop), StackCrops()] if ten_crop else [T.CenterCrop(cfg.crop)]
    return T.Compose([*_to_256(cfg), _normalize(cfg, stats), *crop])
