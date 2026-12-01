"""Datasets and loaders."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from alexnet.config import Config
from alexnet.transforms import build_eval_transform, build_train_transform


def build_dataset(cfg: Config, split: str, ten_crop: bool = False) -> Dataset:
    train = split == "train"
    transform = build_train_transform(cfg.data) if train else build_eval_transform(cfg.data, ten_crop)

    if cfg.data.dataset == "fake":
        size = cfg.data.fake_size if train else max(cfg.data.fake_size // 4, 1)
        return datasets.FakeData(
            size=size,
            image_size=(3, cfg.data.resize, cfg.data.resize),
            num_classes=cfg.model.num_classes,
            transform=transform,
            random_offset=0 if train else 1,
        )

    if cfg.data.dataset != "imagefolder":
        raise ValueError(f"Unknown dataset {cfg.data.dataset!r}")

    root = Path(cfg.data.root) / (cfg.data.train_dir if train else cfg.data.val_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found. Expected one sub-folder of images per class.")
    ds = datasets.ImageFolder(root, transform=transform)
    if len(ds.classes) != cfg.model.num_classes:
        raise ValueError(
            f"{root} has {len(ds.classes)} classes but model.num_classes={cfg.model.num_classes}"
        )
    return ds


def build_loader(dataset: Dataset, cfg: Config, train: bool, batch_size: int | None = None) -> DataLoader:
    workers = cfg.data.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.train.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
