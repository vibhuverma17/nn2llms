"""Training-set statistics the paper's preprocessing needs.

- mean image: "the mean activity over the training set" for each pixel (Sec. 2)
- eigenvalues/eigenvectors of the 3x3 RGB covariance "throughout the ImageNet training set" (Sec. 4.1)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision import transforms as T


def compute_stats(train_dir: Path, out: Path, size: int = 256, max_images: int | None = None,
                  workers: int = 8, batch_size: int = 64) -> dict:
    ds = datasets.ImageFolder(train_dir, transform=T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()]))
    if max_images and max_images < len(ds):
        ds = Subset(ds, torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:max_images].tolist())
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers)

    sum_image = torch.zeros(3, size, size, dtype=torch.float64)
    sum_rgb = torch.zeros(3, dtype=torch.float64)
    sum_outer = torch.zeros(3, 3, dtype=torch.float64)
    n_images = n_pixels = 0
    for i, (x, _) in enumerate(loader):
        x = x.double()
        sum_image += x.sum(0)
        pixels = x.permute(1, 0, 2, 3).reshape(3, -1)
        sum_rgb += pixels.sum(1)
        sum_outer += pixels @ pixels.T
        n_images += x.size(0)
        n_pixels += pixels.size(1)
        if i % 200 == 0:
            print(f"\rstats: {n_images:,}/{len(ds):,} images", end="", flush=True)

    mean_rgb = sum_rgb / n_pixels
    cov = sum_outer / n_pixels - torch.outer(mean_rgb, mean_rgb)
    eigval, eigvec = torch.linalg.eigh(cov)                 # ascending
    stats = {
        "mean_image": (sum_image / n_images * 255).float(),  # 0-255 scale, (3, 256, 256)
        "eigval": eigval.flip(0).float(),                    # [0, 1] pixel scale, descending
        "eigvec": eigvec.flip(1).float(),                    # columns are p1, p2, p3
        "num_images": n_images,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, out)
    print(f"\rstats: {n_images:,} images -> {out}  mean RGB {(mean_rgb * 255).tolist()}  "
          f"eigenvalues {stats['eigval'].tolist()}")
    return stats
