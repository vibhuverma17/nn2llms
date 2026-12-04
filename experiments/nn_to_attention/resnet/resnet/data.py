"""CIFAR-10 kept on the device, with the paper's preprocessing and augmentation (Sec. 4.2):
per-pixel mean subtracted; for training, pad 4 pixels on each side, take a random 32x32 crop,
and flip horizontally at random. Testing uses the original 32x32 image only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision import datasets


class Cifar10:
    def __init__(self, root: str, device: torch.device, fake: bool = False) -> None:
        if fake:
            g = torch.Generator().manual_seed(0)
            train_x = torch.randint(0, 256, (1024, 32, 32, 3), dtype=torch.uint8, generator=g)
            train_y = torch.randint(0, 10, (1024,), generator=g)
            test_x, test_y = train_x[:256], train_y[:256]
        else:
            train = datasets.CIFAR10(root, train=True, download=True)
            test = datasets.CIFAR10(root, train=False, download=True)
            train_x, train_y = torch.from_numpy(train.data), torch.tensor(train.targets)
            test_x, test_y = torch.from_numpy(test.data), torch.tensor(test.targets)

        def to_device(x):
            return x.permute(0, 3, 1, 2).contiguous().to(device)  # uint8, NCHW

        self.device = device
        self.train_x, self.train_y = to_device(train_x), train_y.to(device)
        self.test_x, self.test_y = to_device(test_x), test_y.to(device)
        self.mean = self.train_x.float().mean(0) / 255  # the per-pixel mean image

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() / 255 - self.mean

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.size(0), x.device
        padded = F.pad(x, (4, 4, 4, 4))
        oy, ox = torch.randint(0, 9, (2, b), device=dev)
        span = torch.arange(32, device=dev)
        rows = (oy[:, None] + span)[:, None, :, None]
        cols = (ox[:, None] + span)[:, None, None, :]
        out = padded[torch.arange(b, device=dev)[:, None, None, None],
                     torch.arange(3, device=dev)[None, :, None, None], rows, cols]
        flip = torch.rand(b, device=dev) < 0.5
        return torch.where(flip[:, None, None, None], out.flip(3), out)

    def train_batches(self, batch_size: int, generator: torch.Generator):
        """Endless shuffled, augmented batches; each pass over the data is reshuffled."""
        n = self.train_x.size(0)
        while True:
            order = torch.randperm(n, generator=generator).to(self.device)
            for i in range(0, n - batch_size + 1, batch_size):
                idx = order[i:i + batch_size]
                yield self.augment(self._normalize(self.train_x[idx])), self.train_y[idx]

    def test_batches(self, batch_size: int = 1000):
        for i in range(0, self.test_x.size(0), batch_size):
            yield self._normalize(self.test_x[i:i + batch_size]), self.test_y[i:i + batch_size]
