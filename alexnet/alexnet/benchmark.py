"""Training throughput on this machine, on synthetic tensors already on the device."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from alexnet.config import OptimConfig
from alexnet.model import AlexNet
from alexnet.optim import build_optimizer
from alexnet.paper import EXPERIMENTS
from alexnet.runtime import autocast, select_device, synchronize

IMAGENET_TRAIN = 1_281_167


def benchmark(device: str = "auto", batch_size: int = 128, steps: int = 30, amp: bool = False,
              channels_last: bool = False) -> float:
    dev = select_device(device)
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    model = AlexNet().to(dev).to(memory_format=fmt)
    opt = build_optimizer(model, OptimConfig())
    x = torch.randn(batch_size, 3, 224, 224, device=dev).contiguous(memory_format=fmt)
    y = torch.randint(0, 1000, (batch_size,), device=dev)

    def step():
        with autocast(dev, amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(5):
        step()
    synchronize(dev)
    start = time.perf_counter()
    for _ in range(steps):
        step()
    synchronize(dev)
    images_per_s = steps * batch_size / (time.perf_counter() - start)

    days = IMAGENET_TRAIN * 90 / images_per_s / 86400
    print(f"device={dev} batch={batch_size} amp={amp} channels_last={channels_last}: "
          f"{images_per_s:,.0f} img/s")
    print(f"  ImageNet: {IMAGENET_TRAIN / images_per_s / 60:.0f} min/epoch, one 90-epoch run "
          f"~{days:.1f} days, all {len(EXPERIMENTS)} runs ~{days * len(EXPERIMENTS):.0f} days")
    return images_per_s
