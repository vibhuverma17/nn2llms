"""Training and evaluation loops."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch import nn

from alexnet.config import TrainConfig
from alexnet.runtime import autocast


def topk_correct(scores: torch.Tensor, targets: torch.Tensor, ks=(1, 5)) -> list[torch.Tensor]:
    maxk = min(max(ks), scores.size(1))
    hits = scores.topk(maxk, dim=1).indices.eq(targets.unsqueeze(1))
    return [hits[:, : min(k, maxk)].any(dim=1).sum() for k in ks]


def _to_device(images, targets, device, channels_last):
    images = images.to(device, non_blocking=True)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images, targets.to(device, non_blocking=True)


def train_one_epoch(model: nn.Module, loader, optimizer, device, epoch: int, cfg: TrainConfig,
                    log=print) -> dict:
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct1 = torch.zeros((), device=device)
    correct5 = torch.zeros((), device=device)
    seen = 0
    start = time.perf_counter()
    total = len(loader) if cfg.max_steps_per_epoch is None else min(len(loader), cfg.max_steps_per_epoch)

    for step, (images, targets) in enumerate(loader):
        if step >= total:
            break
        images, targets = _to_device(images, targets, device, cfg.channels_last)
        with autocast(device, cfg.amp):
            logits = model(images)
        loss = F.cross_entropy(logits.float(), targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        n = images.size(0)
        seen += n
        c1, c5 = topk_correct(logits.detach(), targets)
        loss_sum += loss.detach() * n
        correct1 += c1
        correct5 += c5

        if (step + 1) % cfg.log_every == 0 or step + 1 == total:
            elapsed = time.perf_counter() - start
            log(f"epoch {epoch:3d} [{step + 1:5d}/{total}] loss {loss_sum.item() / seen:.4f}  "
                f"top1 {100 * correct1.item() / seen:6.2f}%  {seen / elapsed:7.1f} img/s  "
                f"lr {optimizer.param_groups[0]['lr']:.2e}")

    return {
        "loss": loss_sum.item() / max(seen, 1),
        "top1": 100 * correct1.item() / max(seen, 1),
        "top5": 100 * correct5.item() / max(seen, 1),
        "seconds": time.perf_counter() - start,
    }


@torch.no_grad()
def evaluate(models: list[nn.Module], loader, device, cfg: TrainConfig) -> dict:
    """Error rates of the softmax averaged over `models` (Table 2's "5 CNNs") and, for
    (B, 10, C, H, W) batches, over the ten test patches of Sec. 4.1."""
    for m in models:
        m.eval()
    nll, correct1, correct5, seen = 0.0, 0, 0, 0
    for images, targets in loader:
        b = targets.size(0)
        crops = images.shape[1] if images.ndim == 5 else 1
        images, targets = _to_device(images.reshape(b * crops, *images.shape[-3:]), targets,
                                     device, cfg.channels_last)
        probs = 0.0
        for m in models:
            with autocast(device, cfg.amp):
                logits = m(images)
            probs = probs + logits.float().softmax(-1).view(b, crops, -1).mean(1)
        probs = probs / len(models)

        nll += F.nll_loss(probs.clamp_min(1e-12).log(), targets, reduction="sum").item()
        c1, c5 = topk_correct(probs, targets)
        correct1 += c1.item()
        correct5 += c5.item()
        seen += b

    top1, top5 = 100 * correct1 / max(seen, 1), 100 * correct5 / max(seen, 1)
    return {"loss": nll / max(seen, 1), "top1": top1, "top5": top5,
            "top1_err": 100 - top1, "top5_err": 100 - top5, "images": seen}
