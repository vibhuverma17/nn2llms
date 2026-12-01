"""Optimizer and learning-rate schedule (Section 5)."""

from __future__ import annotations

from torch import nn, optim

from alexnet.config import OptimConfig


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> optim.Optimizer:
    # Paper update: v <- 0.9 v - 0.0005*lr*w - lr*grad ; w <- w + v.
    # PyTorch SGD with weight_decay gives the same update.
    return optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer: optim.Optimizer, cfg: OptimConfig):
    if cfg.scheduler == "plateau":
        # "divide the learning rate by 10 when the validation error rate stopped improving"
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.plateau_patience
        )
    if cfg.scheduler == "step":
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.step_milestones, gamma=cfg.lr_factor)
    raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")


def step_scheduler(scheduler, val_top1: float) -> None:
    if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_top1)
    else:
        scheduler.step()
