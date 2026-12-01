"""Saving and loading training state."""

from __future__ import annotations

from pathlib import Path

import torch

from alexnet.config import Config, config_from_dict
from alexnet.model import AlexNet, build_model


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_top1: float,
                    cfg: Config) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_top1": best_top1,
        "config": cfg.to_dict(),
    }, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    return state


def load_model(path: Path, device: torch.device, overrides=()) -> tuple[AlexNet, Config]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(state["config"], overrides)
    model = build_model(cfg, device)
    model.load_state_dict(state["model"])
    return model, cfg
