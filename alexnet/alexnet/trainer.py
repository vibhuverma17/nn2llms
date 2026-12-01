"""Train one network end to end and evaluate it the way the paper does."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from alexnet.checkpoint import load_checkpoint, save_checkpoint
from alexnet.config import Config
from alexnet.data import build_dataset, build_loader
from alexnet.engine import evaluate, train_one_epoch
from alexnet.model import build_model
from alexnet.optim import build_optimizer, build_scheduler, step_scheduler
from alexnet.runtime import seed_everything, select_device


def final_eval(models, cfg: Config, device) -> dict:
    """Centre-patch and 10-patch (Sec. 4.1) error on the validation set."""
    centre = build_loader(build_dataset(cfg, "val"), cfg, train=False)
    ten = build_loader(build_dataset(cfg, "val", ten_crop=True), cfg, train=False,
                       batch_size=max(cfg.train.batch_size // 10, 1))
    return {"centre": evaluate(models, centre, device, cfg.train),
            "ten_crop": evaluate(models, ten, device, cfg.train)}


def train(cfg: Config, resume: Path | None = None, log=print) -> dict:
    """Writes config.yaml, metrics.jsonl, last.pt, best.pt and results.json to
    cfg.train.output_dir. Resumes from last.pt there if it exists."""
    seed_everything(cfg.train.seed)
    device = select_device(cfg.train.device)
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    train_loader = build_loader(build_dataset(cfg, "train"), cfg, train=True)
    val_loader = build_loader(build_dataset(cfg, "val"), cfg, train=False)
    model = build_model(cfg, device)
    optimizer = build_optimizer(model, cfg.optim)
    scheduler = build_scheduler(optimizer, cfg.optim)

    start_epoch, best_top1 = 0, 0.0
    resume = resume or (out / "last.pt" if (out / "last.pt").exists() else None)
    if resume:
        state = load_checkpoint(resume, model, optimizer, scheduler)
        start_epoch, best_top1 = state["epoch"] + 1, state["best_top1"]
        log(f"resumed from {resume} at epoch {start_epoch}")

    log(f"device={device}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  "
        f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  out={out}")

    for epoch in range(start_epoch, cfg.train.epochs):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, epoch, cfg.train, log)
        val_stats = evaluate([model], val_loader, device, cfg.train)
        step_scheduler(scheduler, val_stats["top1"])

        is_best = val_stats["top1"] > best_top1
        best_top1 = max(best_top1, val_stats["top1"])
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                                "train": train_stats, "val": val_stats}) + "\n")
        log(f"epoch {epoch:3d} done in {train_stats['seconds']:.0f}s | val top1 err "
            f"{val_stats['top1_err']:.2f}%  top5 err {val_stats['top5_err']:.2f}%"
            f"{'  *best*' if is_best else ''}")

        save_checkpoint(out / "last.pt", model, optimizer, scheduler, epoch, best_top1, cfg)
        if is_best:
            save_checkpoint(out / "best.pt", model, optimizer, scheduler, epoch, best_top1, cfg)

    load_checkpoint(out / "best.pt", model)
    results = final_eval([model], cfg, device)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"best checkpoint: centre top1/top5 err {results['centre']['top1_err']:.2f}/"
        f"{results['centre']['top5_err']:.2f}%, 10-crop {results['ten_crop']['top1_err']:.2f}/"
        f"{results['ten_crop']['top5_err']:.2f}%")
    return results
