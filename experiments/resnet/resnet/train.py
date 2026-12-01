"""Train one network for 64k iterations, logging training and test error as in Fig. 6."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from resnet.config import Config
from resnet.data import Cifar10
from resnet.model import CifarNet


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def scheduled_lr(it: int, cfg: Config) -> float:
    return cfg.optim.lr * cfg.optim.gamma ** sum(it >= m for m in cfg.optim.milestones)


@torch.no_grad()
def evaluate(model: nn.Module, data: Cifar10, cfg: Config, device) -> tuple[float, float]:
    model.eval()
    wrong, loss, seen = 0, 0.0, 0
    for x, y in data.test_batches():
        with autocast(device, cfg.train.amp):
            logits = model(x).float()
        wrong += (logits.argmax(1) != y).sum().item()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        seen += y.size(0)
    model.train()
    return 100 * wrong / seen, loss / seen


@torch.no_grad()
def layer_response_std(model: nn.Module, data: Cifar10) -> list[float]:
    """Fig. 7: std of every 3x3 layer's output after BN, before ReLU/addition, over the test set."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    sums = [[0.0, 0.0, 0] for _ in bns]

    def hook(stats):
        def record(_module, _inputs, out):
            stats[0] += out.float().sum().item()
            stats[1] += out.float().pow(2).sum().item()
            stats[2] += out.numel()
        return record

    handles = [bn.register_forward_hook(hook(s)) for bn, s in zip(bns, sums)]
    model.eval()
    for x, _ in data.test_batches():
        model(x)
    for h in handles:
        h.remove()
    return [max(sq / n - (s / n) ** 2, 0.0) ** 0.5 for s, sq, n in sums]


def train(cfg: Config, name: str, log=print) -> dict:
    """Writes config.yaml, history.jsonl, last.pt and results.json to <output_dir>/<name>,
    resuming from last.pt if it exists."""
    torch.manual_seed(cfg.train.seed)
    device = select_device(cfg.train.device)
    out = Path(cfg.train.output_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    data = Cifar10(cfg.data.root, device, cfg.data.fake)
    model = CifarNet(cfg.model.depth, cfg.model.residual).to(device)
    if cfg.train.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.optim.lr, momentum=cfg.optim.momentum,
                          weight_decay=cfg.optim.weight_decay)

    start, warming = 0, cfg.optim.warmup_lr is not None
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, warming = state["iter"], state["warming"]
        log(f"{name}: resumed at iteration {start}")
    params = sum(p.numel() for p in model.parameters())
    log(f"{name}: {cfg.model.depth} layers, {'residual' if cfg.model.residual else 'plain'}, "
        f"{params / 1e6:.2f}M params, device={device}")

    batches = data.train_batches(cfg.train.batch_size, torch.Generator().manual_seed(cfg.train.seed + start))
    wrong = torch.zeros((), device=device)
    loss_sum = torch.zeros((), device=device)
    seen, warm_wrong, warm_seen = 0, 0, 0
    tick = time.perf_counter()

    for it in range(start, cfg.train.iterations):
        lr = cfg.optim.warmup_lr if warming else scheduled_lr(it, cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = next(batches)
        if cfg.train.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(device, cfg.train.amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        batch_wrong = (logits.detach().argmax(1) != y).sum()
        wrong += batch_wrong
        loss_sum += loss.detach() * y.size(0)
        seen += y.size(0)

        if warming:
            warm_wrong += batch_wrong.item()
            warm_seen += y.size(0)
            if (it + 1) % 50 == 0:
                if 100 * warm_wrong / warm_seen < cfg.optim.warmup_until_err:
                    warming = False
                    log(f"{name}: warm-up done at iteration {it + 1}, lr back to {cfg.optim.lr}")
                warm_wrong, warm_seen = 0, 0

        if (it + 1) % cfg.train.eval_every == 0 or it + 1 == cfg.train.iterations:
            test_err, test_loss = evaluate(model, data, cfg, device)
            record = {"iter": it + 1, "lr": lr,
                      "train_err": 100 * wrong.item() / seen, "train_loss": loss_sum.item() / seen,
                      "test_err": test_err, "test_loss": test_loss,
                      "seconds": time.perf_counter() - tick}
            with open(out / "history.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            tmp = out / "last.tmp"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "iter": it + 1, "warming": warming}, tmp)
            tmp.replace(out / "last.pt")
            log(f"{name}: iter {it + 1:6d}  lr {lr:.3g}  train err {record['train_err']:5.2f}%  "
                f"test err {test_err:5.2f}%  ({seen / record['seconds']:.0f} img/s)")
            wrong.zero_()
            loss_sum.zero_()
            seen, tick = 0, time.perf_counter()

    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    results = {"name": name, "depth": cfg.model.depth, "residual": cfg.model.residual,
               "params": params, "train_err": history[-1]["train_err"], "test_err": history[-1]["test_err"],
               "fake_data": cfg.data.fake, "responses": layer_response_std(model, data)}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    return results
