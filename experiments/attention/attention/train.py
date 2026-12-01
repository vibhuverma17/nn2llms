"""Training (Appendix B.2): Adadelta (rho 0.95, eps 1e-6), gradient L2 norm rescaled to at most 1,
minibatches of 80, for a fixed wall-clock budget. Checkpoints the model with the best
validation likelihood and resumes from the last checkpoint."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from attention.config import Config
from attention.data import BOS, Vocab, batches, load
from attention.model import Seq2Seq


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def pad(seqs: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    """(time, batch) ids and mask."""
    width = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=device).T
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device, dtype=torch.bool).T
    return ids, mask


def batch_loss(model: Seq2Seq, batch, tgt: Vocab, device) -> torch.Tensor:
    src_ids, src_mask = pad([s for s, _ in batch], device)
    tgt_ids, tgt_mask = pad([t for _, t in batch], device)
    return model(src_ids, src_mask, tgt_ids, tgt_mask.float(), tgt.index[BOS])


@torch.no_grad()
def valid_nll(model: Seq2Seq, pairs, src: Vocab, tgt: Vocab, cfg: Config, device) -> float:
    model.eval()
    items = [(src.encode(en), tgt.encode(fr)) for en, fr in pairs if len(en) <= cfg.max_len and len(fr) <= cfg.max_len]
    items.sort(key=lambda p: len(p[1]))
    total = sum(batch_loss(model, items[i:i + cfg.batch], tgt, device).item() * sum(len(t) for _, t in items[i:i + cfg.batch])
                for i in range(0, len(items), cfg.batch))
    model.train()
    return total / sum(len(t) for _, t in items)


def train(cfg: Config, log=print) -> Path:
    device = select_device(cfg.device)
    data, src, tgt = load(cfg)
    out = Path(cfg.output_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    model = Seq2Seq(cfg, len(src.words), len(tgt.words)).to(device)
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0, rho=0.95, eps=1e-6)
    state = {"updates": 0, "seconds": 0.0, "best_valid": float("inf")}
    if (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        log(f"{cfg.name}: resumed at update {state['updates']}")
    log(f"{cfg.name}: {len(data['train']):,} training pairs, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
        f"parameters, device {device}, budget {cfg.hours} h")

    stream = batches(data["train"], src, tgt, cfg, random.Random(cfg.seed + state["updates"]))
    tick, running = time.perf_counter(), 0.0
    while state["seconds"] < cfg.hours * 3600:
        loss = batch_loss(model, next(stream), tgt, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state["updates"] += 1
        running = 0.99 * running + 0.01 * loss.item() if state["updates"] > 1 else loss.item()
        if state["updates"] % cfg.valid_every == 0:
            now = time.perf_counter()
            state["seconds"] += now - tick
            tick = now
            v = valid_nll(model, data["valid"], src, tgt, cfg, device)
            log(f"{cfg.name}: update {state['updates']:,}  {state['seconds'] / 3600:.2f} h  train NLL {running:.3f}  "
                f"valid NLL {v:.3f}")
            with open(out / "history.jsonl", "a") as f:
                f.write(json.dumps({"updates": state["updates"], "hours": state["seconds"] / 3600,
                                    "train_nll": running, "valid_nll": v}) + "\n")
            if v < state["best_valid"]:
                state["best_valid"] = v
                torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, out / "best.pt")
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "state": state}, out / "last.pt")
    return out
