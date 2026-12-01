"""Training (Sec. 5.3-5.4): Adam (0.9, 0.98, 1e-9) with
lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5), label-smoothed cross-entropy, ~25k source
and ~25k target tokens per step (accumulated over smaller passes if needed). Checkpoints every
`save_every` steps; the run resumes from the last one."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer.config import Config
from transformer.data import BOS, PAD, collate, load, token_batches
from transformer.model import Transformer


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def lrate(step: int, cfg: Config) -> float:
    step = max(step, 1)
    return cfg.d_model ** -0.5 * min(step ** -0.5, step * cfg.warmup ** -1.5)


@torch.no_grad()
def dev_perplexity(model: Transformer, pairs, pad: int, bos: int, device, max_tokens: int) -> float:
    """Per-wordpiece perplexity without label smoothing, as in Table 3."""
    model.eval()
    nll, n = 0.0, 0
    for idx in token_batches(pairs, max_tokens, random.Random(0), shuffle=False):
        src, tgt_in, tgt_out = collate(pairs, idx, pad, bos, device)
        logits = model(src, tgt_in)
        nll += F.cross_entropy(logits.flatten(0, 1).float(), tgt_out.flatten(), ignore_index=pad, reduction="sum").item()
        n += (tgt_out != pad).sum().item()
    model.train()
    return math.exp(nll / n)


def train(cfg: Config, name: str, log=print) -> Path:
    device = select_device(cfg.device)
    data, _, bpe = load(cfg)
    pad, bos = bpe.token_to_id(PAD), bpe.token_to_id(BOS)
    out = Path(cfg.output_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    torch.manual_seed(cfg.seed)
    model = Transformer(cfg, bpe.get_vocab_size(), pad).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lrate(1, cfg), betas=(0.9, 0.98), eps=1e-9)
    step = 0
    ckpts = sorted(out.glob("step-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
    if ckpts:
        state = torch.load(ckpts[-1], map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        log(f"{name}: resumed at step {step}")
    log(f"{name}: {len(data['train']):,} pairs, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
        f"{cfg.steps:,} steps, device {device}")

    accumulate = max(1, round(cfg.batch_tokens / cfg.micro_tokens))
    rng = random.Random(cfg.seed + step)
    stream = iter(())
    tick, tokens, loss_sum = time.perf_counter(), 0, 0.0
    while step < cfg.steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(accumulate):
            idx = next(stream, None)
            if idx is None:
                stream = iter(token_batches(data["train"], cfg.micro_tokens, rng))
                idx = next(stream)
            src, tgt_in, tgt_out = collate(data["train"], idx, pad, bos, device)
            logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), tgt_out.flatten(), ignore_index=pad,
                                   label_smoothing=cfg.label_smoothing, reduction="sum")
            n = (tgt_out != pad).sum()
            (loss / n / accumulate).backward()
            tokens += n.item()
            loss_sum += loss.item()
        step += 1
        for group in opt.param_groups:
            group["lr"] = lrate(step, cfg)
        opt.step()
        if step % 100 == 0:
            log(f"{name}: step {step:,}  lr {lrate(step, cfg):.2e}  train loss {loss_sum / tokens:.3f}  "
                f"{tokens / (time.perf_counter() - tick):,.0f} target tokens/s")
            tick, tokens, loss_sum = time.perf_counter(), 0, 0.0
        if step % cfg.save_every == 0 or step == cfg.steps:
            ppl = dev_perplexity(model, data["valid"], pad, bos, device, cfg.micro_tokens)
            log(f"{name}: step {step:,}  dev perplexity {ppl:.2f}")
            with open(out / "history.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "dev_ppl": ppl}) + "\n")
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}, out / f"step-{step}.pt")
            for old in sorted(out.glob("step-*.pt"), key=lambda p: int(p.stem.split("-")[1]))[:-cfg.average_last]:
                old.unlink()
    return out
