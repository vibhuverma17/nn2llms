from __future__ import annotations

import time

import numpy as np
import torch

from word2vec.model import Word2Vec


def keep_probability(counts: np.ndarray, t: float, formula: str = "paper") -> np.ndarray:
    """Subsampling of frequent words. The paper (2013b, Eq. 5) discards word w with probability
    1 - sqrt(t / f(w)); the released word2vec.c keeps it with probability (sqrt(f/t) + 1) * t/f, which
    keeps more of each word."""
    if t <= 0:
        return np.ones(len(counts))
    f = counts / counts.sum()
    keep = np.sqrt(t / f) if formula == "paper" else (np.sqrt(f / t) + 1) * t / f
    return np.minimum(1.0, keep)


def skipgram_pairs(ids: np.ndarray, window: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """For each position draw R uniformly in 1..window and pair the word with the R words on each side
    (2013a, Sec. 3.2): nearer words are used more often, which weights them more."""
    reach = rng.integers(1, window + 1, size=len(ids))
    centers, contexts = [], []
    for d in range(1, window + 1):
        ok = reach[:-d] >= d
        centers += [ids[:-d][ok], ids[d:][reach[d:] >= d]]
        contexts += [ids[d:][ok], ids[:-d][reach[d:] >= d]]
    return np.concatenate(centers), np.concatenate(contexts)


def cbow_windows(ids: np.ndarray, window: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """For each position, the up-to-2R surrounding words (R drawn in 1..window) as a padded row."""
    n = len(ids)
    reach = rng.integers(1, window + 1, size=n)
    offsets = np.concatenate([np.arange(-window, 0), np.arange(1, window + 1)])
    pos = np.arange(n)[:, None] + offsets[None, :]
    mask = (np.abs(offsets)[None, :] <= reach[:, None]) & (pos >= 0) & (pos < n)
    return ids[np.clip(pos, 0, n - 1)], mask


def train(corpus: np.ndarray, counts: np.ndarray, *, arch: str, dim: int, window: int, negative: int,
          sample: float, epochs: int, formula: str = "paper", lr0: float, batch: int, device: str, seed: int,
          chunk: int = 1_000_000, log=print) -> tuple[torch.Tensor, dict]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Word2Vec(len(counts), dim, counts, device, seed)
    keep = keep_probability(counts, sample, formula)
    total = epochs * len(corpus)
    seen, start = 0, time.time()
    trained_words = 0
    for epoch in range(epochs):
        for lo in range(0, len(corpus), chunk):
            raw = corpus[lo:lo + chunk]
            ids = raw[rng.random(len(raw)) < keep[raw]]
            trained_words += len(ids)
            # learning rate decays linearly to ~0 over all training (2013a, Sec. 4.2), floored as in word2vec.c
            lr = max(lr0 * (1 - seen / total), lr0 * 1e-4)
            if arch == "skipgram":
                c, x = skipgram_pairs(ids, window, rng)
                order = rng.permutation(len(c))
                c = torch.from_numpy(c[order]).to(device)
                x = torch.from_numpy(x[order]).to(device)
                for i in range(0, len(c), batch):
                    model.step_skipgram(c[i:i + batch], x[i:i + batch], negative, lr)
            else:
                ctx, mask = cbow_windows(ids, window, rng)
                order = rng.permutation(len(ids))
                tgt = torch.from_numpy(ids[order]).to(device)
                ctx = torch.from_numpy(ctx[order]).to(device)
                mask = torch.from_numpy(mask[order]).to(device)
                for i in range(0, len(tgt), batch):
                    model.step_cbow(ctx[i:i + batch], mask[i:i + batch], tgt[i:i + batch], negative, lr)
            seen += len(raw)
            if (lo // chunk) % 5 == 0:
                log(f"  epoch {epoch + 1} {100 * seen / total:5.1f}%  lr {lr:.5f}  {time.time() - start:6.0f}s")
    if device == "mps":
        torch.mps.synchronize()
    return model.vectors(), {"seconds": time.time() - start, "trained_words": int(trained_words)}
