"""Inference and BLEU (Sec. 6.1).

Test set: the average of the last checkpoints (5 for base, 20 for big). Beam size 4, length penalty
lp(Y) = ((5 + |Y|) / 6)^alpha with alpha = 0.6 (Wu et al., 2016), output length at most input + 50.
BLEU is tokenized BLEU on Moses-tokenized text with hyphenated compounds split (the convention of
the paper's tensor2tensor scripts); detokenized sacreBLEU is reported alongside.
"""

from __future__ import annotations

import re
from pathlib import Path

import sacrebleu
import torch
from sacremoses import MosesDetokenizer

from transformer.config import Config
from transformer.data import BOS, EOS, PAD
from transformer.model import Transformer


def average_checkpoints(paths: list[Path], device) -> dict:
    states = [torch.load(p, map_location=device)["model"] for p in paths]
    return {k: sum(s[k].float() for s in states) / len(states) for k in states[0]}


@torch.no_grad()
def beam_search(model: Transformer, src_ids: list[int], bos: int, eos: int, beam: int, alpha: float, device) -> list[int]:
    src = torch.tensor([src_ids], device=device)
    memory, src_mask = model.encode(src)
    seqs = torch.tensor([[bos]], device=device)
    scores = torch.zeros(1, device=device)
    finished = []
    lp = lambda n: ((5 + n) / 6) ** alpha
    for _ in range(len(src_ids) + 50):
        k = seqs.shape[0]
        logp = model.decode(seqs, memory.expand(k, -1, -1), src_mask.expand(k, -1, -1, -1))[:, -1].float().log_softmax(-1)
        total = (scores[:, None] + logp).view(-1)
        top = total.topk(min(2 * beam, total.numel()))
        keep_rows, keep_words, keep_scores = [], [], []
        for value, flat in zip(top.values.tolist(), top.indices.tolist()):
            row, word = divmod(flat, logp.shape[1])
            if word == eos:
                finished.append((seqs[row, 1:].tolist(), value / lp(seqs.shape[1])))
            elif len(keep_rows) < beam:
                keep_rows.append(row)
                keep_words.append(word)
                keep_scores.append(value)
        best_live = keep_scores[0] / lp(seqs.shape[1] + 1) if keep_scores else float("-inf")
        if len(finished) >= beam and max(f[1] for f in finished) >= best_live:
            break
        if not keep_rows:
            break
        seqs = torch.cat([seqs[keep_rows], torch.tensor(keep_words, device=device)[:, None]], dim=1)
        scores = torch.tensor(keep_scores, device=device)
    if not finished:
        finished = [(seqs[0, 1:].tolist(), scores[0].item())]
    return max(finished, key=lambda f: f[1])[0]


def _split_compounds(text: str) -> str:
    return re.sub(r"(\S)-(\S)", r"\1 ##AT##-##AT## \2", text)


def bleu(model: Transformer, pairs: list, moses_text: list, bpe, cfg: Config, device, limit: int = 0) -> dict:
    bos, eos = bpe.token_to_id(BOS), bpe.token_to_id(EOS)
    detok = MosesDetokenizer("de")
    items = list(zip(pairs, moses_text))[:limit or None]
    hyps, refs = [], []
    model.eval()
    for (src_ids, _), (_, ref) in items:
        ids = beam_search(model, src_ids, bos, eos, cfg.beam, cfg.length_penalty, device)
        hyps.append(bpe.decode(ids))
        refs.append(ref)
    tokenized = sacrebleu.corpus_bleu([_split_compounds(h) for h in hyps], [[_split_compounds(r) for r in refs]],
                                      tokenize="none").score
    detok_bleu = sacrebleu.corpus_bleu([detok.detokenize(h.split()) for h in hyps],
                                       [[detok.detokenize(r.split()) for r in refs]]).score
    return {"bleu": tokenized, "sacrebleu": detok_bleu, "sentences": len(items),
            "samples": [{"ref": refs[i], "out": hyps[i]} for i in range(min(5, len(hyps)))]}


def load_model(cfg: Config, run: Path, vocab: int, pad: int, device, average: int) -> Transformer:
    ckpts = sorted(run.glob("step-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
    if not ckpts:
        raise SystemExit(f"No checkpoints in {run}; train it first")
    model = Transformer(cfg, vocab, pad).to(device)
    model.load_state_dict(average_checkpoints(ckpts[-average:], device))
    return model
