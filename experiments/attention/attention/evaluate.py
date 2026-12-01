"""Beam search, BLEU and the paper's figures (Sec. 5).

BLEU is computed on Moses-tokenized text without further tokenization, like multi-bleu.perl.
"All" scores every test sentence; "No UNK" scores only sentences with no unknown word in the
source or reference, and forbids the model from generating [UNK] (Table 1's footnote).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sacrebleu  # noqa: E402
import torch  # noqa: E402

from attention.config import Config  # noqa: E402
from attention.data import BOS, EOS, UNK, Vocab  # noqa: E402
from attention.model import Seq2Seq  # noqa: E402


@torch.no_grad()
def beam_search(model: Seq2Seq, src_ids: list[int], tgt: Vocab, beam: int, device, ban_unk: bool = False,
                max_len: int = 100) -> tuple[list[int], torch.Tensor]:
    """Beam search with all live hypotheses decoded as one batch. The final pick divides each
    finished hypothesis's log-probability by its length (the paper does not say how it ranks them).
    Returns the best target ids and its attention matrix (target x source)."""
    src = torch.tensor(src_ids, device=device)[:, None]
    mask = torch.ones_like(src, dtype=torch.bool)
    enc, s, keys = model.encode(src, mask)
    seqs, scores, attns = [[tgt.index[BOS]]], torch.zeros(1, device=device), [[]]
    done = []
    for _ in range(max_len):
        k = len(seqs)
        expand = lambda t: t.expand(t.shape[0], k, *t.shape[2:]) if t is not None and t.dim() == 3 else t
        enc_k = expand(enc) if model.attend else enc.expand(k, -1)
        logits, s_new, a = model.step(torch.tensor([q[-1] for q in seqs], device=device), s,
                                      enc_k, expand(keys), mask.expand(-1, k))
        logp = torch.log_softmax(logits, dim=-1)
        if ban_unk:
            logp[:, tgt.index[UNK]] = float("-inf")
        total = (scores[:, None] + logp).view(-1)
        top = total.topk(min(beam, total.numel()))
        seqs_next, rows, scores_next, attns_next = [], [], [], []
        for value, flat in zip(top.values.tolist(), top.indices.tolist()):
            row, word = divmod(flat, logp.shape[1])
            seq = seqs[row] + [word]
            attn = attns[row] + ([a[:, row].cpu()] if a is not None else [])
            if word == tgt.index[EOS]:
                done.append((seq, value, attn))
            else:
                seqs_next.append(seq)
                rows.append(row)
                scores_next.append(value)
                attns_next.append(attn)
        if len(done) >= beam or not seqs_next:
            break
        seqs, attns = seqs_next, attns_next
        scores = torch.tensor(scores_next, device=device)
        s = s_new[rows]
    finished = done or list(zip(seqs, scores.tolist(), attns))
    best = max(finished, key=lambda h: h[1] / len(h[0]))
    return best[0][1:], (torch.stack(best[2]) if best[2] else torch.zeros(0))


def evaluate(cfg: Config, checkpoint: Path, data: dict, src: Vocab, tgt: Vocab, device, limit: int = 0) -> dict:
    model = Seq2Seq(cfg, len(src.words), len(tgt.words)).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    model.eval()
    test = data["test"][:limit] if limit else data["test"]
    hyps, hyps_nounk, refs, keep, examples = [], [], [], [], []
    for k, (en, fr) in enumerate(test):
        ids, attn = beam_search(model, src.encode(en), tgt, cfg.beam, device)
        hyps.append(" ".join(tgt.decode(ids)))
        refs.append(" ".join(fr))
        clean = not src.has_unk(en) and not tgt.has_unk(fr)
        keep.append(clean)
        hyps_nounk.append(" ".join(tgt.decode(beam_search(model, src.encode(en), tgt, cfg.beam, device, ban_unk=True)[0]))
                          if clean else "")
        if len(examples) < 4 and 10 <= len(en) <= 25 and attn.numel():
            examples.append({"src": en + ["</s>"], "out": tgt.decode(ids) + ["</s>"], "attn": attn.tolist()})
    bleu = lambda h, r: sacrebleu.corpus_bleu(h, [r], tokenize="none").score
    by_length = {}
    for lo in range(0, 60, 10):
        idx = [i for i, (en, _) in enumerate(test) if lo < len(en) <= lo + 10]
        if idx:
            by_length[f"{lo + 1}-{lo + 10}"] = bleu([hyps[i] for i in idx], [refs[i] for i in idx])
    return {"bleu_all": bleu(hyps, refs),
            "bleu_no_unk": bleu([h for h, k in zip(hyps_nounk, keep) if k], [r for r, k in zip(refs, keep) if k]),
            "no_unk_sentences": sum(keep), "sentences": len(test), "bleu_by_length": by_length,
            "examples": examples, "samples": [{"src": " ".join(test[i][0]), "ref": refs[i], "out": hyps[i]} for i in range(5)]}


def plot(results: dict, out: Path) -> list[Path]:
    saved = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in sorted(results.items()):
        bins = list(r["bleu_by_length"])
        ax.plot(range(len(bins)), [r["bleu_by_length"][b] for b in bins], "o-", label=name)
        ax.set_xticks(range(len(bins)), bins)
    ax.set(xlabel="source sentence length (words)", ylabel="BLEU", title="Fig. 2: BLEU by sentence length")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig2_bleu_by_length.png", dpi=120)
    saved.append(out / "fig2_bleu_by_length.png")
    search = [r for name, r in results.items() if name.startswith("rnnsearch") and r["examples"]]
    if search:
        examples = search[-1]["examples"]
        fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 5))
        for ax, ex in zip(axes if len(examples) > 1 else [axes], examples):
            ax.imshow(ex["attn"], cmap="gray", aspect="auto")
            ax.set_xticks(range(len(ex["src"])), ex["src"], rotation=90, fontsize=8)
            ax.set_yticks(range(len(ex["out"])), ex["out"], fontsize=8)
        fig.suptitle("Fig. 3: RNNsearch alignments (white = high attention weight)")
        fig.tight_layout()
        fig.savefig(out / "fig3_alignments.png", dpi=120)
        saved.append(out / "fig3_alignments.png")
    return saved
