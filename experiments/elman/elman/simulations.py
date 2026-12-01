"""The paper's four simulations. Each trains an SRN, measures what the paper reports, saves its
figure, and returns a JSON-able summary."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # noqa: E402

from elman import tasks  # noqa: E402
from elman.srn import SRN  # noqa: E402


def _rms(outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.sqrt(((outputs - targets) ** 2).mean(axis=1))


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.name


def xor(out: Path, rng: np.random.Generator, lr: float, log=print) -> dict:
    """1 input, 2 hidden, 1 output; 600 passes over a 3,000-bit stream; predict the next bit."""
    bits = tasks.xor_stream(3000, rng)
    net = SRN(1, 2, 1, rng, lr=lr)
    net.train(bits[:-1, None], bits[1:, None], passes=600, log=log)
    test = tasks.xor_stream(3600, rng)
    _, y = net.run(test[:-1, None])
    err = np.abs(y[:, 0] - test[1:])
    # The target at step t is bit t+1; it is predictable only when that bit is an XOR result.
    phase = (np.arange(len(err)) + 1) % 3
    by_phase = {int(p): float(err[phase == p].mean()) for p in range(3)}
    curve = err[:len(err) // 12 * 12].reshape(-1, 12).mean(axis=0)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(12), curve, "o-")
    ax.set(xlabel="cycle", ylabel="error", title="Fig. 3: temporal XOR, error over 12 steps")
    return {"error_by_target_position": by_phase, "predictable_error": by_phase[2],
            "unpredictable_error": (by_phase[0] + by_phase[1]) / 2, "figure": _save(fig, out / "fig3_xor.png")}


def letters(out: Path, rng: np.random.Generator, lr: float, log=print) -> dict:
    """6 input, 20 hidden, 6 output; 200 passes; tested on a new sequence with the same rules."""
    train = tasks.letter_stream(1000, rng)
    x = tasks.encode_letters(train)
    net = SRN(6, 20, 6, rng, lr=lr)
    net.train(x[:-1], x[1:], passes=200, log=log)
    test = tasks.letter_stream(1000, rng)
    xt = tasks.encode_letters(test)
    net.reset()
    _, y = net.run(xt[:-1])
    err = _rms(y, xt[1:])
    targets = test[1:]
    consonant = np.array([c in "bdg" for c in targets])
    bit_err = np.abs(y - xt[1:])
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5))
    span = slice(0, 20)
    a.plot(err[span], "o-")
    a.set_xticks(range(20), [f"({c})" for c in targets[span]])
    a.set(ylabel="RMS error", title="Fig. 4: letter prediction error (target in parentheses)")
    for bit, name in ((0, "bit 1: Consonant"), (3, "bit 4: High")):
        b.plot(bit_err[span, bit], "o-", label=name)
    b.set_xticks(range(20), [f"({c})" for c in targets[span]])
    b.set(ylabel="error", title="Fig. 5: error on single bits")
    b.legend()
    return {"error_predicting_consonants": float(err[consonant].mean()),
            "error_predicting_vowels": float(err[~consonant].mean()),
            "bit1_consonant_error_at_consonants": float(bit_err[consonant, 0].mean()),
            "bit4_high_error_at_consonants": float(bit_err[consonant, 3].mean()),
            "figure": _save(fig, out / "fig4_5_letters.png")}


def words(out: Path, rng: np.random.Generator, lr: float, log=print) -> dict:
    """5 input, 20 hidden, 5 output; 200 sentences of 4-9 words; 10 passes; predict the next letter."""
    sents = tasks.word_sentences(200, rng)
    stream = [w for s in sents for w in s]
    text = "".join(stream)
    onset = np.zeros(len(text), dtype=bool)
    pos = 0
    for w in stream:
        onset[pos] = True
        pos += len(w)
    x = tasks.encode_alphabet(text)
    net = SRN(5, 20, 5, rng, lr=lr)
    net.train(x[:-1], x[1:], passes=10, log=log)
    net.reset()
    _, y = net.run(x[:-1])
    err = _rms(y, x[1:])
    target_onset = onset[1:]
    fig, ax = plt.subplots(figsize=(10, 3))
    span = slice(0, 45)
    ax.plot(err[span], "o-")
    ax.set_xticks(range(45), list(text[1:46]))
    ax.set(ylabel="RMS error", title="Fig. 6: error at each letter (word onsets should peak)")
    return {"words": len(stream), "letters": len(text), "lexicon_size": len(tasks.WORDS_LEXICON),
            "error_at_word_onsets": float(err[target_onset].mean()),
            "error_inside_words": float(err[~target_onset].mean()),
            "figure": _save(fig, out / "fig6_words.png")}


def _word_vectors(net: SRN, sents: list[list[str]]) -> dict[str, np.ndarray]:
    stream = [w for s in sents for w in s]
    net.reset()
    hidden, _ = net.run(tasks.one_hot_words(stream))
    return {w: hidden[[i for i, s in enumerate(stream) if s == w]].mean(axis=0) for w in sorted(set(stream))}


def _tree(vectors: dict[str, np.ndarray], title: str, path: Path) -> tuple[np.ndarray, list[str], str]:
    names = list(vectors)
    z = linkage(np.array([vectors[n] for n in names]), method="average", metric="euclidean")
    fig, ax = plt.subplots(figsize=(6, 7))
    dendrogram(z, labels=names, orientation="right", ax=ax)
    ax.set_title(title)
    return z, names, _save(fig, path)


def _purity(z: np.ndarray, names: list[str], groups: list[set[str]]) -> float:
    """How well the top 2-way split of the tree matches two known groups (1.0 = exactly)."""
    labels = fcluster(z, 2, criterion="maxclust")
    match = sum(max(sum(n in g for n, l in zip(names, labels) if l == k) for g in groups)
                for k in set(labels))
    return match / len(names)


def sentences(out: Path, rng: np.random.Generator, lr: float, log=print) -> dict:
    """31 input, 150 hidden, 31 output; 10,000 sentences; 6 passes; predict the next word."""
    sents = tasks.sentences(10_000, rng)
    stream = [w for s in sents for w in s]
    x = tasks.one_hot_words(stream)
    net = SRN(31, 150, 31, rng, lr=lr)
    net.train(x[:-1], x[1:], passes=6, log=log)

    net.reset()
    _, y = net.run(x[:-1])
    likelihood = tasks.successor_likelihoods(sents)
    dist_actual = np.linalg.norm(y - x[1:], axis=1)
    dist_like = np.linalg.norm(y - likelihood, axis=1)
    rms_like = np.sqrt(((y - likelihood) ** 2).mean(axis=1))
    cosine = (y * likelihood).sum(1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(likelihood, axis=1))

    vectors = _word_vectors(net, sents)
    z, names, fig7 = _tree(vectors, "Fig. 7: hidden-unit clusters of the 29 words", out / "fig7_clusters.png")
    nouns = tasks.NOUNS
    noun_vecs = {n: vectors[n] for n in names if n in nouns}
    zn = linkage(np.array(list(noun_vecs.values())), method="average")
    animate = {n for n in noun_vecs if n in tasks.ANIMATE}

    zog_sents = tasks.sentences(10_000, rng, replace={"man": "zog"})
    zog_vectors = _word_vectors(net, zog_sents)
    _, _, fig8 = _tree(zog_vectors, "Fig. 8: with the novel word ZOG in place of MAN", out / "fig8_zog.png")
    others = {w: v for w, v in zog_vectors.items() if w != "zog"}
    nearest = min(others, key=lambda w: np.linalg.norm(others[w] - zog_vectors["zog"]))

    return {"words_in_stream": len(stream),
            "error_vs_actual_successor": float(dist_actual.mean()),
            "error_vs_likelihood_vector": float(dist_like.mean()),
            "rms_vs_likelihood_vector": [float(rms_like.mean()), float(rms_like.std())],
            "cosine_vs_likelihood_vector": [float(cosine.mean()), float(cosine.std())],
            "noun_verb_split_purity": _purity(z, names, [nouns, set(names) - nouns]),
            "animate_inanimate_split_purity": _purity(zn, list(noun_vecs), [animate, set(noun_vecs) - animate]),
            "zog_nearest_word": nearest, "zog_nearest_is_human": nearest in tasks.CATEGORIES["NOUN-HUM"],
            "figures": [fig7, fig8]}


SIMULATIONS = {"xor": xor, "letters": letters, "words": words, "sentences": sentences}
