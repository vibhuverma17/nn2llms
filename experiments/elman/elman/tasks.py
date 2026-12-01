"""The four input streams of the paper, generated from its descriptions."""

from __future__ import annotations

import numpy as np

# ---- Temporal XOR: pairs of random bits, each followed by their XOR.


def xor_stream(n_bits: int, rng: np.random.Generator) -> np.ndarray:
    pairs = rng.integers(0, 2, (n_bits // 3, 2))
    return np.column_stack([pairs, pairs[:, 0] ^ pairs[:, 1]]).ravel().astype(float)


# ---- Letter sequences (Table 1): consonants b, d, g replaced by ba, dii, guuu.

LETTER_FEATURES = ["Consonant", "Vowel", "Interrupted", "High", "Back", "Voiced"]
LETTER_CODES = {
    "b": [1, 0, 1, 0, 0, 1], "d": [1, 0, 1, 1, 0, 1], "g": [1, 0, 1, 0, 1, 1],
    "a": [0, 1, 0, 0, 1, 1], "i": [0, 1, 0, 1, 0, 1], "u": [0, 1, 0, 1, 1, 1],
}
EXPANSION = {"b": "ba", "d": "dii", "g": "guuu"}


def letter_stream(n_consonants: int, rng: np.random.Generator) -> str:
    return "".join(EXPANSION[c] for c in rng.choice(list("bdg"), n_consonants))


def encode_letters(text: str) -> np.ndarray:
    return np.array([LETTER_CODES[c] for c in text], dtype=float)


# ---- Letters in words: sentences from a 15-word lexicon, letters as 5-bit codes, no word breaks.
# The paper gives the lexicon size and a sample ("many years ago a boy and girl lived by the sea
# they played happily", Fig. 6) but not the generator, so this grammar is a reconstruction.

WORD_GRAMMAR = {
    "S": [["TIME", "NP", "VP"], ["NP", "VP"], ["NP", "VP", "PLACE"], ["TIME", "NP", "VP", "PLACE"]],
    "TIME": [["many", "years", "ago"], ["long", "ago"]],
    "NP": [["a", "boy"], ["a", "girl"], ["a", "boy", "and", "girl"], ["they"]],
    "VP": [["lived"], ["played"], ["played", "happily"], ["lived", "happily"]],
    "PLACE": [["by", "the", "sea"]],
}
WORDS_LEXICON = sorted({w for rules in WORD_GRAMMAR.values() for r in rules for w in r if w.islower()})


def _expand(symbol: str, rng: np.random.Generator) -> list[str]:
    if symbol not in WORD_GRAMMAR:
        return [symbol]
    rule = WORD_GRAMMAR[symbol][rng.integers(len(WORD_GRAMMAR[symbol]))]
    return [w for s in rule for w in _expand(s, rng)]


def word_sentences(n_sentences: int, rng: np.random.Generator) -> list[list[str]]:
    out = []
    while len(out) < n_sentences:
        s = _expand("S", rng)
        if 4 <= len(s) <= 9:
            out.append(s)
    return out


def encode_alphabet(text: str) -> np.ndarray:
    """Table 2's 5-bit codes: a letter's position in the alphabet, in binary (a = 00001)."""
    return np.array([[int(b) for b in format(ord(c) - 96, "05b")] for c in text], dtype=float)


# ---- Sentences (Tables 3 and 4): 29 words, 16 templates, one bit per word in a 31-bit vector.
# Table 3 lists only example words; the full 29-word lexicon is filled in from Fig. 7's leaves.

CATEGORIES = {
    "NOUN-HUM": ["man", "woman", "boy", "girl"],
    "NOUN-ANIM": ["cat", "mouse", "dog", "lion"],
    "NOUN-INANIM": ["book", "rock", "car"],
    "NOUN-AGRESS": ["dragon", "monster", "lion"],
    "NOUN-FRAG": ["glass", "plate"],
    "NOUN-FOOD": ["cookie", "bread", "sandwich"],
    "VERB-INTRAN": ["think", "sleep", "exist"],
    "VERB-TRAN": ["see", "chase", "like"],
    "VERB-AGPAT": ["move", "break"],
    "VERB-PERCEPT": ["smell", "see"],
    "VERB-DESTROY": ["break", "smash"],
    "VERB-EAT": ["eat"],
}
TEMPLATES = [
    ("NOUN-HUM", "VERB-EAT", "NOUN-FOOD"), ("NOUN-HUM", "VERB-PERCEPT", "NOUN-INANIM"),
    ("NOUN-HUM", "VERB-DESTROY", "NOUN-FRAG"), ("NOUN-HUM", "VERB-INTRAN"),
    ("NOUN-HUM", "VERB-TRAN", "NOUN-HUM"), ("NOUN-HUM", "VERB-AGPAT", "NOUN-INANIM"),
    ("NOUN-HUM", "VERB-AGPAT"), ("NOUN-ANIM", "VERB-EAT", "NOUN-FOOD"),
    ("NOUN-ANIM", "VERB-TRAN", "NOUN-ANIM"), ("NOUN-ANIM", "VERB-AGPAT", "NOUN-INANIM"),
    ("NOUN-ANIM", "VERB-AGPAT"), ("NOUN-INANIM", "VERB-AGPAT"),
    ("NOUN-AGRESS", "VERB-DESTROY", "NOUN-FRAG"), ("NOUN-AGRESS", "VERB-EAT", "NOUN-HUM"),
    ("NOUN-AGRESS", "VERB-EAT", "NOUN-ANIM"), ("NOUN-AGRESS", "VERB-EAT", "NOUN-FOOD"),
]
VOCAB = sorted({w for words in CATEGORIES.values() for w in words}) + ["zog"]
ANIMATE = set(CATEGORIES["NOUN-HUM"] + CATEGORIES["NOUN-ANIM"] + CATEGORIES["NOUN-AGRESS"])
NOUNS = {w for c, ws in CATEGORIES.items() if c.startswith("NOUN") for w in ws}


def sentences(n: int, rng: np.random.Generator, replace: dict[str, str] | None = None) -> list[list[str]]:
    out = []
    for _ in range(n):
        template = TEMPLATES[rng.integers(len(TEMPLATES))]
        words = [CATEGORIES[c][rng.integers(len(CATEGORIES[c]))] for c in template]
        out.append([(replace or {}).get(w, w) for w in words])
    return out


def one_hot_words(words: list[str]) -> np.ndarray:
    x = np.zeros((len(words), 31))
    x[np.arange(len(words)), [VOCAB.index(w) for w in words]] = 1
    return x


def successor_likelihoods(sents: list[list[str]]) -> np.ndarray:
    """Sec. 'Simple Sentences': for each word, the empirical distribution of the next word among all
    sentences identical up to that word. One 31-d probability vector per position in the stream."""
    stream = [w for s in sents for w in s]
    keys, pos = [], 0
    for s in sents:
        for k in range(len(s)):
            keys.append(tuple(s[:k + 1]))
            pos += 1
    counts: dict[tuple, np.ndarray] = {}
    for i, key in enumerate(keys[:-1]):
        counts.setdefault(key, np.zeros(31))[VOCAB.index(stream[i + 1])] += 1
    return np.array([counts[k] / counts[k].sum() for k in keys[:-1]])
