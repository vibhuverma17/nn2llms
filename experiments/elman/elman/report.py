"""The paper's results next to ours. Elman reports mostly patterns (error curves, cluster trees),
so most rows are checks of a stated pattern; the sentence simulation also has numbers."""

from __future__ import annotations

import json
from pathlib import Path


def _check(ok: bool) -> str:
    return "REPRODUCED" if ok else "NOT reproduced"


def rows(r: dict) -> list[list[str]]:
    out = []
    if x := r.get("xor"):
        out.append(["Temporal XOR (Fig. 3)", "error low when predicting each XOR bit, high otherwise",
                    f"{x['predictable_error']:.3f} vs {x['unpredictable_error']:.3f}",
                    _check(x["predictable_error"] < x["unpredictable_error"])])
    if x := r.get("letters"):
        out.append(["Letter sequences (Fig. 4)", "error high predicting consonants, low predicting vowels",
                    f"{x['error_predicting_consonants']:.3f} vs {x['error_predicting_vowels']:.3f}",
                    _check(x["error_predicting_consonants"] > x["error_predicting_vowels"])])
        out.append(["Letter sequences (Fig. 5)", "at consonants, the Consonant bit is predictable but the High bit is not",
                    f"{x['bit1_consonant_error_at_consonants']:.3f} vs {x['bit4_high_error_at_consonants']:.3f}",
                    _check(x["bit1_consonant_error_at_consonants"] < x["bit4_high_error_at_consonants"])])
    if x := r.get("words"):
        out.append(["Letters in words (Fig. 6)", "error peaks at word onsets and falls inside words",
                    f"{x['error_at_word_onsets']:.3f} vs {x['error_inside_words']:.3f}",
                    _check(x["error_at_word_onsets"] > x["error_inside_words"])])
    if x := r.get("sentences"):
        rms, cos = x["rms_vs_likelihood_vector"], x["cosine_vs_likelihood_vector"]
        out += [
            ["Sentences: error vs actual next word", "0.88", f"{x['error_vs_actual_successor']:.3f}",
             "compare (paper's error measure is ambiguous; ours is Euclidean)"],
            ["Sentences: RMS vs likelihood vectors", "0.053 (SD 0.100)", f"{rms[0]:.3f} (SD {rms[1]:.3f})", "compare"],
            ["Sentences: cosine vs likelihood vectors", "0.916 (SD 0.123)", f"{cos[0]:.3f} (SD {cos[1]:.3f})", "compare"],
            ["Clusters (Fig. 7)", "top split separates nouns from verbs",
             f"purity {x['noun_verb_split_purity']:.2f}", _check(x["noun_verb_split_purity"] >= 0.9)],
            ["Clusters (Fig. 7)", "nouns split into animate and inanimate",
             f"purity {x['animate_inanimate_split_purity']:.2f}", _check(x["animate_inanimate_split_purity"] >= 0.9)],
            ["Novel word ZOG (Fig. 8)", "ZOG, used where MAN was, groups with the human nouns",
             f"nearest word: {x['zog_nearest_word']}", _check(x["zog_nearest_is_human"])],
        ]
    return out


def format_report(results_file: Path) -> str:
    r = json.loads(Path(results_file).read_text())
    table = [["Simulation", "Paper", "Ours", "Verdict"], *rows(r)]
    widths = [max(len(row[i]) for row in table) for i in range(4)]
    line = lambda row: "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip()
    return "\n".join(["Elman (1990), Finding Structure in Time: replication report", "",
                      line(table[0]), line(["-" * w for w in widths]), *map(line, table[1:])])
