# Elman RNN replication

Jeffrey L. Elman, *Finding Structure in Time*, Cognitive Science 14, 179–211, 1990. The paper is in
`paper/elman_1990.pdf`. It introduced the simple recurrent network: the hidden state is copied into
"context units" and fed back in at the next step, so the network carries a memory of the past.

![An RNN unrolled over four words, passing its hidden state forward](../../../gifs/nn_to_attention/rnn.gif)

**Results so far: [all four simulations, one run](results/single-run/).** XOR, letter and word-boundary
prediction reproduce. Nouns and verbs separate in the hidden states, but the tree is less tidy than
the paper's Fig. 7, and ZOG joins the nouns rather than the humans specifically.

**Setup:** Mac mini (Apple M6, 32 GB), CPU and NumPy only. The paper's four networks and training
lengths, seed 0, learning rate 0.1 (not given in the paper), about 30 seconds for everything.

**In short:** predicting the next item is enough to learn structure nobody labelled: where words
begin, and which words behave like nouns or verbs.

Where the simple RNN sits in the story that leads to LLMs:
[Before and after the Transformer](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-rnn).
The GIF comes from `gifs/make_gifs.py` at the repo root.

## Quick start

```bash
uv sync
uv run python run.py reproduce        # all four simulations, a few minutes on a CPU
uv run python run.py report
```

Figures go to `runs/`. NumPy only, no GPU: the networks are tiny and train one step at a time, as
in the paper.

## What is reproduced

| Simulation | Network | Paper's result | Checked by |
|---|---|---|---|
| Temporal XOR (Fig. 3) | 1-2-1, 600 passes over 3,000 bits | error drops on every third bit, the predictable one | error at XOR positions vs others |
| Letter sequences (Figs. 4–5) | 6-20-6, 200 passes | error high on consonants, low on vowels; the Consonant bit is predictable even when the letter is not | per-letter and per-bit error |
| Letters in words (Fig. 6) | 5-20-5, 10 passes | error peaks at the start of each word: word boundaries emerge from prediction | error at word onsets vs inside words |
| Word order (Figs. 7–8) | 31-150-31, 6 passes over 10,000 sentences | RMS 0.053 and cosine 0.916 against the true next-word probabilities; hidden states cluster into nouns/verbs and animate/inanimate; a new word ZOG used like MAN clusters with the humans | the numbers, cluster purity, ZOG's nearest word |

## Paper → code

- `elman/srn.py`: logistic hidden and output units, context units starting at 0.5, plain backprop
  each step with the context treated as an input (no backprop through time).
- `elman/tasks.py`: the four input streams, from the paper's descriptions and Tables 1–4.
- `elman/simulations.py`: training, the measurements above and the figures.

## Differences from the paper

- **Learning rate and initial weights** are not given; 0.1 and uniform in [−0.5, 0.5] are assumptions.
- **Word-order lexicon:** Table 3 lists two example words per category, so the full 29 words come
  from the leaves of Fig. 7. Table 4 has 16 template rows (the text says 15).
- **Letters-in-words grammar:** the paper gives only the lexicon size (15), sentence lengths (4–9
  words) and one sample sentence, so the generator is a reconstruction. It yields 1,318 words and
  4,756 letters against the paper's 1,270 and 4,963.
- **Error measure:** the paper's "RMS error" for the word task is ambiguous (it reports 15.5 at the
  start, matching neither RMS nor Euclidean distance), so the report prints Euclidean distance and
  per-unit RMS. The cosine is unambiguous.
