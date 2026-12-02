# nn2llms

From neural networks to LLMs: replications of the papers along the way.

**Read the overview:** [Before and after the Transformer: from AlexNet to "Attention Is All You Need" to LLMs](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html)

- **Part I:** AlexNet → Transformer, the papers below and how each one led to the next.
- **Part II:** embeddings in depth: word2vec, BERT, sentence embeddings and LLM embedding tables.

## Projects

### [AlexNet](experiments/alexnet/) (Krizhevsky, Sutskever & Hinton, 2012)

![AlexNet architecture, animated layer by layer](gifs/alexnet.gif)

A big, deep CNN trained on GPUs with ReLU, dropout and data augmentation beats hand-engineered vision features by a wide margin: scale plus data plus compute wins.

### [ResNet on CIFAR-10](experiments/resnet/) (He, Zhang, Ren & Sun, 2015)

![A residual block: x goes through F and around it on a skip path](gifs/residual.gif)

Deeper isn't automatically better: a plain 56-layer net trains worse than a 20-layer one, and identity skip connections (F(x) + x) fix it.

### [Elman RNN](experiments/elman/) (Elman, 1990)

![An RNN unrolled over four words, passing its hidden state forward](gifs/rnn.gif)

Feeding the hidden state back in gives a network memory, and predicting the next item alone is enough to discover word boundaries and word classes.

### [LSTM](experiments/lstm/) (Hochreiter & Schmidhuber, 1997)

![An LSTM cell's gates acting in turn on the cell state](gifs/lstm.gif)

An additive cell state keeps the error signal from vanishing, so the network can link events more than 1,000 steps apart where a plain RNN fails.

### [GRU](experiments/gru/) (Chung, Gulcehre, Cho & Bengio, 2014)

![A GRU cell: reset gate, candidate, update gate, then the blended new state](gifs/gru.gif)

Gating is what matters: at the same parameter budget, gated units beat the tanh RNN, and the simpler GRU holds its own against the LSTM.

### [Attention](experiments/attention/) (Bahdanau, Cho & Bengio, 2014)

![Attention weights over the source words changing for each output word](gifs/attention.gif)

Squeezing a sentence into one vector breaks on long inputs; letting the decoder look back at every source word fixes it and learns alignments for free.

### [BiLSTM-CRF](experiments/bilstm/) (Huang, Xu & Yu, 2015)

![Forward and backward LSTMs reading a sentence, then concatenated](gifs/bilstm.gif)

Reading a sentence in both directions gives every word its full context, and a CRF on top that scores the whole tag sequence helps further.

### [Transformer](experiments/transformer/) (Vaswani et al., 2017)

![The Transformer's encoder and decoder sub-layers lighting up in order](gifs/transformer.gif)

Recurrence isn't needed: attention alone translates better, trains in parallel, and puts any two tokens one step apart, the design LLMs are built on.

## How results are scored

Each replication reports the paper's own metric, so results can be read side by side with the paper:

| Metric | What it means | Better | Used in |
|---|---|---|---|
| **Top-1 / top-5 error** | Share of images whose true class is not the first guess / not in the top 5 guesses | lower | AlexNet, ResNet |
| **F1** | Harmonic mean of precision (share of predicted chunks or names that are right) and recall (share of true ones found) | higher | BiLSTM-CRF |
| **Negative log-likelihood (NLL)** | −ln of the probability the model gave to what actually came next, averaged per step | lower | GRU |
| **Perplexity** | e^NLL per token: roughly how many tokens the model is choosing between at each step | lower | Transformer |
| **Solved / errors in 2,560** | Whether training meets the paper's stopping rule, and how many fresh test sequences it gets wrong | fewer | LSTM |
| **BLEU** | How closely a translation matches a human reference (below) | higher | Attention, Transformer |

**BLEU** (Papineni et al., 2002) is the standard translation score. For n = 1 to 4 it measures
*clipped n-gram precision*: the share of the system's word sequences of length n that also appear in
the human reference translation, each counted at most as often as the reference has it. The four
precisions are combined by a geometric mean, and a *brevity penalty* lowers the score of outputs
shorter than the reference, since precision alone would reward saying very little. The result is
reported on a 0–100 scale and is computed over the whole test set, not per sentence. On WMT'14
English→German, 20 is a usable system and the Transformer's 28.4 was state of the art in 2017;
human translations score well below 100, because a correct translation can use different words
from the single reference. BLEU ignores synonyms, and scores are only comparable on the same test
set and tokenization (hence sacreBLEU).

**Judging LLMs** needs more than one number, since an LLM isn't built for one task:

- **Perplexity** on held-out text: the pre-training loss; what scaling laws are written in, but it says nothing about usefulness.
- **Benchmarks with checkable answers:** accuracy on multiple choice (MMLU, GPQA), exact match on a final answer (GSM8K, MATH), and **pass@k** for code: the chance that at least one of k sampled programs passes the unit tests (HumanEval, SWE-bench).
- **Human preference:** people vote between two anonymous answers, and votes become Elo-style ratings (Chatbot Arena).
- **LLM-as-a-judge:** a strong model grades answers against a rubric (MT-Bench); cheap, but biased towards longer answers and the first one shown.

All of these can mislead through **contamination** (test questions in the training data), **saturation**
(top models near the ceiling), and **prompt sensitivity** (the prompt format moves scores by several points).
Part 21 of the [overview page](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html#p-eval)
works through BLEU by hand and covers each of these in more detail.

## GIFs

Every animation on the page and in these READMEs is drawn by [`gifs/make_gifs.py`](gifs/make_gifs.py):
`uv run --with pillow python gifs/make_gifs.py`.
