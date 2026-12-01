# nn2llms

From neural networks to LLMs: replications of the papers along the way.

**Read the overview:** [Before and after the Transformer: from AlexNet to "Attention Is All You Need" to LLMs](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html)

## Projects

### [AlexNet](experiments/alexnet/) (Krizhevsky, Sutskever & Hinton, 2012)

![AlexNet architecture, animated layer by layer](gifs/alexnet.gif)

A modular PyTorch replication of *ImageNet Classification with Deep Convolutional Neural Networks*.
It covers the download of ILSVRC-2012 in the paper's format, every experiment and ablation in the
paper, and a report that prints each result in the paper next to ours.
See [alexnet/README.md](experiments/alexnet/README.md).

### [ResNet on CIFAR-10](experiments/resnet/) (He, Zhang, Ren & Sun, 2015)

![A residual block: x goes through F and around it on a skip path](gifs/residual.gif)

A replication of the CIFAR-10 experiments in *Deep Residual Learning for Image Recognition*.
It shows the degradation problem (a plain 56-layer net has higher training error than a
20-layer one) and how identity shortcuts fix it. It covers Table 6, Figs. 1, 6 and 7, and a
pass/fail check of every claim in the paper. Each network trains on a Mac in hours.
See [resnet/README.md](experiments/resnet/README.md).

### [Elman RNN](experiments/elman/) (Elman, 1990)

![An RNN unrolled over four words, passing its hidden state forward](gifs/rnn.gif)

A replication of *Finding Structure in Time*, the paper that introduced the simple recurrent
network. It runs all four simulations: temporal XOR, letter sequences, word boundaries found from
prediction error, and word classes emerging in the hidden states (Figs. 3–8), including the novel
word ZOG. NumPy only; minutes on a CPU.
See [elman/README.md](experiments/elman/README.md).

### [LSTM](experiments/lstm/) (Hochreiter & Schmidhuber, 1997)

![An LSTM cell's gates acting in turn on the cell state](gifs/lstm.gif)

A replication of *Long Short-Term Memory* with the original 1997 cell: no forget gate, and a
truncated gradient that flows back only through the cell state. Its weight counts match the
paper's exactly. It covers the embedded Reber grammar, the adding problem and the temporal-order
task (Tables 1, 7, 9), plus plain-RNN controls that should fail.
See [lstm/README.md](experiments/lstm/README.md).

### [GRU](experiments/gru/) (Chung, Gulcehre, Cho & Bengio, 2014)

![A GRU cell: reset gate, candidate, update gate, then the blended new state](gifs/gru.gif)

A replication of *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling*:
a tanh RNN, an LSTM and a GRU at equal parameter budgets on JSB Chorales music, with the paper's
weight noise and learning-rate search (Table 2, Fig. 2).
See [gru/README.md](experiments/gru/README.md).

### [Attention](experiments/attention/) (Bahdanau, Cho & Bengio, 2014)

![Attention weights over the source words changing for each output word](gifs/attention.gif)

A replication of *Neural Machine Translation by Jointly Learning to Align and Translate*:
RNNencdec against RNNsearch on WMT'14 English→French, with BLEU, BLEU by sentence length and
alignment heatmaps (Table 1, Figs. 2–3). It runs at the paper's size on a GPU, or scaled down
on a laptop.
See [attention/README.md](experiments/attention/README.md).

### [BiLSTM-CRF](experiments/bilstm/) (Huang, Xu & Yu, 2015)

![Forward and backward LSTMs reading a sentence, then concatenated](gifs/bilstm.gif)

A replication of *Bidirectional LSTM-CRF Models for Sequence Tagging*: LSTM, BI-LSTM, CRF,
LSTM-CRF and BI-LSTM-CRF on CoNLL-2000 chunking and CoNLL-2003 named entities, with Senna
embeddings (Table 3).
See [bilstm/README.md](experiments/bilstm/README.md).

### [Transformer](experiments/transformer/) (Vaswani et al., 2017)

![The Transformer's encoder and decoder sub-layers lighting up in order](gifs/transformer.gif)

A replication of *Attention Is All You Need*: the Transformer on WMT'14 English→German, with the
paper's optimizer schedule, label smoothing, checkpoint averaging and beam search. It covers Table 2
(BLEU on newstest2014) and all 19 Table 3 variations, with parameter counts matching the paper.
It runs at the paper's size on a GPU, or scaled down on a laptop.
See [transformer/README.md](experiments/transformer/README.md).

## GIFs

Every animation on the page and in these READMEs is drawn by [`gifs/make_gifs.py`](gifs/make_gifs.py):
`uv run --with pillow python gifs/make_gifs.py`.
