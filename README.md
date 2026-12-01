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

### Recurrent networks and attention

| | Folder | Paper | Reproduces |
|---|---|---|---|
| <img src="gifs/rnn.gif" width="220" alt="An RNN unrolled over four words, passing its hidden state forward"> | [`experiments/elman`](experiments/elman/) | Elman 1990, *Finding Structure in Time* | the simple RNN's four simulations: temporal XOR, letters, word boundaries, word classes (Figs. 3–8) |
| <img src="gifs/lstm.gif" width="220" alt="An LSTM cell's gates acting in turn on the cell state"> | [`experiments/lstm`](experiments/lstm/) | Hochreiter & Schmidhuber 1997, *Long Short-Term Memory* | the original LSTM on the embedded Reber grammar, the adding problem and temporal order (Tables 1, 7, 9), plus plain-RNN controls |
| <img src="gifs/gru.gif" width="220" alt="A GRU cell: reset gate, candidate, update gate, then the blended new state"> | [`experiments/gru`](experiments/gru/) | Chung et al. 2014, *Empirical Evaluation of Gated Recurrent Neural Networks* | tanh RNN vs LSTM vs GRU on JSB Chorales (Table 2, Fig. 2) |
| <img src="gifs/bilstm.gif" width="220" alt="Forward and backward LSTMs reading a sentence, then concatenated"> | [`experiments/bilstm`](experiments/bilstm/) | Huang et al. 2015, *Bidirectional LSTM-CRF Models for Sequence Tagging* | LSTM, BI-LSTM, CRF, LSTM-CRF, BI-LSTM-CRF on CoNLL-2000 chunking and CoNLL-2003 NER (Table 3) |
| <img src="gifs/attention.gif" width="220" alt="Attention weights over the source words changing for each output word"> | [`experiments/attention`](experiments/attention/) | Bahdanau et al. 2014, *Neural Machine Translation by Jointly Learning to Align and Translate* | RNNencdec vs RNNsearch on WMT'14 En→Fr (Table 1, Figs. 2–3), at paper or laptop scale |

Each folder holds the paper PDF, the code, and a README listing what matches the paper and what doesn't.

## GIFs

Every animation on the page and in these READMEs is drawn by [`gifs/make_gifs.py`](gifs/make_gifs.py):
`uv run --with pillow python gifs/make_gifs.py`.
