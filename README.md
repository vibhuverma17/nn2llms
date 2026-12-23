# nn2llms

From neural networks to LLMs: replications of the papers along the way.

**Read the overview:** [Before and after the Transformer: from AlexNet to "Attention Is All You Need" to LLMs](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html)

- **Part I:** AlexNet → Transformer, the papers below and how each one led to the next.
- **Part II:** embeddings: word2vec, BERT, sentence embeddings and LLM embedding tables.
- **Part III:** Transformer → LLMs: pre-training, scaling laws, the modern block, generation,
  post-training (RLHF, DPO), reasoning and evaluation.

The projects below replicate Part I's papers and live in [`experiments/nn_to_attention/`](experiments/nn_to_attention/). Part II's replications (word2vec, BERT, Sentence-BERT) are in [`experiments/embeddings/`](experiments/embeddings/). Part III gets [`experiments/attention_to_llms/`](experiments/attention_to_llms/), empty so far.

## Projects

### [AlexNet](experiments/nn_to_attention/alexnet/) (Krizhevsky, Sutskever & Hinton, 2012)

![AlexNet architecture, animated layer by layer](gifs/nn_to_attention/alexnet.gif)

A big, deep CNN trained on GPUs with ReLU, dropout and data augmentation beats hand-engineered vision features by a wide margin: scale plus data plus compute wins.

### [ResNet on CIFAR-10](experiments/nn_to_attention/resnet/) (He, Zhang, Ren & Sun, 2015)

![A residual block: x goes through F and around it on a skip path](gifs/nn_to_attention/residual.gif)

Deeper isn't automatically better: a plain 56-layer net trains worse than a 20-layer one, and identity skip connections (F(x) + x) fix it.

### [Elman RNN](experiments/nn_to_attention/elman/) (Elman, 1990)

![An RNN unrolled over four words, passing its hidden state forward](gifs/nn_to_attention/rnn.gif)

Feeding the hidden state back in gives a network memory, and predicting the next item alone is enough to discover word boundaries and word classes.

### [LSTM](experiments/nn_to_attention/lstm/) (Hochreiter & Schmidhuber, 1997)

![An LSTM cell's gates acting in turn on the cell state](gifs/nn_to_attention/lstm.gif)

An additive cell state keeps the error signal from vanishing, so the network can link events more than 1,000 steps apart where a plain RNN fails.

### [GRU](experiments/nn_to_attention/gru/) (Chung, Gulcehre, Cho & Bengio, 2014)

![A GRU cell: reset gate, candidate, update gate, then the blended new state](gifs/nn_to_attention/gru.gif)

Gating is what matters: at the same parameter budget, gated units beat the tanh RNN, and the simpler GRU holds its own against the LSTM.

### [Attention](experiments/nn_to_attention/attention/) (Bahdanau, Cho & Bengio, 2014)

![Two decoder steps for "let's go" → "vamos": the query is scored against each source word, softmaxed into weights and mixed into a context that predicts vamos and then <eos>, while the alignment grid fills in](gifs/nn_to_attention/attention.gif)

Squeezing a sentence into one vector breaks on long inputs; letting the decoder look back at every source word fixes it and learns alignments for free. Part 8 of the overview works through one decoder step with real numbers (scores, softmax, weighted sum, prediction) and lists the shape of every step.

### [BiLSTM-CRF](experiments/nn_to_attention/bilstm/) (Huang, Xu & Yu, 2015)

![Forward and backward LSTMs reading a sentence, then concatenated](gifs/nn_to_attention/bilstm.gif)

Reading a sentence in both directions gives every word its full context, and a CRF on top that scores the whole tag sequence helps further.

### [Transformer](experiments/nn_to_attention/transformer/) (Vaswani et al., 2017)

![The Transformer's encoder and decoder sub-layers lighting up in order](gifs/nn_to_attention/transformer.gif)

Recurrence isn't needed: attention alone translates better, trains in parallel, and puts any two tokens one step apart, the design LLMs are built on.
