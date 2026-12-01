# nn2llms

From neural networks to LLMs: replications of the papers along the way.

**Read the overview:** [Before and after the Transformer: from AlexNet to "Attention Is All You Need" to LLMs](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html)

## Projects

### [AlexNet](experiments/alexnet/) (Krizhevsky, Sutskever & Hinton, 2012)

![AlexNet architecture, animated layer by layer](experiments/alexnet/assets/alexnet.gif)

A modular PyTorch replication of *ImageNet Classification with Deep Convolutional Neural Networks*.
It covers the download of ILSVRC-2012 in the paper's format, every experiment and ablation in the
paper, and a report that prints each result in the paper next to ours.
See [alexnet/README.md](experiments/alexnet/README.md).

### [ResNet on CIFAR-10](experiments/resnet/) (He, Zhang, Ren & Sun, 2015)

A replication of the CIFAR-10 experiments in *Deep Residual Learning for Image Recognition*.
It shows the degradation problem (a plain 56-layer net has higher training error than a
20-layer one) and how identity shortcuts fix it. It covers Table 6, Figs. 1, 6 and 7, and a
pass/fail check of every claim in the paper. Each network trains on a Mac in hours.
See [resnet/README.md](experiments/resnet/README.md).
