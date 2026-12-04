from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict

import torch
from torch import nn

from alexnet.config import Config, ModelConfig


def paper_lrn() -> nn.LocalResponseNorm:
    # PyTorch divides alpha by n; the paper does not.
    return nn.LocalResponseNorm(size=5, alpha=1e-4 * 5, beta=0.75, k=2.0)


class AlexNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        conv_channels=(96, 256, 384, 384, 256),
        groups: int = 2,
        use_lrn: bool = True,
        pool_kernel: int = 3,
        dropout: float = 0.5,
        conv1_padding: int = 2,
        init: str = "paper",
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = conv_channels
        norm = paper_lrn if use_lrn else nn.Identity

        def pool():
            return nn.MaxPool2d(kernel_size=pool_kernel, stride=2)

        self.features = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, c1, kernel_size=11, stride=4, padding=conv1_padding)),
            ("relu1", nn.ReLU(inplace=True)),
            ("norm1", norm()),
            ("pool1", pool()),
            ("conv2", nn.Conv2d(c1, c2, kernel_size=5, padding=2, groups=groups)),
            ("relu2", nn.ReLU(inplace=True)),
            ("norm2", norm()),
            ("pool2", pool()),
            ("conv3", nn.Conv2d(c2, c3, kernel_size=3, padding=1)),
            ("relu3", nn.ReLU(inplace=True)),
            ("conv4", nn.Conv2d(c3, c4, kernel_size=3, padding=1, groups=groups)),
            ("relu4", nn.ReLU(inplace=True)),
            ("conv5", nn.Conv2d(c4, c5, kernel_size=3, padding=1, groups=groups)),
            ("relu5", nn.ReLU(inplace=True)),
            ("pool5", pool()),
        ]))
        self.classifier = nn.Sequential(OrderedDict([
            ("drop6", nn.Dropout(dropout)),
            ("fc6", nn.Linear(c5 * 6 * 6, 4096)),
            ("relu6", nn.ReLU(inplace=True)),
            ("drop7", nn.Dropout(dropout)),
            ("fc7", nn.Linear(4096, 4096)),
            ("relu7", nn.ReLU(inplace=True)),
            ("fc8", nn.Linear(4096, num_classes)),
        ]))
        self.reset_parameters(init)

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> "AlexNet":
        return cls(**{k: v for k, v in asdict(cfg).items() if k != "arch"})

    def reset_parameters(self, init: str = "paper") -> None:
        if init not in ("paper", "kaiming"):
            raise ValueError(f"Unknown init {init!r}; expected 'paper' or 'kaiming'")
        ones = {"conv2", "conv4", "conv5", "fc6", "fc7"}
        for name, module in self.named_modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            if init == "paper":
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.constant_(module.bias, 1.0 if name.split(".")[-1] in ones else 0.0)
            else:
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.features = nn.Sequential(OrderedDict([
            ("resize", nn.AdaptiveAvgPool2d(32)),
            ("conv1", nn.Conv2d(3, 6, kernel_size=5)),
            ("tanh1", nn.Tanh()),
            ("pool1", nn.AvgPool2d(2)),
            ("conv2", nn.Conv2d(6, 16, kernel_size=5)),
            ("tanh2", nn.Tanh()),
            ("pool2", nn.AvgPool2d(2)),
        ]))
        self.classifier = nn.Sequential(OrderedDict([
            ("fc3", nn.Linear(16 * 5 * 5, 120)),
            ("tanh3", nn.Tanh()),
            ("fc4", nn.Linear(120, 84)),
            ("tanh4", nn.Tanh()),
            ("fc5", nn.Linear(84, num_classes)),
        ]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


def build_model(cfg: Config, device: torch.device) -> nn.Module:
    if cfg.model.arch == "lenet5":
        model = LeNet5(cfg.model.num_classes).to(device)
    elif cfg.model.arch == "alexnet":
        params = {k: v for k, v in asdict(cfg.model).items() if k != "arch"}
        model = AlexNet(**params).to(device)
    else:
        raise ValueError(f"Unknown model.arch {cfg.model.arch!r}; expected 'alexnet' or 'lenet5'")
    if cfg.train.channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model
