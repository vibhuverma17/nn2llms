"""Modular replication of AlexNet (Krizhevsky, Sutskever & Hinton, NeurIPS 2012)."""

from alexnet.config import Config, load_config
from alexnet.model import AlexNet

__all__ = ["AlexNet", "Config", "load_config"]
