from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..utils.interface import _Interface
from .layer import _Layer


@dataclass
class _NetworkInterface(_Interface):
    layers: list[_Layer]


class _Network(nn.Module, metaclass=ABCMeta):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    @abstractmethod
    def generate_network(self, *args, **kwargs) -> Any:
        """Write the whole design: every layer, its weights, and a top level."""
