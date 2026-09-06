from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..utils.interface import _Interface


@dataclass
class _NeuronInterface(_Interface):
    """A neuron's parameters and the SystemVerilog module they describe."""


class _Neuron(nn.Module, metaclass=ABCMeta):
    """The smallest generated unit: something that spikes, and its RTL."""

    def __init__(self, **kwargs):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    @abstractmethod
    def instantiate_neuron(self) -> str:
        """The SystemVerilog that drops this neuron into a layer."""
