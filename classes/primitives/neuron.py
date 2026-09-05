from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..utils.interface import _Interface


@dataclass
class _NeuronInterface(_Interface):
    """A neuron's parameters and the SystemVerilog module they describe.

    Empty on purpose: everything a neuron interface needs - its name, its
    ports, its parameters and the `.sv` file to check them against - is
    already on `_Interface`, and what a neuron *is* differs enough between
    models that pinning more here would only get in the way.
    """


class _Neuron(nn.Module, metaclass=ABCMeta):
    """The smallest generated unit: something that spikes, and its RTL.

    See `_Layer` for why `ABCMeta` is named explicitly rather than relying on
    the `@abstractmethod` decorator alone.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    @abstractmethod
    def instantiate_neuron(self) -> str:
        """The SystemVerilog that drops this neuron into a layer."""
