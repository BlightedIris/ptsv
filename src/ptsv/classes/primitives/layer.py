from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..utils.interface import _Interface

logger = getLogger(__name__)


@dataclass
class _LayerInterface(_Interface):
    """What a generated layer has to be able to say about itself."""

    sparsity: float
    inhibition: bool
    in_features: int
    neuron_count: int
    linear: Any
    neuron: Any


class _Layer(nn.Module, metaclass=ABCMeta):
    """One layer of a generated design."""

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prev_spikes: torch.Tensor | None = None

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    @abstractmethod
    def module_name(self, index: int) -> str:
        """What this layer's generated module is called at `index`."""

    @abstractmethod
    def create_layer_file(self, export_path: Path) -> Any:
        """Write this layer's own SystemVerilog module."""

    @abstractmethod
    def create_weight_file(self, export_path: Path) -> Any:
        """Write this layer's weights as one memory image."""

    @abstractmethod
    def split_weights(self, export_dir: Path, layer_index: int = 0) -> list[Path]:
        """Write the weights again, cut up one file per core."""

    @abstractmethod
    def instantiate_layer(self, *args, **kwargs) -> "LayerHookup":
        """Describe how to wire this layer into the module that contains it."""

    @abstractmethod
    def set_core_count(self, core_count: int) -> None:
        """Spread this layer over `core_count` computation cores."""

    @property
    @abstractmethod
    def core_count(self) -> int:
        """How many cores this layer is currently cut into."""

    @property
    @abstractmethod
    def neurons_per_core(self) -> int:
        """How many neurons each of those cores carries."""

    # TEST: This method is to test the layer.
    # Given the weights, does the rtl do the same thing as the python;
    # So this function serves to give you a way of checking your results.
    @abstractmethod
    def reference_step(self, *args, **kwargs) -> Any:
        """One timestep in integer arithmetic, matching the generated RTL."""


@dataclass
class LayerHookup:
    """How a layer wants to be wired into the network that contains it."""

    index: int
    module: str
    neuron_count: int
    declarations: str
    instantiation: str
    spikes: str
    done: str
    start: str
    top_ports: list[str]
