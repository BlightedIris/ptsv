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
    """What a generated layer has to be able to say about itself.

    `sparsity`, `inhibition`, `linear` and `neuron` are here because every
    layer this was written for is a sparsely connected spiking one. They are
    the least general fields in ptsv - a project generating something other
    than an SNN would want them pushed down into its own interfaces.
    """

    sparsity: float
    inhibition: bool
    in_features: int
    neuron_count: int
    linear: Any
    neuron: Any


class _Layer(nn.Module, metaclass=ABCMeta):
    """One layer of a generated design.

    Everything declared abstract here is something the network containing the
    layer actually calls on it. The network knows the order its layers run in
    and nothing else, so this is the whole of the contract between them: a
    layer that cannot answer all of it cannot be generated.

    The metaclass matters. `nn.Module` is not an ABC, so subclassing it and
    decorating with `@abstractmethod` alone enforces nothing - Python happily
    instantiates a subclass that implements none of it, and every missing
    method silently returns `None` instead of raising. Naming `ABCMeta`
    explicitly is what turns these declarations into a real contract.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prev_spikes: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # torch
    # ------------------------------------------------------------------
    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------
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
        """Write the weights again, cut up one file per core.

        Separate from `create_weight_file` because the whole-layer image is
        what the reference model and the tests read, while the hardware reads
        the per-core split. Both have to describe the same weights.
        """

    @abstractmethod
    def instantiate_layer(self, *args, **kwargs) -> "LayerHookup":
        """Describe how to wire this layer into the module that contains it."""

    # ------------------------------------------------------------------
    # cores
    # ------------------------------------------------------------------
    @abstractmethod
    def set_core_count(self, core_count: int) -> None:
        """Spread this layer over `core_count` computation cores.

        Abstract rather than a default no-op: a layer that ignores this would
        be generated at the wrong width and say nothing about it.
        """

    @property
    @abstractmethod
    def core_count(self) -> int:
        """How many cores this layer is currently cut into."""

    @property
    @abstractmethod
    def neurons_per_core(self) -> int:
        """How many neurons each of those cores carries."""

    # ------------------------------------------------------------------
    # reference model
    # ------------------------------------------------------------------
    @abstractmethod
    def reference_step(self, *args, **kwargs) -> Any:
        """One timestep in integer arithmetic, matching the generated RTL.

        This is what makes a generated design checkable: the RTL is simulated
        and required to equal this exactly. A layer without it can be built
        but not trusted.
        """


@dataclass
class LayerHookup:
    """How a layer wants to be wired into the network that contains it.

    A layer knows its own widths, its own module name and which extra ports it
    needs brought out to the top level; the network only knows the order the
    layers run in. So rather than the network reaching into a layer to work out
    how to instantiate it, the layer hands back this record and the network
    pastes it in.

    `declarations` and `instantiation` are ready to drop into a module body.
    The signal names are what the network chains together: the next layer's
    `sINs` is this layer's `spikes`.
    """

    index: int
    module: str
    neuron_count: int
    declarations: str
    instantiation: str
    spikes: str
    done: str
    start: str
    # Ports the network has to expose at its own boundary for this layer, as
    # (declaration, comment) pairs. Only the input layer uses this, for the
    # image refresh path.
    top_ports: list[str]
