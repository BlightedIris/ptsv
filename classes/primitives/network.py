from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..utils.interface import _Interface
from .layer import _Layer


@dataclass
class _NetworkInterface(_Interface):
    layers: list[_Layer]


class _Network(nn.Module, metaclass=ABCMeta):
    """A stack of layers and the thing that writes them out.

    Deliberately thin. A network's job in ptsv is to decide the order its
    layers run in and to emit a top level that chains them - everything about
    how wide a layer is, what it is called and how it is instantiated is asked
    of the layer, so it does not belong here.

    Things that look like they could live here but do not, on purpose:

    - **`reference_run`** chains each layer's `reference_step`, but doing so
      needs to know what the first layer is and how to feed it. That is a
      statement about a particular design, not about networks.
    - **`classify`** reads a result out of output spikes, which is a decision
      about what the network is *for*.
    - **`source_files` / `source_dirs`** describe one project's directory
      layout.

    See `_Layer` for why `ABCMeta` is named explicitly.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any: ...

    @abstractmethod
    def generate_network(self, *args, **kwargs) -> Any:
        """Write the whole design: every layer, its weights, and a top level."""
