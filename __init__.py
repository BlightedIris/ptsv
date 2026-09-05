"""ptsv - describe hardware in PyTorch, generate SystemVerilog from it.

The whole public surface is here, so nothing needs to reach into
`ptsv.classes.primitives.<module>` to find a name. See README.md for what the
pieces are for.
"""

from ptsv.__main__ import main as compile
from ptsv.classes import (
    CompilerConfig,
    InterfaceMismatch,
    LayerHookup,
    MaskedLinear,
    SvIO,
    SvInput,
    SvOutput,
    SvParameter,
    SvParameters,
    _Interface,
    _Layer,
    _LayerInterface,
    _Network,
    _NetworkInterface,
    _Neuron,
    _NeuronInterface,
)
from ptsv.utils import (
    add_dataclasses_to_safe_globals,
    export_model,
    load_model,
    make_module_header,
)

__all__ = [
    # describing an interface
    "SvIO",
    "SvInput",
    "SvOutput",
    "SvParameter",
    "SvParameters",
    "InterfaceMismatch",
    "_Interface",
    # the things you subclass
    "_Layer",
    "_LayerInterface",
    "_Network",
    "_NetworkInterface",
    "_Neuron",
    "_NeuronInterface",
    "LayerHookup",
    "MaskedLinear",
    # generating
    "CompilerConfig",
    "compile",
    "export_model",
    "load_model",
    "make_module_header",
    "add_dataclasses_to_safe_globals",
]
