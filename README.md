# ptsv

#TODO: README is out of date - update

**P**y**T**orch to **S**ystem**V**erilog. Describe a network as ordinary
`torch` modules, train it, and have the same objects write the hardware.

The idea is that there is no separate hardware description to keep in step. A
layer is a `torch.nn.Module` that also knows how to emit its own SystemVerilog
and its own weight memories, so training the model and generating the design
are two things done to one object rather than two descriptions that have to be
kept honest by hand.

Three things follow from that, and they are most of what this package is:

1. **A Python object describes an interface**, and can check itself against the
   `.sv` file it claims to describe.
2. **A layer describes how it is instantiated**, so the network containing it
   never has to know how it is built.
3. **A layer provides an integer reference for itself**, so the generated RTL
   can be simulated and required to match.

## Installing

```bash
uv sync
```

Python 3.12+. Depends only on `torch` and `yamale`.

## Building

To build this package into a wheel symply run:

```bash
uv run setup.py bdist_wheel
```

## The pieces

### Describing an interface

`SvParameter`, `SvInput`, `SvOutput` and `SvIO` describe a module's boundary.
Each can `assemble()` itself into a declaration and `match()` itself into a
port connection.

`_Interface` puts those together with the path to a `.sv` file. If you give it
one, **construction fails when the Python and the SystemVerilog disagree** —
it parses the file's parameters and ports, diffs them against what you
declared, and raises `InterfaceMismatch`. That is the point of the class: the
mismatch is found where the object is built, not where the design is
simulated.

The comparison ignores whitespace, because a formatter that aligns port
declarations by padding inside the brackets otherwise makes every interface
stop matching the moment a file is reformatted.

```python
from pathlib import Path

from ptsv import SvInput, SvOutput, SvParameter, _Interface

# Raises InterfaceMismatch unless rtl/my_module.sv really does declare
# `parameter int WIDTH = 8`, an `input logic clk` and an
# `output logic [WIDTH-1:0] out`.
interface = _Interface(
    name="my_module",
    params=[SvParameter(type="int", name="WIDTH", value=8)],
    io=[
        SvInput(name="clk", size="logic"),
        SvOutput(name="out", size="logic [WIDTH-1:0]"),
    ],
    sv=Path("rtl/my_module.sv"),
)
```

Parameter defaults are compared as text, so declaring `value=8` matches
`= 8` in the file. Leave `value` out to say you do not care what the default
is.

### The primitives

`_Layer`, `_Network` and `_Neuron` are what you subclass. Each is an
`nn.Module`, so your subclass is a normal torch module and trains normally.

**They enforce their contract.** `nn.Module` is not an abstract base class, so
subclassing it and decorating methods with `@abstractmethod` alone enforces
nothing — Python will instantiate a subclass that implements none of it, and
each missing method silently returns `None`. These classes name `ABCMeta`
explicitly so that a layer which cannot answer the whole contract fails when it
is constructed.

`_Layer` requires:

| | |
| --- | --- |
| `forward` | it is a torch module |
| `module_name(index)` | what its generated module is called |
| `create_layer_file(path)` | write its SystemVerilog |
| `create_weight_file(path)` | write its weights as one memory image |
| `split_weights(dir, index)` | write them again, one file per core |
| `instantiate_layer(...)` | return a `LayerHookup` saying how to wire it in |
| `set_core_count(n)` | spread across `n` computation cores |
| `core_count` / `neurons_per_core` | report that split |
| `reference_step(...)` | one timestep in integer arithmetic |

Everything in that list is something a containing network actually calls. The
network decides the order its layers run in and nothing else.

`_Network` requires only `forward` and `generate_network`, on purpose — see
"What belongs here" below.

`_Neuron` requires `forward` and `instantiate_neuron`.

### `LayerHookup`

What `instantiate_layer` returns: the signal declarations and the
instantiation, ready to paste into a module body, plus the names the network
chains together — the next layer's `sINs` is this layer's `spikes`. Adding a
new kind of layer means teaching it to describe itself, not teaching the
network about it.

### `MaskedLinear`

A drop-in `nn.Linear` with a fixed binary connection mask, for sparse
connectivity. `build_random_mask` is the one to use; the other two builders are
kept for experimentation and say so.

### Loading and compiling

`export_model` saves a model together with the class and file it came from;
`load_model` reads that back by importing the original class and re-running its
constructor. `CompilerConfig` reads generation settings from YAML, and
`python -m ptsv` turns an exported model into a design.

## The demos

`docs/demos` has three notebooks, and a small spiking network in `demo_snn.py`
that all of them import. That model is written entirely out of the primitives -
`LifNeuron` is a `_Neuron`, `SpikingLayer` is a `_Layer`, `SpikingNetwork` is a
`_Network` - so the demos show the package rather than a torch model that
happens to sit next to it.

| | |
| --- | --- |
| `neuron_demo.ipynb` | one neuron over 100 timesteps, the RTL it emits, the interface check catching a disagreement, and the integer reference |
| `network_demo.ipynb` | layers and a network, lateral inhibition, splitting a layer across cores, and generating the whole design |
| `training_loop_demo.ipynb` | training it on MNIST, then exporting and compiling the trained model |

The classes live in `demo_snn.py` rather than in the notebooks because
`export_model` records the file a model's class came from, and `load_model`
imports it back: a class defined in a notebook cell has no file to record.

The notebooks add this repository's parent directory to `sys.path` if `ptsv`
is not installed, and they need `matplotlib` on top of the package's own
dependencies (plus `torchvision` for the MNIST demo).

## What belongs here, and what does not

ptsv is meant to be usable by more than one project, so the test for anything
proposed for a primitive is **would a different generated design need this?**
Some things that look like they belong and do not:

- **`reference_run`** — chaining each layer's `reference_step` needs to know
  what the first layer is and how to feed it. That is a statement about a
  particular design.
- **`classify`** — reading an answer out of output spikes is a decision about
  what the network is *for*.
- **`source_files` / `source_dirs`** — one project's directory layout.

And some things that are here but are less general than the rest, worth knowing
if you are building something that is not a spiking network:

- `_LayerInterface` carries `sparsity`, `inhibition`, `linear` and `neuron`,
  which assume a sparsely connected SNN.
- `_Layer.prev_spikes` and `neurons_per_core` assume spiking neurons.

## Status

Used in anger by one project, which generates a leaky integrate-and-fire
network, synthesises it for a Cyclone V and runs it on hardware. That is enough
to have shaken out the interface checking and the layer/network split, and not
enough to claim the abstractions are right for anything else yet.

There are no tests in this package. The layers and networks built on it are
tested in the consuming project, which means a change here is currently checked
by whatever depends on it rather than on its own terms.
