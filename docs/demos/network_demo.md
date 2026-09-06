---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.5
  kernelspec:
    display_name: lif
    language: python
    name: python3
---

```python
# ptsv is this repository. If it has not been installed into the environment,
# put its parent directory on the path so `import ptsv` finds it.
import sys
from pathlib import Path

try:
    import src.ptsv as ptsv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path.cwd().parents[2]/"src"))
    import ptsv

import math
from random import random, seed

import matplotlib.pyplot as plt
import numpy as np
import torch

from demo_snn import SpikingLayer, SpikingNetwork, latency_encode
```

# Intro

This file shows how to build a network out of ptsv's primitives, and how the
neuron from the neuron demo fits into it.

The two classes involved are in `demo_snn.py`:

- `SpikingLayer`, a **`ptsv._Layer`** - a weight matrix, a bank of neurons, and
  the SystemVerilog for both.
- `SpikingNetwork`, a **`ptsv._Network`** - the layers in order, and a top
  level that chains them together.

Neither is a plain `nn.Module`, and the difference shows up at the end of this
notebook: the same objects that just ran a forward pass write the design.

```python
seed(0)
torch.manual_seed(0)
```

# Generated Constants

These values randomise the initial state of the neurons in the network. Think
of them as global tuning parameters for how "high resolution" the network can
be. The smaller they are on average, the less information a single neuron can
carry.

| Constant Name | Description | Type | Notes |
|:-------------:|:------------|:----:|:------|
| `MIN/MAX_THRESHOLD` | The range the threshold can occupy. | `float` | Has to be greater than the gate. |
| `GATE` | The resting potential the membrane leaks towards. | `float` | Has to be less than the threshold. |
| `DECAY_SHIFT` | How slowly the potential falls back to the gate. | `int` | A shift, because a shift is free in hardware. |
| `REFRACTORY_SHIFT` | How slowly it recovers from below the gate. | `int` | Same. |
| `SPARSITY` | The fraction of the previous layer each neuron listens to. | `float` | `1.0` is fully connected. |

```python
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.4
GATE = 0.05
DECAY_SHIFT = 3
REFRACTORY_SHIFT = 1
SPARSITY = 0.6

TIMESTEPS = 8
```

# Parameters

These are the parameters for our network:

|Parameter Name | Description | Type | Notes |
|:-------------:|:------------|:----:|:------|
| `layers` | A simple list describing the number of neurons per layer. | `list[int]` | The first entry is the input width, the last is the output width. |

```python
LAYERS = [10, 15, 20, 5]
```

# Designing a network

A layer is where nearly all of the contract lives, because a layer is the thing
that gets generated. `_Layer` requires:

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

Every one of those is something a containing network actually calls. The
network decides the order its layers run in, and nothing else.

`_Network`, by contrast, requires only `forward` and `generate_network`. That
is deliberate: how you feed the first layer and how you read an answer out of
the last one are statements about a particular design, not about networks in
general, so they stay in `demo_snn.py` and out of the package.

```python
layers = [
    SpikingLayer(
        in_features=a,
        neuron_count=b,
        sparsity=SPARSITY,
        # The last layer inhibits itself laterally; the hidden ones do not.
        inhibition=(i == len(LAYERS) - 2),
        threshold=random() * (MAX_THRESHOLD - MIN_THRESHOLD) + MIN_THRESHOLD,
        gate=GATE,
        decay_shift=DECAY_SHIFT,
        refractory_shift=REFRACTORY_SHIFT,
    )
    for i, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:]))
]

network = SpikingNetwork(layers=layers)

print(network)
```

<!-- #region -->
## Section by section

### The layer's interface
```python
self.interface = _LayerInterface(
    name="spiking_layer",
    params=[SvParameter(type="int", name="IN_FEATURES", value=in_features), ...],
    io=[SvInput(name="clk", size="logic"), ...],
    sv=None,
    sparsity=sparsity,
    inhibition=inhibition,
    in_features=in_features,
    neuron_count=neuron_count,
    linear=MaskedLinear(in_features, neuron_count, sparsity),
    neuron=LifNeuron(count=neuron_count, ...),
)

self.linear = self.interface.linear
self.neuron = self.interface.neuron
```

`_LayerInterface` is the layer's description of itself: the module boundary it
generates (`name`, `params`, `io`, and optionally the `sv` file to check
against), plus what it is made of. Set `sv` to a path and the layer refuses to
be constructed if the file disagrees with it - the neuron demo shows that.

The two assignments underneath are not redundant. A dataclass field is
invisible to torch, so assigning `linear` and `neuron` as attributes is what
registers their parameters and puts them in front of the optimiser.

### MaskedLinear
```python
linear = MaskedLinear(in_features, neuron_count, sparsity)
```

A drop-in `nn.Linear` with a fixed binary connection mask. With
`sparsity=0.6` each neuron listens to 60% of the previous layer, chosen at
random and then frozen: the mask is a buffer, not a parameter, so training
moves the weights but never the connectivity. Fewer connections means fewer
weights to store and fewer additions per timestep, which is the whole reason to
want it in hardware.

### Lateral inhibition in the final layer
```python
self.inhibition_weights = nn.Parameter(
    -0.5 * (torch.ones(neuron_count, neuron_count) - torch.eye(neuron_count))
)
```

These are weights that inhibit neurons within the same layer, so that when one
fires the others are pushed away from firing. Think of each row as the source
neuron and each column as the destination. Entry (1,1) would be neuron 1
inhibiting itself, which is not useful, so the diagonal is removed.

If we have 3 output neurons, we start from a 3x3 matrix of ones:

$$\begin{bmatrix} 1 & 1 & 1 \\ 1& 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}$$

subtract the identity:

$$\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

getting:

$$\begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix}$$

and finally multiply by the inhibition strength, here -0.5:

$$\begin{bmatrix} 0 & -0.5 & -0.5 \\ -0.5 & 0 & -0.5 \\ -0.5 & -0.5 & 0 \end{bmatrix}$$

Reading it back: neuron 1 does not inhibit itself, but when it fires it pushes
neurons 2 and 3 down by 0.5, and so on. It is an `nn.Parameter`, so the
optimiser is free to decide how much of that pressure is actually useful.

### The layer's forward()
```python
def forward(self, spikes, state):
    current = self.linear(spikes)

    if self.inhibition_weights is not None and self.prev_spikes is not None:
        current = current + self.prev_spikes @ self.inhibition_weights.T

    out, new_state = self.neuron(current, state)

    self.prev_spikes = out
    return out, new_state
```

Three steps: turn incoming spikes into a current through the synaptic weights,
subtract whatever this layer's own last output is inhibiting, and hand the
current to the neurons.

`prev_spikes` comes from `_Layer` itself. The layer remembers its own previous
output, so inhibition never has to be threaded back in through the network's
`forward` - the network passes spikes forward and nothing else. Call
`network.clear_spikes()` between independent inputs to forget it.

### The network's forward()
```python
def forward(self, spikes, states):
    new_states = []
    all_spikes = []

    for layer, state in zip(self.layers, states):
        spikes, state = layer(spikes, state)
        new_states.append(state)
        all_spikes.append(spikes)

    return spikes, new_states, all_spikes
```

One timestep for the whole network: each layer's spikes are the next layer's
input, and the states come back out to be passed in again next timestep. The
network knows the order of its layers and nothing about what any of them are -
which is exactly what it knows when it generates them, further down.

> To see how this forward pass is driven over many timesteps and batches, see
> the training loop demo.
<!-- #endregion -->

# Seeing it react!

```python
input_spikes = latency_encode(torch.rand(LAYERS[0]), time_steps=TIMESTEPS)

states = network.initial_states(batch=1)
network.clear_spikes()

membrane_hist = []
spike_hist = []

for t in range(TIMESTEPS):
    spikes, states, layer_spikes = network(input_spikes[t].reshape(1, -1), states)

    membrane_hist.append([s.v.detach() for s in states])
    spike_hist.append([s.detach() for s in layer_spikes])

print("Final output spikes:", spikes)
```

```python
n_layers = len(LAYERS) - 1
layer_names = [f"Layer {i + 1}  ({LAYERS[i]}→{LAYERS[i + 1]})" for i in range(n_layers)]

# Reshape history into [layer][T, neurons] numpy arrays (squeeze batch dim if present)
mem = []
spk = []
for l in range(n_layers):
    m = torch.stack([membrane_hist[t][l] for t in range(TIMESTEPS)]).detach().numpy()
    s = torch.stack([spike_hist[t][l] for t in range(TIMESTEPS)]).detach().numpy()
    mem.append(m.reshape(TIMESTEPS, LAYERS[l + 1]))
    spk.append(s.reshape(TIMESTEPS, LAYERS[l + 1]))

inp = input_spikes.detach().numpy().reshape(TIMESTEPS, LAYERS[0])  # [T, n_input]

# ── Figure 1: Membrane potential traces ──────────────────────────────────────
fig, axes = plt.subplots(n_layers, 1, figsize=(13, 4 * n_layers), sharex=True)
if n_layers == 1:
    axes = [axes]

for l, ax in enumerate(axes):
    for n in range(LAYERS[l + 1]):
        ax.plot(mem[l][:, n], label=f"Neuron {n}")
    ax.set_title(f"Membrane Potentials — {layer_names[l]}")
    ax.set_ylabel("Voltage")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Timestep")
plt.suptitle("Membrane Potential History", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# ── Figure 2: Spike raster plot ───────────────────────────────────────────────
fig, axes = plt.subplots(
    n_layers + 1, 1, figsize=(13, 2.5 * (n_layers + 1)), sharex=True
)

# Input layer
ax = axes[0]
for n in range(LAYERS[0]):
    times = np.where(inp[:, n])[0]
    ax.scatter(times, [n] * len(times), marker="|", s=300, linewidths=2, color=f"C{n}")
ax.set_title(f"Input  ({LAYERS[0]} neurons)")
ax.set_yticks(range(LAYERS[0]))
ax.set_ylabel("Neuron")
ax.grid(True, alpha=0.3)

# Hidden + output layers
for l in range(n_layers):
    ax = axes[l + 1]
    for n in range(LAYERS[l + 1]):
        times = np.where(spk[l][:, n])[0]
        ax.scatter(
            times, [n] * len(times), marker="|", s=300, linewidths=2, color=f"C{n}"
        )
    ax.set_title(layer_names[l])
    ax.set_yticks(range(LAYERS[l + 1]))
    ax.set_ylabel("Neuron")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Timestep")
plt.suptitle("Spike Raster", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# ── Figure 3: Output firing-time distribution ─────────────────────────────────
output_spk = spk[-1]  # [T, n_output]
n_out = LAYERS[-1]

n_cols = math.ceil(math.sqrt(n_out))
n_rows = math.ceil(n_out / n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), sharey=True)
axes_flat = np.array(axes).flatten()

for n in range(n_out):
    ax = axes_flat[n]
    times = np.where(output_spk[:, n])[0]
    if len(times):
        ax.hist(
            times,
            bins=range(TIMESTEPS + 1),
            color=f"C{n}",
            alpha=0.75,
            edgecolor="black",
        )
        ax.axvline(
            times.mean(),
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean: {times.mean():.1f}",
        )
        ax.legend(fontsize=9)
    else:
        ax.text(
            0.5,
            0.5,
            "No spikes",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
            color="grey",
        )
    ax.set_title(f"Output Neuron {n}")
    ax.set_xlabel("Timestep")

# Hide any unused subplot slots
for n in range(n_out, len(axes_flat)):
    axes_flat[n].set_visible(False)

axes_flat[0].set_ylabel("Spike count")
plt.suptitle("Output Layer — Firing Time Distribution", fontsize=14)
plt.tight_layout()
plt.show()
```

# Cutting a layer across cores

Before generating anything, the network gets to decide how much hardware each
layer is allowed. `set_core_count` spreads a layer's neurons over several
computation cores, and `split_weights` writes one memory image per core so each
core loads only the rows it needs.

The layer answers `core_count` and `neurons_per_core` so the network can size
the design without knowing anything else about it.

```python
hidden = network.layers[1]
hidden.set_core_count(4)

print(f"{hidden.neuron_count} neurons over {hidden.core_count} cores "
      f"= {hidden.neurons_per_core} per core")

for path in hidden.split_weights(Path("build"), layer_index=1):
    print(f"{path.name}: {len(path.read_text().splitlines())} words")
```

# Generating the design

This is the part a plain `nn.Module` cannot do. `generate_network` walks the
layers in order and, for each one, asks it to write its own module, write its
own weights, and describe how it wants to be wired in.

That last answer comes back as a `LayerHookup`: the signal declarations, the
instantiation, and the names to chain - the next layer's `sINs` is this layer's
`spikes`, and it starts when this one is `done`. Adding a new kind of layer
means teaching it to describe itself, not teaching the network about it.

```python
top = network.generate_network(Path("build"), network_name="demo_top")

for path in sorted(Path("build").iterdir()):
    print(path.name)
```

```python
print(top.read_text())
```

```python
print((Path("build") / "spiking_layer_0.sv").read_text())
```

Notice what the layer's module contains: a `$readmemh` of the weight file it
wrote itself, an accumulator over the incoming spikes, and then the neuron
bank, pasted in verbatim from `LifNeuron.instantiate_neuron()`. The layer never
had to know how a neuron is built either.

# Being right about it

`reference_step` is each layer's timestep in integer arithmetic, matching what
the RTL does down to the shifts. Chaining those steps into a whole run is
`reference_run`, and it lives on the network in `demo_snn.py` rather than in
ptsv, because knowing what the first layer is and how to feed it is a statement
about this design.

Run it, and you have the numbers a simulation of the generated SystemVerilog is
required to reproduce.

```python
reference_spikes, potentials = network.reference_run(input_spikes)

print("timestep : output spikes (integer reference)")
for t, row in enumerate(reference_spikes.tolist()):
    print(f"{t:8} : {row}")

print("\nfinal integer potentials, output layer:")
print(potentials[-1].tolist())
```
