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
    import ptsv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path.cwd().parents[2]))
    import ptsv

import matplotlib.pyplot as plt
import torch

from demo_snn import SCALE, LifNeuron, to_fixed
```

# Intro

This file illustrates the LIF model designed by Ben Orme-Smith and Ricardo
Carvalho. It is a simple model that uses exponential decay for the curve, and
it is meant to be implemented on an FPGA.

The neuron here is `LifNeuron` in `demo_snn.py`, and it is a **`ptsv._Neuron`**
rather than a bare `torch.nn.Module`. That is the whole difference this package
makes: the same object you simulate in Python is the object that writes the
SystemVerilog for itself, so there is no second description of the neuron to
keep in step with this one.

# This file

This file begins by considering only 1 neuron across 100 timesteps. It then
explains the parameters, runs the neuron, and finishes with the three things
being a `_Neuron` buys you: the RTL it emits, the check that the Python and the
SystemVerilog agree, and the integer reference the simulation has to match.

```python
N = 1  # number of neurons to consider
T = 100  # number of timesteps to integrate
```

# Parameters

These are the parameters for a single neuron:

|Parameter Name | Description | Type | Notes |
|:-------------:|:------------|:----:|:------|
| `Weight` | The value the membrane potential increases by whenever a spike comes in. | `int`/`float` | Lives in the layer, not the neuron: it is the synapse. |
| `Gate` | The equivalent to `0V`. If the membrane potential goes below this number, it will gradually increase to it. | `float` | Learnable. |
| `Threshold` | The ceiling. If the membrane potential goes above this value, it goes to 0 and gradually goes to the `Gate` value. | `float` | Learnable. In the FPGA design it is good for this to be as small as possible, to reduce bit depth. |
| `Decay Shift` | How fast the potential falls back to the `Gate` value when it is above it. Higher is slower. | `int` | A *shift*, not a divisor: the hardware leaks by `(GATE - v) >>> DECAY_SHIFT`, which costs nothing on an FPGA. |
| `Refractory Shift` | How fast the potential recovers when it is below the `Gate` value. Higher is slower. | `int` | Same reason as above. |

Feel free to change the values below to get a feel for the neuron! :)

```python
THRESHOLD = 1.0
GATE = 0.2
DECAY_SHIFT = 3
REFRACTORY_SHIFT = 1
WEIGHT = 0.45
```

<!-- #region -->
# Making a neuron

`_Neuron` asks for exactly two methods, and the second one is what makes it
more than an `nn.Module`:

| | |
| --- | --- |
| `forward` | it is a torch module, so it trains normally |
| `instantiate_neuron` | the SystemVerilog that drops this neuron into a layer |

A minimal one would look like this:

```python
from ptsv import _Neuron, _NeuronInterface, SvInput, SvOutput, SvParameter


class TinyNeuron(_Neuron):
    def __init__(self, threshold: float):
        super().__init__()

        # Marking the threshold as a learnable parameter.
        self.threshold = nn.Parameter(torch.tensor(threshold))

        # ...and describing the module boundary it is generated as.
        self.interface = _NeuronInterface(
            name="tiny_neuron",
            params=[SvParameter(type="int", name="THRESHOLD", value=1024)],
            io=[SvInput(name="clk", size="logic"), SvOutput(name="spike", size="logic")],
            sv=None,
        )

    def forward(self, inp, state):
        v_integrated = state - state / 8 + inp

        # A step function forwards, a smooth surrogate backwards, so that
        # something differentiable comes out the other side.
        z = spike(v_integrated - self.threshold)

        return z, v_integrated * (1.0 - z)

    def instantiate_neuron(self) -> str:
        return "\ttiny_neuron u_neuron (.clk(clk), .spike(spike));\n"
```

`_Neuron` names `ABCMeta` explicitly, so a subclass that forgets
`instantiate_neuron` fails when you construct it. `nn.Module` on its own would
have let it through and returned `None` from the missing method later on.
<!-- #endregion -->

# The playground

For this demo we use the fuller neuron in `demo_snn.py`, which has all the
parameters listed above. `LifNeuron` is a *bank* of neurons - one layer's worth
- so it takes a `count`; here that count is 1.

Each timestep it leaks towards the gate, adds whatever current arrived, and
fires if that crosses the threshold. Firing resets the potential to zero, which
is below the gate, and climbing back out of there is the refractory period.

```python
neuron = LifNeuron(
    count=N,
    threshold=THRESHOLD,
    gate=GATE,
    decay_shift=DECAY_SHIFT,
    refractory_shift=REFRACTORY_SHIFT,
)

state = neuron.initial_state()  # membrane potential, starting at the gate
z = torch.zeros(1, N)  # initial spike state
```

After that we need a harness to send signals into the neuron and collect what
comes back.

Below is a neuron experiencing a synapse every 4 timesteps. We put the values
into a couple of arrays and then display them with Matplotlib.

```python
voltages = []
spikes = []

for ts in range(T):
    current = torch.full((1, N), WEIGHT) if ts % 4 == 0 else torch.zeros(1, N)
    z, state = neuron(current, state)

    voltages.append(state.v)
    spikes.append(z)

voltages = torch.stack(voltages).detach()
spikes = torch.stack(spikes).detach()
```

# Membrane Potential

```python
plt.ylabel("v")
plt.xlabel("time [ms]")
plt.axhline(THRESHOLD, color="red", linestyle="--", linewidth=1, label="threshold")
plt.axhline(GATE, color="grey", linestyle="--", linewidth=1, label="gate")
plt.plot(voltages.numpy().reshape(T, N))
plt.legend()
```

# Spikes

```python
plt.ylabel("z")
plt.xlabel("time [ms]")
plt.plot(spikes.numpy().reshape(T, N))
```

# The other half: the RTL

Everything so far was an ordinary torch module. This is the part that is not.

`instantiate_neuron` returns the SystemVerilog that drops this bank of neurons
into a layer. The layer pastes it into its body and never learns how a neuron
is built - the per-neuron thresholds ride along as a `localparam` array, so
adding a parameter here does not change the layer at all.

```python
print(neuron.instantiate_neuron())
```

The module those instances refer to comes from the same object. `LifNeuron`
builds the header out of its own `_NeuronInterface` with `make_module_header`,
so the ports in the file and the ports in the Python cannot drift apart by
accident.

(`create_neuron_file` is *not* part of `_Neuron`'s contract - a design that
instantiates a hand-written neuron would not need it - but without it this demo
would generate a design with a module missing.)

```python
build = Path("build")
build.mkdir(exist_ok=True)

sv_path = neuron.create_neuron_file(build / "lif_neuron.sv")
print(sv_path.read_text())
```

# Checking the Python against the SystemVerilog

Give a `_NeuronInterface` the path to a `.sv` file and **construction fails
when the two disagree**. It parses the file's parameters and ports, diffs them
against what was declared in Python, and raises `InterfaceMismatch`.

The point is where the failure happens: at the object, not three hours later in
a simulation waveform.

```python
checked = LifNeuron(
    count=N,
    threshold=THRESHOLD,
    gate=GATE,
    decay_shift=DECAY_SHIFT,
    refractory_shift=REFRACTORY_SHIFT,
    sv=sv_path,
)
print("Python and SystemVerilog agree.")
```

Now the same thing with one parameter changed, as if somebody had edited the
`.sv` file and not the model. The mismatch report prints both sides before the
exception is raised.

```python
try:
    LifNeuron(
        count=N,
        threshold=THRESHOLD,
        gate=GATE,
        decay_shift=DECAY_SHIFT + 1,  # the file still says DECAY_SHIFT = 3
        refractory_shift=REFRACTORY_SHIFT,
        sv=sv_path,
    )
except ptsv.InterfaceMismatch as mismatch:
    print(f"caught: {mismatch}")
```

> One thing to know about the parser: it is line based and looks for the words
> `parameter`, `input` and `output`. `localparam` contains `parameter`, and a
> comment containing the word "input" can look like a port, so files you intend
> to check this way should keep both out of the module header.

# The integer reference

The last thing a generated design needs is something to be *right against*. The
hardware works in integers - every value is stored as `value * SCALE` rounded -
and `reference_step` is that same timestep done in integer arithmetic, shifts
and all. If the RTL simulation and this disagree, the RTL is wrong.

```python
potential = to_fixed(neuron.gate.detach()).unsqueeze(0)
reference_spikes = []

for ts in range(T):
    current = torch.full((1, N), to_fixed(torch.tensor(WEIGHT)).item(), dtype=torch.int64)
    if ts % 4:
        current = torch.zeros(1, N, dtype=torch.int64)

    z_int, potential = neuron.reference_step(current, potential)
    reference_spikes.append(z_int)

reference_spikes = torch.stack(reference_spikes)

float_times = torch.nonzero(spikes.reshape(T, N)[:, 0]).flatten().tolist()
int_times = torch.nonzero(reference_spikes.reshape(T, N)[:, 0]).flatten().tolist()

print(f"float spikes at:   {float_times}")
print(f"integer spikes at: {int_times}")
print(f"scale: one volt is {SCALE} counts")
```

Here the two line up exactly, but they need not: rounding the thresholds and
the weights into integers can move a threshold crossing by a timestep. That gap
is the quantisation error of the design, and being able to see it is the reason
the reference exists.
