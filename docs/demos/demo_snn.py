"""A tiny spiking network written with ptsv's primitives.

The demo notebooks in this directory import from here. Everything is a
subclass of `_Neuron`, `_Layer` or `_Network`, so the same objects that train
also write the SystemVerilog - which is the whole point of the package, and
the reason the demos do not use bare `nn.Module`s.

It lives in a file rather than in the notebooks because `export_model` records
the file a model's class came from, and `load_model` imports it back to rebuild
the model. A class defined in a notebook cell has no file to record.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from ptsv import (
    LayerHookup,
    MaskedLinear,
    SvInput,
    SvOutput,
    SvParameter,
    _Layer,
    _LayerInterface,
    _Network,
    _NetworkInterface,
    _Neuron,
    _NeuronInterface,
    make_module_header,
)
from torch import nn

# Fixed point: the RTL works in integers, so every weight, threshold and
# membrane potential is stored as `value * SCALE` rounded to an integer.
SCALE = 256
WEIGHT_DEPTH = 16
POTENTIAL_DEPTH = 24


@dataclass
class NeuronState:
    """The state a neuron carries from one timestep to the next."""

    v: torch.Tensor


class _SurrogateSpike(torch.autograd.Function):
    """A step function forwards, a smooth bump backwards.

    A spike is a step, and a step has no useful derivative, so the backward
    pass substitutes the derivative of a fast sigmoid. The hardware only ever
    sees the forward half.
    """

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output / (1.0 + ctx.alpha * x.abs()) ** 2, None


def spike(x: torch.Tensor, alpha: float = 100.0) -> torch.Tensor:
    return _SurrogateSpike.apply(x, alpha)


def shift_right(x: torch.Tensor, amount: int) -> torch.Tensor:
    """Arithmetic right shift, the way the generated RTL does it with `>>>`."""
    return torch.div(x, 2**amount, rounding_mode="floor")


def to_fixed(x: torch.Tensor) -> torch.Tensor:
    """Round a float tensor into the integers the hardware stores."""
    return torch.round(x * SCALE).to(torch.int64)


def latency_encode(x: torch.Tensor, time_steps: int) -> torch.Tensor:
    """Turn intensities in [0, 1] into spikes: the brighter, the earlier.

    Returns `[time_steps, *x.shape]` of ones and zeros. A zero intensity never
    spikes at all rather than spiking last.
    """
    x = x.clamp(0.0, 1.0)
    times = ((1.0 - x) * (time_steps - 1)).round().long()
    grid = torch.arange(time_steps, device=x.device).view(-1, *([1] * x.dim()))
    return ((times.unsqueeze(0) == grid) & (x.unsqueeze(0) > 0)).to(x.dtype)


class LifNeuron(_Neuron):
    """A bank of leaky integrate-and-fire neurons, and the RTL for one.

    `_Neuron` asks for two things: `forward`, because it is a torch module, and
    `instantiate_neuron`, because the layer that contains it has to be able to
    drop it in without knowing how it is built.

    The dynamics are the ones the FPGA design implements. Each timestep the
    potential leaks towards the gate - slowly when it is above it, more slowly
    still when it is below it, which is what makes the refractory period - and
    then the input current is added. Crossing the threshold emits a spike and
    resets the potential to zero, i.e. to below the gate, so the neuron has to
    climb back before it is sensitive again.

    `decay_shift` and `refractory_shift` are shifts rather than divisions
    because a shift is free in hardware; that constraint is why they are
    integers here and not learnable.
    """

    def __init__(
        self,
        count: int,
        threshold: float,
        gate: float,
        decay_shift: int,
        refractory_shift: int,
        sv: Path | None = None,
    ):
        super().__init__()

        self.count = count
        self.decay_shift = decay_shift
        self.refractory_shift = refractory_shift

        # What the optimiser is allowed to move. One value per neuron, so
        # training can pull a layer apart into a population of differently
        # tuned neurons rather than one neuron repeated.
        self.threshold = nn.Parameter(torch.full((count,), float(threshold)))
        self.gate = nn.Parameter(torch.full((count,), float(gate)))

        self.interface = _NeuronInterface(
            name="lif_neuron",
            params=[
                SvParameter(type="int", name="POTENTIAL_DEPTH", value=POTENTIAL_DEPTH),
                SvParameter(
                    type="int",
                    name="THRESHOLD",
                    value=to_fixed(self.threshold[0]).item(),
                ),
                SvParameter(
                    type="int", name="GATE", value=to_fixed(self.gate[0]).item()
                ),
                SvParameter(type="int", name="DECAY_SHIFT", value=decay_shift),
                SvParameter(
                    type="int", name="REFRACTORY_SHIFT", value=refractory_shift
                ),
            ],
            io=[
                SvInput(name="clk", size="logic"),
                SvInput(name="rst", size="logic"),
                SvInput(name="en", size="logic"),
                SvInput(name="current", size="logic signed [POTENTIAL_DEPTH-1:0]"),
                SvOutput(name="spike", size="logic"),
                SvOutput(name="potential", size="logic signed [POTENTIAL_DEPTH-1:0]"),
            ],
            sv=sv,
        )

    def initial_state(self, batch: int = 1) -> NeuronState:
        return NeuronState(v=self.gate.detach().expand(batch, self.count).clone())

    def forward(
        self, current: torch.Tensor, state: NeuronState
    ) -> tuple[torch.Tensor, NeuronState]:
        v = state.v
        below = (v < self.gate).to(v.dtype)
        rate = below / 2**self.refractory_shift + (1.0 - below) / 2**self.decay_shift

        v = v + (self.gate - v) * rate + current
        z = spike(v - self.threshold)
        v = v * (1.0 - z)

        return z, NeuronState(v=v)

    def reference_step(
        self, current: torch.Tensor, potential: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same timestep in integers, to be checked against the RTL."""
        gate = to_fixed(self.gate)
        threshold = to_fixed(self.threshold)

        below = potential < gate
        step = torch.where(
            below,
            shift_right(gate - potential, self.refractory_shift),
            shift_right(gate - potential, self.decay_shift),
        )

        potential = potential + step + current
        spikes = (potential >= threshold).to(torch.int64)
        potential = potential * (1 - spikes)

        return spikes, potential

    def instantiate_neuron(self) -> str:
        """The SystemVerilog that drops this bank of neurons into a layer.

        The layer pastes this into its body and never learns how a neuron is
        built: the per-neuron thresholds ride along as a localparam array, so
        adding a parameter here does not change the layer at all.
        """
        thresholds = ", ".join(str(v) for v in to_fixed(self.threshold).tolist())
        gates = ", ".join(str(v) for v in to_fixed(self.gate).tolist())

        return (
            f"\tlocalparam int THRESHOLDS [{self.count}] = '{{{thresholds}}};\n"
            f"\tlocalparam int GATES [{self.count}] = '{{{gates}}};\n\n"
            "\tgenerate\n"
            f"\t\tfor (genvar i = 0; i < {self.count}; i++) begin : neuron_bank\n"
            "\t\t\tlif_neuron #(\n"
            "\t\t\t\t.POTENTIAL_DEPTH(POTENTIAL_DEPTH),\n"
            "\t\t\t\t.THRESHOLD(THRESHOLDS[i]),\n"
            "\t\t\t\t.GATE(GATES[i]),\n"
            f"\t\t\t\t.DECAY_SHIFT({self.decay_shift}),\n"
            f"\t\t\t\t.REFRACTORY_SHIFT({self.refractory_shift})\n"
            "\t\t\t) u_neuron (\n"
            "\t\t\t\t.clk(clk),\n"
            "\t\t\t\t.rst(rst),\n"
            "\t\t\t\t.en(accumulated),\n"
            "\t\t\t\t.current(currents[i]),\n"
            "\t\t\t\t.spike(spikes[i]),\n"
            "\t\t\t\t.potential(potentials[i])\n"
            "\t\t\t);\n"
            "\t\tend\n"
            "\tendgenerate\n"
        )

    def create_neuron_file(self, export_path: Path) -> Path:
        """Write `lif_neuron.sv`.

        Not part of `_Neuron`'s contract - a design that instantiates a
        hand-written neuron would not need it - but the demo would generate a
        design with a missing module without it.
        """
        header = make_module_header(
            self.interface.name, self.interface.params, self.interface.io
        )
        body = """
	logic signed [POTENTIAL_DEPTH-1:0] v;
	logic signed [POTENTIAL_DEPTH-1:0] leaked;

	// Leak towards the gate, slower below it than above it.
	always_comb begin
		if (v < GATE) leaked = v + ((GATE - v) >>> REFRACTORY_SHIFT);
		else          leaked = v + ((GATE - v) >>> DECAY_SHIFT);
	end

	always_ff @(posedge clk) begin
		if (rst) begin
			v     <= GATE;
			spike <= 1'b0;
		end else if (en) begin
			if (leaked + current >= THRESHOLD) begin
				v     <= '0;
				spike <= 1'b1;
			end else begin
				v     <= leaked + current;
				spike <= 1'b0;
			end
		end else begin
			spike <= 1'b0;
		end
	end

	assign potential = v;

endmodule
"""
        path = Path(export_path)
        path.write_text(header + body)
        return path


class SpikingLayer(_Layer):
    """One layer: a weight matrix, a bank of neurons, and the RTL for both.

    Everything `_Layer` demands is something the containing network calls, so
    the network can chain layers around without knowing what any of them are.
    """

    def __init__(
        self,
        in_features: int,
        neuron_count: int,
        sparsity: float = 1.0,
        inhibition: bool = False,
        threshold: float = 1.0,
        gate: float = 0.2,
        decay_shift: int = 3,
        refractory_shift: int = 1,
    ):
        super().__init__()

        self.interface = _LayerInterface(
            name="spiking_layer",
            params=[
                SvParameter(type="int", name="IN_FEATURES", value=in_features),
                SvParameter(type="int", name="NEURON_COUNT", value=neuron_count),
                SvParameter(type="int", name="WEIGHT_DEPTH", value=WEIGHT_DEPTH),
                SvParameter(type="int", name="POTENTIAL_DEPTH", value=POTENTIAL_DEPTH),
            ],
            io=[
                SvInput(name="clk", size="logic"),
                SvInput(name="rst", size="logic"),
                SvInput(name="start", size="logic"),
                SvInput(name="sINs", size="logic [IN_FEATURES-1:0]"),
                SvOutput(name="spikes", size="logic [NEURON_COUNT-1:0]"),
                SvOutput(name="done", size="logic"),
            ],
            sv=None,
            sparsity=sparsity,
            inhibition=inhibition,
            in_features=in_features,
            neuron_count=neuron_count,
            linear=MaskedLinear(in_features, neuron_count, sparsity),
            neuron=LifNeuron(
                count=neuron_count,
                threshold=threshold,
                gate=gate,
                decay_shift=decay_shift,
                refractory_shift=refractory_shift,
            ),
        )

        # The interface holds them, but a plain dataclass field is invisible to
        # torch: assigning them here is what registers the parameters so the
        # optimiser can see them.
        self.linear = self.interface.linear
        self.neuron = self.interface.neuron

        if inhibition:
            # One neuron firing suppresses the others in the same layer. The
            # diagonal stays at zero: a neuron does not inhibit itself.
            self.inhibition_weights = nn.Parameter(
                -0.5
                * (torch.ones(neuron_count, neuron_count) - torch.eye(neuron_count))
            )
        else:
            self.inhibition_weights = None

        self._core_count = 1

        # The integer reference keeps its own inhibition history, so running it
        # does not disturb the float model's.
        self.reference_prev_spikes: torch.Tensor | None = None

    # -- torch side ---------------------------------------------------------

    @property
    def neuron_count(self) -> int:
        return self.interface.neuron_count

    @property
    def in_features(self) -> int:
        return self.interface.in_features

    def initial_state(self, batch: int = 1) -> NeuronState:
        return self.neuron.initial_state(batch)

    def forward(
        self, spikes: torch.Tensor, state: NeuronState
    ) -> tuple[torch.Tensor, NeuronState]:
        current = self.linear(spikes)

        if self.inhibition_weights is not None and self.prev_spikes is not None:
            current = current + self.prev_spikes @ self.inhibition_weights.T

        out, new_state = self.neuron(current, state)

        # `prev_spikes` comes from `_Layer`: the layer remembers its own last
        # output so the network does not have to hand it back.
        self.prev_spikes = out

        return out, new_state

    # -- the generation contract -------------------------------------------

    def module_name(self, index: int) -> str:
        return f"{self.interface.name}_{index}"

    @property
    def core_count(self) -> int:
        return self._core_count

    @property
    def neurons_per_core(self) -> int:
        return math.ceil(self.neuron_count / self._core_count)

    def set_core_count(self, core_count: int) -> None:
        if core_count < 1 or core_count > self.neuron_count:
            raise ValueError(
                f"{core_count} cores for {self.neuron_count} neurons is not a split "
                "this layer can make."
            )
        self._core_count = core_count

    def quantised_weights(self) -> torch.Tensor:
        """The weights the RTL sees: masked, scaled and rounded to integers."""
        with torch.no_grad():
            masked = self.linear.weights * self.linear.mask
            return to_fixed(masked)

    def quantised_biases(self) -> torch.Tensor:
        with torch.no_grad():
            return to_fixed(self.linear.biases)

    def _words(self, neurons: range) -> list[str]:
        """Weight memory contents: per neuron, its row, then its bias."""
        weights = self.quantised_weights()
        biases = self.quantised_biases()
        mask = (1 << WEIGHT_DEPTH) - 1
        digits = math.ceil(WEIGHT_DEPTH / 4)

        words = []
        for n in neurons:
            row = weights[n].tolist() + [biases[n].item()]
            words.extend(f"{value & mask:0{digits}x}" for value in row)
        return words

    def create_weight_file(self, export_path: Path) -> Path:
        path = Path(export_path)
        path.write_text("\n".join(self._words(range(self.neuron_count))) + "\n")
        return path

    def core_neurons(self, core: int) -> range:
        """Which neurons live on `core`. The last core takes the remainder."""
        per_core = self.neurons_per_core
        return range(core * per_core, min((core + 1) * per_core, self.neuron_count))

    def split_weights(self, export_dir: Path, layer_index: int = 0) -> list[Path]:
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        for core in range(self.core_count):
            path = export_dir / f"{self.module_name(layer_index)}_core{core}.mem"
            path.write_text("\n".join(self._words(self.core_neurons(core))) + "\n")
            paths.append(path)

        return paths

    def _readmem_lines(self, index: int) -> str:
        lines = ""
        words_per_neuron = self.in_features + 1
        for core in range(self.core_count):
            neurons = self.core_neurons(core)
            start = neurons.start * words_per_neuron
            end = neurons.stop * words_per_neuron - 1
            lines += (
                f'\t\t$readmemh("{self.module_name(index)}_core{core}.mem", '
                f"weights, {start}, {end});\n"
            )
        return lines

    def create_layer_file(self, export_path: Path, index: int = 0) -> Path:
        header = make_module_header(
            self.module_name(index), self.interface.params, self.interface.io
        )

        body = f"""
	localparam int WORDS_PER_NEURON = IN_FEATURES + 1;

	logic signed [WEIGHT_DEPTH-1:0] weights [NEURON_COUNT*WORDS_PER_NEURON];
	logic signed [POTENTIAL_DEPTH-1:0] currents [NEURON_COUNT];
	logic signed [POTENTIAL_DEPTH-1:0] potentials [NEURON_COUNT];
	logic accumulated;

	// One memory image per core, each loaded into the slice of the weight
	// memory that its own neurons occupy.
	initial begin
{self._readmem_lines(index)}	end

	// Weighted sum of the spikes arriving this timestep, plus the bias.
	always_comb begin
		for (int n = 0; n < NEURON_COUNT; n++) begin
			currents[n] = weights[n*WORDS_PER_NEURON + IN_FEATURES];
			for (int w = 0; w < IN_FEATURES; w++) begin
				if (sINs[w]) currents[n] += weights[n*WORDS_PER_NEURON + w];
			end
		end
	end

	always_ff @(posedge clk) begin
		if (rst) begin
			accumulated <= 1'b0;
			done        <= 1'b0;
		end else begin
			accumulated <= start;
			done        <= accumulated;
		end
	end

{self.neuron.instantiate_neuron()}
endmodule
"""
        path = Path(export_path)
        path.write_text(header + body)
        return path

    def instantiate_layer(self, index: int, sINs: str, start: str) -> LayerHookup:
        module = self.module_name(index)
        spikes = f"{module}_spikes"
        done = f"{module}_done"

        declarations = (
            f"\tlogic [{self.neuron_count - 1}:0] {spikes};\n\tlogic {done};\n"
        )

        instantiation = (
            f"\t{module} u_{module} (\n"
            "\t\t.clk(clk),\n"
            "\t\t.rst(rst),\n"
            f"\t\t.start({start}),\n"
            f"\t\t.sINs({sINs}),\n"
            f"\t\t.spikes({spikes}),\n"
            f"\t\t.done({done})\n"
            "\t);\n"
        )

        return LayerHookup(
            index=index,
            module=module,
            neuron_count=self.neuron_count,
            declarations=declarations,
            instantiation=instantiation,
            spikes=spikes,
            done=done,
            start=start,
            # Nothing here has to reach the top-level boundary. A layer that
            # needed one - an external memory port, say - would name it here
            # and the network would carry it up without knowing what it is.
            top_ports=[],
        )

    def reference_step(
        self, spikes: torch.Tensor, potential: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One timestep in integer arithmetic, matching the generated RTL.

        This is the thing the simulation is required to agree with. It uses the
        quantised weights, not the float ones, so a disagreement is a bug in
        the RTL rather than rounding.
        """
        weights = self.quantised_weights()
        biases = self.quantised_biases()

        current = spikes.to(torch.int64) @ weights.T + biases

        if (
            self.inhibition_weights is not None
            and self.reference_prev_spikes is not None
        ):
            with torch.no_grad():
                inhibition = to_fixed(self.inhibition_weights)
            current = current + self.reference_prev_spikes @ inhibition.T

        out, potential = self.neuron.reference_step(current, potential)
        self.reference_prev_spikes = out

        return out, potential


class SpikingNetwork(_Network):
    """The whole design: layers in order, and a top level that chains them.

    `_Network` asks for `forward` and `generate_network` and nothing else, on
    purpose - how you feed the first layer and how you read an answer out of
    the last one are statements about a particular design, so they live here
    and not in the package.

    The constructor takes exactly the fields of `_NetworkInterface` because
    `export_model` saves `vars(model.interface)` and `load_model` calls the
    constructor back with them.
    """

    def __init__(
        self,
        layers: list[SpikingLayer],
        name: str = "snn_top",
        io: list | None = None,
        params: list | None = None,
        sv: Path | None = None,
    ):
        super().__init__()

        self.interface = _NetworkInterface(
            name=name,
            io=io if io is not None else [],
            params=params if params is not None else [],
            sv=sv,
            layers=layers,
        )
        self.layers = nn.ModuleList(layers)

    @classmethod
    def from_sizes(cls, sizes: list[int], sparsity: float = 1.0, **kwargs):
        """Build a network from layer widths, the last layer inhibiting."""
        return cls(
            layers=[
                SpikingLayer(
                    in_features=a,
                    neuron_count=b,
                    sparsity=sparsity,
                    inhibition=(i == len(sizes) - 2),
                    **kwargs,
                )
                for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))
            ]
        )

    def initial_states(self, batch: int = 1) -> list[NeuronState]:
        return [layer.initial_state(batch) for layer in self.layers]

    def clear_spikes(self) -> None:
        """Forget the lateral inhibition history. Call between batches."""
        for layer in self.layers:
            layer.prev_spikes = None

    def forward(
        self, spikes: torch.Tensor, states: list[NeuronState]
    ) -> tuple[torch.Tensor, list[NeuronState], list[torch.Tensor]]:
        new_states = []
        all_spikes = []

        for layer, state in zip(self.layers, states):
            spikes, state = layer(spikes, state)
            new_states.append(state)
            all_spikes.append(spikes)

        return spikes, new_states, all_spikes

    def reference_run(
        self, input_spikes: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the integer reference for every timestep of `input_spikes`.

        Deliberately here and not in `_Layer`: chaining `reference_step` means
        knowing what the first layer is and how it is fed, which is a statement
        about this design.
        """
        potentials = [
            to_fixed(layer.neuron.gate.detach()).unsqueeze(0) for layer in self.layers
        ]
        for layer in self.layers:
            layer.reference_prev_spikes = None
        outputs = []

        for t in range(input_spikes.shape[0]):
            spikes = input_spikes[t].to(torch.int64).reshape(1, -1)
            for i, layer in enumerate(self.layers):
                spikes, potentials[i] = layer.reference_step(spikes, potentials[i])
            outputs.append(spikes)

        return torch.cat(outputs), potentials

    def generate_network(self, export_dir: Path, network_name: str = "") -> Path:
        """Write every layer, its weights, and the top level that chains them."""
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)

        name = network_name or self.interface.name

        self.layers[0].neuron.create_neuron_file(export_dir / "lif_neuron.sv")

        hookups: list[LayerHookup] = []
        sINs = "sINs"
        start = "start"

        for index, layer in enumerate(self.layers):
            layer.create_layer_file(
                export_dir / f"{layer.module_name(index)}.sv", index
            )
            layer.split_weights(export_dir, index)

            hookup = layer.instantiate_layer(index=index, sINs=sINs, start=start)
            hookups.append(hookup)

            # The next layer's inputs are this layer's spikes, and it starts
            # when this one is done. The network chains the names the layer
            # handed it and never looks inside.
            sINs = hookup.spikes
            start = hookup.done

        io = [
            SvInput(name="clk", size="logic"),
            SvInput(name="rst", size="logic"),
            SvInput(name="start", size="logic"),
            SvInput(name="sINs", size="logic [IN_FEATURES-1:0]"),
            SvOutput(name="spikes", size="logic [OUT_FEATURES-1:0]"),
            SvOutput(name="done", size="logic"),
        ]
        io.extend(port for hookup in hookups for port in hookup.top_ports)

        params = [
            SvParameter(
                type="int", name="IN_FEATURES", value=self.layers[0].in_features
            ),
            SvParameter(
                type="int", name="OUT_FEATURES", value=self.layers[-1].neuron_count
            ),
        ]

        top = make_module_header(name, params, io)
        top += "\n" + "".join(hookup.declarations for hookup in hookups)
        top += "\n" + "\n".join(hookup.instantiation for hookup in hookups)
        top += (
            f"\n\tassign spikes = {hookups[-1].spikes};\n"
            f"\tassign done = {hookups[-1].done};\n\nendmodule\n"
        )

        path = export_dir / f"{name}.sv"
        path.write_text(top)
        return path
