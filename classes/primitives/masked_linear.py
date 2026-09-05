import torch
import torch.nn as nn
import math
from math import floor
from random import randint
import torch.nn.functional as F

def build_random_mask(
    in_features: int, out_features: int, sparsity: float
) -> torch.Tensor:
    k = max(0, min(floor(sparsity * in_features), in_features))
    mask = torch.zeros((out_features, in_features), dtype=torch.float32)
    if k == 0:
        return mask
    for out_idx in range(out_features):
        active_inputs = torch.randperm(in_features)[:k]
        mask[out_idx, active_inputs] = 1.0
    return mask


def build_diagonal_mask(input_features, output_features, sparsity):
    # Absolutely dog shit // DO NOT USE lol
    return torch.tensor(
        [
            (
                [0] * i
                + [1] * floor(sparsity * input_features)
                + [0] * (input_features - floor(sparsity * input_features) - i)
            )[:input_features]
            for i, _ in enumerate(range(output_features))
        ]
    )


def build_spaced_mask(input_features, output_features, sparsity):
    # Worse and less useful than the random mask // DO NOT USE unless for experimentation /
    template = (
        ([1] + [0] * floor(1 / sparsity)) * floor(input_features * sparsity)
        + [0] * (input_features - floor(sparsity * input_features))
    )[:input_features]
    masks = []
    for _ in range(output_features):
        offset = randint(0, len(template))
        masks.append(template[offset:] + template[:offset])

    return torch.tensor(masks)


class MaskedLinear(nn.Module):
    """
    Drop-in linear layer with a fixed binary connection mask.
    mask shape must be (out_features, in_features).
    """

    def __init__(self, in_features, out_features, sparsity):
        super().__init__()
        
        mask = build_random_mask(in_features, out_features, sparsity)

        # Built on whatever device torch defaults to, like every other module
        # here, so a freshly constructed model is on one device and `.to(...)`
        # is the single place that choice is made. Forcing cuda here put the
        # parameters on the GPU while the mask buffer stayed on the CPU, and
        # forward() then failed on any machine that had a GPU at all.
        factory_kwargs = {"dtype": mask.dtype}

        self.in_features = in_features
        self.out_features = out_features

        if mask.shape != (out_features, in_features):
            raise ValueError(f"mask must have shape ({out_features}, {in_features}), got {tuple(mask.shape)}")

        self.mask: torch.Tensor
        self.register_buffer("mask", (mask != 0).to(dtype=mask.dtype))

        self.weights = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        self.biases = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self):
        # Same init style as nn.Linear
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
        if self.biases is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.biases, -bound, bound)

    def forward(self, input):
        # The mask is a buffer, so `.to(device)` carries it along with the
        # parameters; matching dtype is all that is left to do here.
        masked_weight = self.weights * self.mask.to(dtype=self.weights.dtype)
        return F.linear(input, masked_weight, self.biases)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.biases is not None}"

