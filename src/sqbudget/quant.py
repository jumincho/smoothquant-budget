"""Simulated INT8 quantization (quantize, then dequantize) in the model's own dtype.

``qdq`` maps a tensor onto a symmetric signed grid whose step is the absolute maximum divided
by ``2**(bits - 1) - 1`` and maps it back, rounding in the source dtype like the reference
SmoothQuant fake quantizer. The step is computed per tensor, per window, per output channel or
per token depending on the reduction dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

WeightGranularity = Literal["per_tensor", "per_channel"]
ActivationGranularity = Literal["per_tensor", "per_token"]


def qdq(x: torch.Tensor, bits: int = 8, dim: int | tuple[int, ...] | None = None) -> torch.Tensor:
    """Quantize ``x`` to a signed ``bits``-bit absmax grid and dequantize it again.

    ``dim`` names the dimensions that share one step. ``None`` gives one step for the tensor.
    """
    if not 2 <= bits <= 8:
        raise ValueError("bits must be between 2 and 8")
    qmax = (1 << (bits - 1)) - 1
    absmax = x.abs().amax() if dim is None else x.abs().amax(dim=dim, keepdim=True)
    step = absmax.clamp_min(1e-5).div(qmax)
    return (x / step).round_().mul_(step)


@dataclass(frozen=True)
class Granularity:
    """How many INT8 steps a projection uses for its weight and its activations."""

    weight: WeightGranularity = "per_tensor"
    activation: ActivationGranularity = "per_tensor"
    activation_bits: int = 8


COARSE = Granularity("per_tensor", "per_tensor")
FINE = Granularity("per_channel", "per_token")


class QuantizedLinear(nn.Module):
    """A linear layer with a simulated W8A8 weight and dynamically quantized activations.

    A per-tensor activation step covers one evaluation window. OPT flattens the batch and
    sequence dimensions before its MLP, so the layer restores the window boundary from
    ``window_length`` before it takes the maximum. With ``quantize_output`` the result is
    quantized the same way, as SmoothQuant does for the Q, K and V projections.
    """

    weight: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        granularity: Granularity,
        window_length: int,
        quantize_output: bool = False,
    ) -> None:
        super().__init__()
        weight_dim = -1 if granularity.weight == "per_channel" else None
        self.register_buffer("weight", qdq(weight, 8, weight_dim))
        self.register_buffer("bias", bias)
        self.granularity = granularity
        self.window_length = window_length
        self.quantize_output = quantize_output

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    def quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the dynamic activation quantizer of this layer."""
        bits = self.granularity.activation_bits
        if self.granularity.activation == "per_token":
            return qdq(x, bits, -1)
        shape = x.shape
        windows = x.reshape(-1, self.window_length, shape[-1])
        return qdq(windows, bits, (-2, -1)).reshape(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(self.quantize_activation(x), self.weight, self.bias)
        return self.quantize_activation(y) if self.quantize_output else y


class FoldedLinear(nn.Module):
    """A full-precision linear layer whose weight and bias already hold the smoothing fold."""

    weight: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class FoldedLayerNorm(nn.Module):
    """A LayerNorm that divides its output by the smoothing scale.

    With a ``center`` the channel centre is subtracted before the division, and the projections
    behind the norm add it back through their bias (see :func:`corrected_bias`).
    """

    weight: torch.Tensor
    bias: torch.Tensor

    def __init__(
        self, norm: nn.LayerNorm, scale: torch.Tensor, center: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        if norm.bias is None:
            raise TypeError("the LayerNorm needs a bias to absorb the fold")
        self.normalized_shape = tuple(norm.normalized_shape)
        self.eps = norm.eps
        self.register_buffer("weight", norm.weight / scale)
        if center is None:
            self.register_buffer("bias", norm.bias / scale)
        else:
            bias = (norm.bias.float() - center.float()) / scale.float()
            self.register_buffer("bias", bias.to(norm.bias.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


def corrected_bias(linear: nn.Linear, center: torch.Tensor) -> torch.Tensor:
    """Bias that adds a removed input centre back: ``b + W @ center``, computed in float32."""
    bias = None if linear.bias is None else linear.bias.float()
    return F.linear(center.float(), linear.weight.float(), bias).to(linear.weight.dtype)
