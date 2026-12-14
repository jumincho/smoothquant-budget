"""Triton activation conversion and rescaling around signed INT8 GEMMs, with joint QKV.

:func:`convert` quantizes an FP16 activation matrix with one dynamic absmax step (per group
when several projections share one interleaved output) into zero-padded INT8 rows, or
quantizes and dequantizes it in place of an FP16 output QDQ. :func:`rescale` turns an INT32
accumulator back into FP16 with the input step, the per-group weight steps and the bias.

:class:`FusedInt8Linear` runs ``convert``, ``torch._int_mm`` and ``rescale``, and can hold Q, K
and V as one packed projection. :class:`JointQuery` and :class:`JointFollower` let OPT's
attention keep calling ``q_proj``, ``k_proj`` and ``v_proj`` while the three outputs come from
one GEMM. The rounding matches :class:`~sqbudget.int8.linear.Int8Linear` bit for bit.

Needs triton and a CUDA GPU (``pip install 'sqbudget[int8]'``).
"""

import weakref
from collections.abc import Sequence
from typing import Any

from . import MISSING_KERNELS
from .linear import Int8Linear

try:
    import torch
    import triton
    import triton.language as tl
    from torch import nn
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError as error:
    raise ImportError(MISSING_KERNELS) from error

__all__ = [
    "FusedInt8Linear",
    "JointFollower",
    "JointQuery",
    "convert",
    "fuse_linears",
    "rescale",
]


@triton.jit
def _absmax_tiles(
    values,
    maxima,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    index = tile * BLOCK + tl.arange(0, BLOCK)
    source = index // WIDTH * (GROUPS * WIDTH) + group * WIDTH + index % WIDTH
    value = tl.load(values + source, index < ROWS * WIDTH, other=0).to(tl.float32)
    tl.store(maxima + group * TILES + tile, tl.max(tl.abs(value), axis=0))


@triton.jit
def _convert(
    values,
    maxima,
    steps,
    output,
    ROWS: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILES: tl.constexpr,
    REDUCE: tl.constexpr,
    DEQUANTIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    partial = tl.arange(0, REDUCE)
    maximum = tl.load(maxima + group * TILES + partial, partial < TILES, other=0)
    # Match the source FP16 rounding for clamp, division, rounding, and QDQ.
    maximum = tl.maximum(tl.max(maximum, axis=0), 1.0e-5).to(tl.float16)
    step = tl.div_rn(maximum.to(tl.float32), 127.0).to(tl.float16).to(tl.float32)
    if tile == 0:
        tl.store(steps + group, step)
    index = tile * BLOCK + tl.arange(0, BLOCK)
    source = index // WIDTH * (GROUPS * WIDTH) + group * WIDTH + index % WIDTH
    value = tl.load(values + source, index < ROWS * WIDTH, other=0).to(tl.float32)
    ratio = tl.div_rn(value, step).to(tl.float16).to(tl.float32)
    rounded = libdevice.rint(ratio)
    if DEQUANTIZE:  # noqa: SIM108 (kernel kept as measured)
        result = rounded * step
    else:
        result = tl.clamp(rounded, -127.0, 127.0).to(tl.int8)
    tl.store(output + group * PADDED_ROWS * WIDTH + index, result, index < PADDED_ROWS * WIDTH)


@triton.jit
def _rescale(
    accum,
    input_step,
    weight_steps,
    bias,
    output,
    ELEMENTS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < ELEMENTS
    column = index % WIDTH
    step = tl.load(input_step).to(tl.float32)
    w_step = tl.load(weight_steps + column // GROUP_WIDTH).to(tl.float32)
    value = tl.load(accum + index, valid, other=0).to(tl.float32) * (step * w_step)
    if HAS_BIAS:
        value = value + tl.load(bias + column).to(tl.float32)
    tl.store(output + index, value, valid)


def convert(
    values: torch.Tensor, rows: int, width: int, *, groups: int = 1, dequantize: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an interleaved FP16 matrix per group to padded INT8, or quantize-dequantize it.

    ``values`` holds ``rows`` rows of ``groups * width`` columns, group ``g`` in columns
    ``g * width`` to ``(g + 1) * width``. Each group gets one absmax step. Returns the output of
    shape ``(groups, padded_rows, width)`` and the FP16 steps of shape ``(groups,)``. INT8
    output pads the rows with zeros to at least 32 and a multiple of 8, the shapes
    ``torch._int_mm`` accepts. QDQ output (``dequantize=True``) is FP16 and not padded.
    """
    if values.dtype != torch.float16 or not values.is_cuda or not values.is_contiguous():
        raise ValueError("Triton conversion requires contiguous CUDA FP16 values")
    if values.numel() != rows * width * groups or not rows or not width:
        raise ValueError("Invalid grouped activation layout")
    block = 4096
    tiles = triton.cdiv(rows * width, block)
    padded = rows if dequantize else max(32, triton.cdiv(rows, 8) * 8)
    dtype = torch.float16 if dequantize else torch.int8
    output = torch.empty((groups, padded, width), dtype=dtype, device=values.device)
    maxima = torch.empty((groups, tiles), dtype=torch.float32, device=values.device)
    steps = torch.empty((groups,), dtype=torch.float16, device=values.device)
    _absmax_tiles[(tiles, groups)](values, maxima, rows, width, groups, tiles, block)
    _convert[(triton.cdiv(padded * width, block), groups)](
        values,
        maxima,
        steps,
        output,
        rows,
        padded,
        width,
        groups,
        tiles,
        triton.next_power_of_2(tiles),
        dequantize,
        block,
    )
    return output, steps


def rescale(
    accum: torch.Tensor,
    input_step: torch.Tensor,
    weight_steps: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
) -> torch.Tensor:
    """Rescale the first ``rows`` rows of an INT32 accumulator to FP16 and add the bias.

    Column ``c`` uses ``input_step * weight_steps[c // group_width]``, computed in FP32 without
    fused multiply-add so the result matches the eager FP32 arithmetic.
    """
    columns = accum.size(1)
    output = torch.empty((rows, columns), dtype=torch.float16, device=accum.device)
    block = 2048
    _rescale[(triton.cdiv(rows * columns, block),)](
        accum,
        input_step,
        weight_steps,
        bias if bias is not None else weight_steps,
        output,
        rows * columns,
        columns,
        columns // weight_steps.numel(),
        bias is not None,
        block,
        enable_fp_fusion=False,
    )
    return output


class FusedInt8Linear(nn.Module):
    """Signed INT8 projection with Triton conversions around ``torch._int_mm``.

    ``packed_weight`` stacks ``groups`` projections of equal width (one for most projections,
    three for joint QKV), each with its own step in ``weight_steps``. With several groups the
    forward pass returns one tensor per group.
    """

    packed_weight: torch.Tensor
    weight_steps: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        packed_weight: torch.Tensor,
        weight_steps: torch.Tensor,
        bias: torch.Tensor | None,
        groups: int,
        quantize_output: bool,
    ) -> None:
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("weight_steps", weight_steps.reshape(-1))
        self.register_buffer("bias", bias)
        self.groups = groups
        self.quantize_output = quantize_output

    @classmethod
    def from_int8_linear(cls, linear: Int8Linear) -> "FusedInt8Linear":
        """Reuse the packed weight, step and bias of a baseline INT8 projection."""
        return cls(linear.packed_weight, linear.weight_step, linear.bias, 1, linear.quantize_output)

    @classmethod
    def from_fused(cls, module: "FusedInt8Linear") -> "FusedInt8Linear":
        """Build this class from another fused projection, sharing its buffers."""
        return cls(
            module.packed_weight,
            module.weight_steps,
            module.bias,
            module.groups,
            module.quantize_output,
        )

    @classmethod
    def joint_qkv(cls, projections: Sequence[Int8Linear]) -> "FusedInt8Linear":
        """Pack the Q, K and V projections into one three-group projection."""
        biases = [projection.bias for projection in projections]
        if any(bias is None for bias in biases) and not all(bias is None for bias in biases):
            raise ValueError("The QKV projections must use matching bias semantics")
        return cls(
            torch.cat([projection.packed_weight for projection in projections]),
            torch.stack([projection.weight_step for projection in projections]),
            None if biases[0] is None else torch.cat([bias for bias in biases if bias is not None]),
            3,
            True,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        x = values.reshape(-1, values.shape[-1]).contiguous()
        rows, width = x.shape
        packed, step = convert(x, rows, width)
        accum = torch._int_mm(packed[0], self.packed_weight.T)
        result = rescale(accum, step, self.weight_steps, self.bias, rows)
        output_width = self.packed_weight.size(0) // self.groups
        if self.quantize_output:
            result, _ = convert(result, rows, output_width, groups=self.groups, dequantize=True)
        if self.groups == 1:
            return result.reshape(*values.shape[:-1], output_width)
        return tuple(value.reshape(*values.shape[:-1], output_width) for value in result.unbind(0))


class JointQuery(nn.Module):
    """Compute OPT's three dependent projections once at the start of attention.

    Installed as ``q_proj``. It returns the query and keeps the key and value for the two
    :class:`JointFollower` modules installed as ``k_proj`` and ``v_proj``.
    """

    def __init__(self, projection: nn.Module) -> None:
        super().__init__()
        self.projection = projection
        self._pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        query, key, value = self.projection(values)
        self._pending = values, key, value
        return query

    def take(self, values: torch.Tensor, index: int) -> torch.Tensor:
        """Return the key (index 1) or value (index 2) computed for the same input tensor."""
        if self._pending is None or self._pending[0] is not values:
            raise RuntimeError("Expected OPT to request Q, K, then V on the same input")
        output = self._pending[index]
        if index == 2:
            self._pending = None
        return output


class JointFollower(nn.Module):
    """Stand-in for ``k_proj`` or ``v_proj`` that returns the output kept by a JointQuery."""

    def __init__(self, query: JointQuery, index: int) -> None:
        super().__init__()
        self.query_ref = weakref.ref(query)
        self.index = index

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        query = self.query_ref()
        if query is None:
            raise RuntimeError("The joint QKV projection this follower reads was released")
        return query.take(values, self.index)


def fuse_linears(model: Any, *, join_qkv: bool = True) -> int:
    """Replace an OPT decoder's :class:`Int8Linear` projections with fused ones, in place.

    Keeps the deployed INT8 weights and steps. With ``join_qkv`` the Q, K and V projections of
    each layer become one :class:`JointQuery` and two :class:`JointFollower` modules. Returns
    the number of projections converted.
    """
    converted = 0
    for layer in model.model.decoder.layers:
        attention = layer.self_attn
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        if not all(isinstance(projection, Int8Linear) for projection in projections):
            raise TypeError("Expected an OPT decoder with packed projection modules")
        if join_qkv:
            query = JointQuery(FusedInt8Linear.joint_qkv(projections))
            attention.q_proj = query
            attention.k_proj = JointFollower(query, 1)
            attention.v_proj = JointFollower(query, 2)
        else:
            attention.q_proj, attention.k_proj, attention.v_proj = (
                FusedInt8Linear.from_int8_linear(projection) for projection in projections
            )
        for owner, name in ((attention, "out_proj"), (layer, "fc1"), (layer, "fc2")):
            setattr(owner, name, FusedInt8Linear.from_int8_linear(getattr(owner, name)))
        converted += 6
    return converted
