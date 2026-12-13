"""Signed packed INT8 matrix-vector projections for single-token OPT decoding.

:func:`dp4a_gemv` runs in two launches. The first quantizes the one activation row to INT8 with
its own absmax step (per-token quantization for a single row). The second reads four INT8
values at a time as one 32-bit word on both sides, multiplies them with the signed
``dp4a.s32.s32`` instruction, accumulates in INT32 and rescales to FP16 with the bias.

:class:`DecodeInt8Linear` uses it for single-row inputs and falls back to
:class:`~sqbudget.int8.fused.FusedInt8Linear` for prompt rows.

Needs triton and a CUDA GPU (``pip install 'sqbudget[int8]'``).
"""

from typing import Any

from . import MISSING_KERNELS
from .fused import FusedInt8Linear, convert

try:
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError as error:
    raise ImportError(MISSING_KERNELS) from error

__all__ = ["DecodeInt8Linear", "dp4a_gemv"]


@triton.jit
def _pack_single_input(source, packed, scale, WIDTH: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.arange(0, TILE)
    values = tl.load(source + offsets, offsets < WIDTH, other=0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-5).to(tl.float16)
    s = tl.div_rn(s.to(tl.float32), 127.0).to(tl.float16).to(tl.float32)
    coordinates = tl.div_rn(values, s).to(tl.float16).to(tl.float32)
    q = tl.clamp(libdevice.rint(coordinates), -127.0, 127.0).to(tl.int8)
    tl.store(packed + offsets, q, offsets < WIDTH)
    tl.store(scale, s)


_VECTOR_PLANS = [
    triton.Config({"BN": 4}, num_warps=4),
    triton.Config({"BN": 8}, num_warps=4),
    triton.Config({"BN": 16}, num_warps=4),
    triton.Config({"BN": 16}, num_warps=8),
    triton.Config({"BN": 32}, num_warps=8),
]


@triton.autotune(configs=_VECTOR_PLANS, key=["N", "K4", "GROUP_WIDTH"])
@triton.jit
def _signed_dp4a_gemv(
    activation,
    weight,
    sx,
    sw,
    bias,
    output,
    N: tl.constexpr,
    K4: tl.constexpr,
    GRID_K: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, GRID_K)
    activation4 = activation.to(tl.pointer_type(tl.int32))
    weight4 = weight.to(tl.pointer_type(tl.int32))
    a = tl.load(activation4 + k, k < K4, other=0)
    w = tl.load(
        weight4 + cols[:, None] * K4 + k[None, :],
        (cols[:, None] < N) & (k[None, :] < K4),
        other=0,
    )
    dots = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;",
        constraints="=r,r,r",
        args=[a[None, :], w],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    accum = tl.sum(dots, axis=1)
    step_x = tl.load(sx).to(tl.float32)
    step_w = tl.load(sw + cols // GROUP_WIDTH, cols < N, other=0).to(tl.float32)
    result = accum.to(tl.float32) * (step_x * step_w)
    if HAS_BIAS:
        result = result + tl.load(bias + cols, cols < N, other=0).to(tl.float32)
    tl.store(output + cols, result, cols < N)


def dp4a_gemv(
    activation: torch.Tensor,
    weight: torch.Tensor,
    weight_steps: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, Any]:
    """Project one FP16 activation row with a packed signed INT8 weight.

    ``weight`` has shape ``(columns, width)`` with ``width`` divisible by four, and
    ``weight_steps`` holds one FP16 step per group of ``columns // len(weight_steps)`` columns.
    Returns the FP16 output of shape ``(1, columns)`` and the compiled GEMV kernel, whose PTX
    shows the dp4a instructions.
    """
    columns, width = weight.shape
    if activation.numel() != width or width % 4:
        raise ValueError("Signed DP4A needs one complete row and a width divisible by four")
    packed = torch.empty((width,), dtype=torch.int8, device=activation.device)
    step = torch.empty((), dtype=torch.float16, device=activation.device)
    output = torch.empty((1, columns), dtype=torch.float16, device=activation.device)
    _pack_single_input[(1,)](activation, packed, step, width, triton.next_power_of_2(width))

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (triton.cdiv(columns, meta["BN"]),)

    kernel = _signed_dp4a_gemv[grid](
        packed,
        weight,
        step,
        weight_steps,
        bias if bias is not None else weight_steps,
        output,
        columns,
        width // 4,
        triton.next_power_of_2(width // 4),
        columns // weight_steps.numel(),
        bias is not None,
        enable_fp_fusion=False,
    )
    return output, kernel


class DecodeInt8Linear(FusedInt8Linear):
    """Fused INT8 projection that sends a single activation row through the DP4A GEMV."""

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        width = values.shape[-1]
        if values.numel() != width:
            return super().forward(values)
        result, _ = dp4a_gemv(values.contiguous(), self.packed_weight, self.weight_steps, self.bias)
        out_features = self.packed_weight.size(0) // self.groups
        if self.quantize_output:
            result, _ = convert(result, 1, out_features, groups=self.groups, dequantize=True)
        if self.groups == 1:
            return result.reshape(*values.shape[:-1], out_features)
        return tuple(slot.reshape(*values.shape[:-1], out_features) for slot in result.unbind(0))
