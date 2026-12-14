"""Single-launch activation packing, signed DP4A, and FP16 projection rescaling.

:func:`inline_dp4a_gemv` quantizes the activation row inside the GEMV kernel instead of in a
separate launch: every program recomputes the row's absmax step, packs four INT8 lanes into
one 32-bit word with shifts, and runs the same signed ``dp4a.s32.s32`` dot product as
:mod:`sqbudget.int8.gemv`, with an optional ReLU in the epilogue. :func:`qdq_output` is the
matching single-row output QDQ, one program per group.

:class:`InlineDecodeInt8Linear` uses both for single-row inputs, and :func:`fuse_inline_relu`
moves OPT's FC1 ReLU into the FC1 projection.

Needs triton and a CUDA GPU (``pip install 'sqbudget[int8]'``).
"""

from typing import Any

from . import MISSING_KERNELS
from .gemv import DecodeInt8Linear

try:
    import torch
    import triton
    import triton.language as tl
    from torch import nn
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError as error:
    raise ImportError(MISSING_KERNELS) from error

__all__ = ["InlineDecodeInt8Linear", "fuse_inline_relu", "inline_dp4a_gemv", "qdq_output"]


@triton.jit
def _single_row_scale(values, WIDTH: tl.constexpr, TILE: tl.constexpr, group):
    index = tl.arange(0, TILE)
    x = tl.load(values + group * WIDTH + index, index < WIDTH, other=0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-5).to(tl.float16)
    s = tl.div_rn(s.to(tl.float32), 127.0).to(tl.float16).to(tl.float32)
    rounded = libdevice.rint(tl.div_rn(x, s).to(tl.float16).to(tl.float32))
    return rounded, s


@triton.jit
def _single_row_qdq(source, output, WIDTH: tl.constexpr, TILE: tl.constexpr):
    group = tl.program_id(0)
    index = tl.arange(0, TILE)
    q, scale = _single_row_scale(source, WIDTH, TILE, group)
    tl.store(output + group * WIDTH + index, q * scale, index < WIDTH)


_INLINE_PLANS = [
    triton.Config({"BN": 4}, num_warps=4),
    triton.Config({"BN": 8}, num_warps=4),
    triton.Config({"BN": 16}, num_warps=4),
    triton.Config({"BN": 16}, num_warps=8),
    triton.Config({"BN": 32}, num_warps=8),
]


@triton.autotune(configs=_INLINE_PLANS, key=["N", "K4", "GROUP_WIDTH"])
@triton.jit
def _signed_inline_dp4a(
    activation,
    weight,
    sw,
    bias,
    output,
    N: tl.constexpr,
    K4: tl.constexpr,
    GRID_K: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RELU: tl.constexpr,
    BN: tl.constexpr,
):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    q, sx = _single_row_scale(activation, K4 * 4, GRID_K * 4, 0)
    lanes = tl.reshape(tl.clamp(q, -127.0, 127.0).to(tl.int32), (GRID_K, 4))
    packed_a = tl.sum((lanes & 255) << (8 * tl.arange(0, 4)[None, :]), axis=1)
    k = tl.arange(0, GRID_K)
    weight4 = weight.to(tl.pointer_type(tl.int32))
    packed_w = tl.load(
        weight4 + cols[:, None] * K4 + k[None, :],
        (cols[:, None] < N) & (k[None, :] < K4),
        other=0,
    )
    result = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;",
        constraints="=r,r,r",
        args=[packed_a[None, :], packed_w],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    accum = tl.sum(result, axis=1)
    step_w = tl.load(sw + cols // GROUP_WIDTH, cols < N, other=0).to(tl.float32)
    value = accum.to(tl.float32) * (sx * step_w)
    if HAS_BIAS:
        value = value + tl.load(bias + cols, cols < N, other=0).to(tl.float32)
    if RELU:
        value = tl.maximum(value, 0.0)
    tl.store(output + cols, value, cols < N)


def inline_dp4a_gemv(
    activation: torch.Tensor,
    weight: torch.Tensor,
    steps: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    relu: bool = False,
) -> tuple[torch.Tensor, Any]:
    """Quantize one FP16 activation row and project it in a single DP4A launch.

    Same arguments and result as :func:`~sqbudget.int8.gemv.dp4a_gemv`, plus ``relu`` to apply
    ReLU to the FP32 result before it is stored as FP16.
    """
    columns, width = weight.shape
    if activation.numel() != width or width % 4:
        raise ValueError("Inline DP4A needs one complete row and a width divisible by four")
    output = torch.empty((1, columns), dtype=torch.float16, device=activation.device)

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (triton.cdiv(columns, meta["BN"]),)

    kernel = _signed_inline_dp4a[grid](
        activation,
        weight,
        steps,
        bias if bias is not None else steps,
        output,
        columns,
        width // 4,
        triton.next_power_of_2(width // 4),
        columns // steps.numel(),
        bias is not None,
        relu,
        enable_fp_fusion=False,
    )
    return output, kernel


def qdq_output(source: torch.Tensor, groups: int, features: int) -> torch.Tensor:
    """Quantize and dequantize a single-row output with one absmax step per group.

    ``source`` holds ``groups * features`` contiguous FP16 values. Returns shape
    ``(groups, 1, features)``, the same values as :func:`~sqbudget.int8.fused.convert` with
    ``dequantize=True`` on one row.
    """
    result = torch.empty((groups, 1, features), dtype=torch.float16, device=source.device)
    _single_row_qdq[(groups,)](source, result, features, triton.next_power_of_2(features))
    return result


def _relu(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """ReLU of a single-group projection output, the only kind that fuses its activation."""
    if not isinstance(output, torch.Tensor):
        raise TypeError("A fused ReLU needs a single-group projection")
    return output.relu()


class InlineDecodeInt8Linear(DecodeInt8Linear):
    """Decode projection that quantizes the activation row inside the DP4A kernel.

    ``fused_relu`` applies ReLU to the output, in the kernel for a single row and after the
    projection for prompt rows.
    """

    fused_relu = False

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        width = values.shape[-1]
        if values.numel() != width:
            output = super().forward(values)
            return _relu(output) if self.fused_relu else output
        result, _ = inline_dp4a_gemv(
            values.contiguous(),
            self.packed_weight,
            self.weight_steps,
            self.bias,
            relu=self.fused_relu,
        )
        output_width = self.packed_weight.size(0) // self.groups
        if self.quantize_output:
            result = qdq_output(result, self.groups, output_width)
        if self.groups == 1:
            return result.reshape(*values.shape[:-1], output_width)
        return tuple(slot.reshape(*values.shape[:-1], output_width) for slot in result.unbind(0))


def fuse_inline_relu(model: Any) -> None:
    """Move OPT's FC1 ReLU into the FC1 projection and replace the activation with identity.

    Every FC1 must already be an :class:`InlineDecodeInt8Linear`.
    """
    if model.config.activation_function != "relu":
        raise ValueError("ReLU fusion expects a model configured with ReLU")
    for layer in model.model.decoder.layers:
        if not isinstance(layer.fc1, InlineDecodeInt8Linear):
            raise TypeError("Expected inline INT8 FC1 before fusing ReLU")
        layer.fc1.fused_relu = True
        layer.activation_fn = nn.Identity()
