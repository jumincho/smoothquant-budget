"""Signed Tensor Core dot products with fused INT32 accumulation rescaling.

:func:`matmul_rescale` multiplies padded INT8 activation rows by a packed INT8 weight with
``tl.dot`` into an INT32 accumulator (signed ``mma.sync ... s32.s8.s8.s32`` on Ampere and newer)
and rescales, adds the bias and stores FP16 in the same kernel, so the INT32 matrix never goes
to memory. :class:`EpilogueInt8Linear` runs it after :func:`~sqbudget.int8.fused.convert`.

:class:`RequestInt8Linear` and :class:`InlineRequestInt8Linear` serve a whole generation
request: prompt rows go through this kernel and single decode rows through the DP4A GEMV of
:mod:`sqbudget.int8.gemv` or :mod:`sqbudget.int8.gemv_inline`. :func:`install_request_path`
installs them in an OPT decoder prepared by :func:`~sqbudget.int8.fused.fuse_linears`.

Needs triton and a CUDA GPU (``pip install 'sqbudget[int8]'``).
"""

import re
from typing import Any, Literal

from . import MISSING_KERNELS
from .fused import FusedInt8Linear, JointQuery, convert
from .gemv import DecodeInt8Linear
from .gemv_inline import InlineDecodeInt8Linear, _relu, fuse_inline_relu

try:
    import torch
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    raise ImportError(MISSING_KERNELS) from error

__all__ = [
    "EpilogueInt8Linear",
    "InlineRequestInt8Linear",
    "RequestInt8Linear",
    "install_request_path",
    "matmul_rescale",
    "signed_mma_instructions",
]


_CONFIGS = [
    triton.Config({"BM": 32, "BN": 64, "BK": 32}, num_warps=4, num_stages=4),
    triton.Config({"BM": 32, "BN": 128, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 64, "BN": 128, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 64, "BN": 128, "BK": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=4),
]


@triton.autotune(configs=_CONFIGS, key=["M", "N", "K", "GROUP_WIDTH"])
@triton.jit
def _signed_int8_dot_rescale(
    activation,
    weight,
    input_step,
    weight_steps,
    bias,
    output,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for offset in range(tl.cdiv(K, BK)):
        axis = offset * BK + k
        packed_x = tl.load(
            activation + rows[:, None] * K + axis[None, :],
            (rows[:, None] < M) & (axis[None, :] < K),
            other=0,
        )
        packed_w = tl.load(
            weight + columns[:, None] * K + axis[None, :],
            (columns[:, None] < N) & (axis[None, :] < K),
            other=0,
        )
        acc = tl.dot(packed_x, tl.trans(packed_w), acc, out_dtype=tl.int32)
    s_x = tl.load(input_step).to(tl.float32)
    s_w = tl.load(weight_steps + columns // GROUP_WIDTH, columns < N, other=0).to(tl.float32)
    value = acc.to(tl.float32) * (s_x * s_w[None, :])
    if HAS_BIAS:
        y_bias = tl.load(bias + columns, columns < N, other=0).to(tl.float32)
        value = value + y_bias[None, :]
    tl.store(
        output + rows[:, None] * N + columns[None, :],
        value,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def matmul_rescale(
    packed: torch.Tensor,
    packed_weight: torch.Tensor,
    act_step: torch.Tensor,
    weight_steps: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
) -> tuple[torch.Tensor, Any]:
    """Multiply INT8 rows by a packed INT8 weight on Tensor Cores and rescale to FP16.

    ``packed`` holds at least ``rows`` INT8 rows (padding rows are ignored), ``packed_weight``
    has shape ``(columns, width)`` and ``weight_steps`` one FP16 step per column group. Returns
    the FP16 output of shape ``(rows, columns)`` and the compiled kernel.
    """
    columns, width = packed_weight.shape
    output = torch.empty((rows, columns), dtype=torch.float16, device=packed.device)

    def grid(meta: dict[str, Any]) -> tuple[int, int]:
        return triton.cdiv(rows, meta["BM"]), triton.cdiv(columns, meta["BN"])

    kernel = _signed_int8_dot_rescale[grid](
        packed,
        packed_weight,
        act_step,
        weight_steps,
        bias if bias is not None else weight_steps,
        output,
        rows,
        columns,
        width,
        columns // weight_steps.numel(),
        bias is not None,
        enable_fp_fusion=False,
    )
    return output, kernel


def signed_mma_instructions(kernel: Any) -> list[str]:
    """Distinct signed INT8 ``mma.sync`` instructions in a compiled kernel's PTX."""
    if kernel is None:
        raise RuntimeError("Expected a compiled Triton kernel")
    ptx = kernel.asm["ptx"]
    return sorted(set(re.findall(r"mma\.sync\.aligned\.[^\s;]*\.s32\.s8\.s8\.s32", ptx)))


def _epilogue_forward(
    module: FusedInt8Linear, values: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Forward pass of a fused projection through the Tensor Core epilogue kernel."""
    x = values.reshape(-1, values.shape[-1]).contiguous()
    rows, width = x.shape
    packed, step = convert(x, rows, width)
    result, _ = matmul_rescale(
        packed[0], module.packed_weight, step, module.weight_steps, module.bias, rows
    )
    if module.quantize_output:
        output_width = module.packed_weight.size(0) // module.groups
        result, _ = convert(result, rows, output_width, groups=module.groups, dequantize=True)
    if module.groups == 1:
        return result.reshape(*values.shape[:-1], module.packed_weight.size(0))
    return tuple(value.reshape(*values.shape[:-1], -1) for value in result.unbind(0))


class EpilogueInt8Linear(FusedInt8Linear):
    """Fused INT8 projection whose GEMM, rescale and bias run in one Tensor Core kernel."""

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return _epilogue_forward(self, values)


class RequestInt8Linear(DecodeInt8Linear):
    """Request projection: Tensor Core epilogue for prompt rows, two-launch DP4A for one row."""

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if values.numel() == values.shape[-1]:
            return super().forward(values)
        return _epilogue_forward(self, values)


class InlineRequestInt8Linear(InlineDecodeInt8Linear):
    """Request projection: Tensor Core epilogue for prompt rows, inline DP4A for one row.

    With ``fused_relu`` the prompt rows get ReLU after the projection, as in the decode kernel.
    """

    def forward(self, values: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if values.numel() == values.shape[-1]:
            return super().forward(values)
        result = _epilogue_forward(self, values)
        return _relu(result) if self.fused_relu else result


def install_request_path(model: Any, *, decode: Literal["separate", "inline"] = "separate") -> None:
    """Install the request projections in an OPT decoder that already has joint QKV.

    ``decode="separate"`` quantizes the decode row in its own launch before the DP4A GEMV.
    ``decode="inline"`` quantizes it inside the GEMV and also moves FC1's ReLU into FC1.
    """
    if decode not in ("separate", "inline"):
        raise ValueError(f"Unknown decode implementation {decode!r}")
    cls = RequestInt8Linear if decode == "separate" else InlineRequestInt8Linear
    for layer in model.model.decoder.layers:
        attention = layer.self_attn
        if not isinstance(attention.q_proj, JointQuery):
            raise TypeError("Fused requests require joint packed QKV")
        for owner, attr in (
            (attention.q_proj, "projection"),
            (attention, "out_proj"),
            (layer, "fc1"),
            (layer, "fc2"),
        ):
            setattr(owner, attr, cls.from_fused(getattr(owner, attr)))
    if decode == "inline":
        fuse_inline_relu(model)
