"""Real signed INT8 inference for OPT on NVIDIA GPUs.

The subpackage holds a baseline signed INT8 linear built on ``torch._int_mm``, the SmoothQuant
fold that installs it in an OPT decoder, and Triton kernels that make the same arithmetic faster:
fused activation quantization and rescaling, a signed Tensor Core GEMM with the rescale in its
epilogue for prompt rows, and signed DP4A matrix-vector kernels for single-token decoding.

Activations use one dynamic absmax step per activation matrix (per joint QKV group for the
quantized Q, K and V outputs), so a single decode row is quantized per token. Weights use one
step per tensor.

Importing this package is cheap and works without torch or triton. The kernels need the
``int8`` extra and a CUDA GPU with compute capability 8.0 or newer, which :func:`available`
checks. The other names in ``__all__`` are imported from their modules on first use, and an
ImportError with :data:`MISSING_KERNELS` explains a missing install.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Message of the ImportError raised when torch or triton is missing.
MISSING_KERNELS = "sqbudget.int8 needs triton and a CUDA GPU: pip install 'sqbudget[int8]'"

_EXPORTS = {
    "Calibration": "linear",
    "Int8Linear": "linear",
    "OPTSmoothing": "linear",
    "SmoothingGroup": "linear",
    "qdq": "linear",
    "replace_linears": "linear",
    "FusedInt8Linear": "fused",
    "JointFollower": "fused",
    "JointQuery": "fused",
    "convert": "fused",
    "fuse_linears": "fused",
    "rescale": "fused",
    "DecodeInt8Linear": "gemv",
    "dp4a_gemv": "gemv",
    "InlineDecodeInt8Linear": "gemv_inline",
    "fuse_inline_relu": "gemv_inline",
    "inline_dp4a_gemv": "gemv_inline",
    "qdq_output": "gemv_inline",
    "EpilogueInt8Linear": "epilogue",
    "InlineRequestInt8Linear": "epilogue",
    "RequestInt8Linear": "epilogue",
    "install_request_path": "epilogue",
    "matmul_rescale": "epilogue",
    "signed_mma_instructions": "epilogue",
}

__all__ = [
    "MISSING_KERNELS",
    "Calibration",
    "DecodeInt8Linear",
    "EpilogueInt8Linear",
    "FusedInt8Linear",
    "InlineDecodeInt8Linear",
    "InlineRequestInt8Linear",
    "Int8Linear",
    "JointFollower",
    "JointQuery",
    "OPTSmoothing",
    "RequestInt8Linear",
    "SmoothingGroup",
    "available",
    "convert",
    "dp4a_gemv",
    "fuse_inline_relu",
    "fuse_linears",
    "inline_dp4a_gemv",
    "install_request_path",
    "matmul_rescale",
    "qdq",
    "qdq_output",
    "replace_linears",
    "rescale",
    "signed_mma_instructions",
]

if TYPE_CHECKING:
    from .epilogue import (
        EpilogueInt8Linear,
        InlineRequestInt8Linear,
        RequestInt8Linear,
        install_request_path,
        matmul_rescale,
        signed_mma_instructions,
    )
    from .fused import (
        FusedInt8Linear,
        JointFollower,
        JointQuery,
        convert,
        fuse_linears,
        rescale,
    )
    from .gemv import DecodeInt8Linear, dp4a_gemv
    from .gemv_inline import (
        InlineDecodeInt8Linear,
        fuse_inline_relu,
        inline_dp4a_gemv,
        qdq_output,
    )
    from .linear import (
        Calibration,
        Int8Linear,
        OPTSmoothing,
        SmoothingGroup,
        qdq,
        replace_linears,
    )


def available() -> bool:
    """Return True when torch sees a CUDA GPU and triton imports."""
    try:
        import torch
        import triton  # noqa: F401
    except Exception:  # A missing or broken install both mean the kernels cannot run.
        return False
    return bool(torch.cuda.is_available())


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
