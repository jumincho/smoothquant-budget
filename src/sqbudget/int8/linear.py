"""Baseline signed INT8 linear for OPT and the SmoothQuant fold that installs it.

:class:`Int8Linear` stores symmetric per-tensor INT8 weights and quantizes its input with one
dynamic absmax step per call, multiplies with ``torch._int_mm`` (signed INT8 operands, INT32
accumulation) and rescales in FP32 before returning FP16. Q, K and V also quantize and
dequantize their FP16 output, as SmoothQuant's W8A8 setting does.

:class:`OPTSmoothing` reads the SmoothQuant groups of a pre-LayerNorm OPT decoder (each
LayerNorm with the projections that read it), records per-channel activation maxima on
calibration windows, and :func:`replace_linears` folds the smoothing scales into the model in
place and swaps every decoder projection for an :class:`Int8Linear`. This module needs torch
only.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from . import MISSING_KERNELS

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ModuleNotFoundError as error:
    raise ImportError(MISSING_KERNELS) from error

__all__ = [
    "Calibration",
    "Int8Linear",
    "OPTSmoothing",
    "SmoothingGroup",
    "qdq",
    "replace_linears",
]


def qdq(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Quantize and dequantize ``x`` on one symmetric absmax grid for the whole tensor.

    Division and rounding happen in the tensor's own dtype, the same rounding as SmoothQuant's
    fake quantizer, so FP16 inputs round their ratios to FP16 before rounding to integers.
    """
    qmax = (1 << (bits - 1)) - 1
    step = x.abs().amax().clamp_min(1e-5).div(qmax)
    return (x / step).round_().mul_(step)


class Int8Linear(nn.Module):
    """Signed INT8 projection on ``torch._int_mm`` with dynamic per-tensor input quantization.

    The weight is quantized once with one absmax step. Each call quantizes the flattened input
    with one absmax step, pads the rows to the shape ``torch._int_mm`` accepts, accumulates in
    INT32, rescales in FP32, adds the bias and casts back to the input dtype. With
    ``quantize_output`` the FP16 result is also quantized and dequantized per tensor.
    """

    packed_weight: torch.Tensor
    weight_step: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, original: nn.Linear, quantize_output: bool) -> None:
        super().__init__()
        weight = original.weight.detach()
        step = weight.abs().amax().clamp_min(1e-5).div(127)
        self.register_buffer(
            "packed_weight", (weight / step).round().clamp(-127, 127).to(torch.int8)
        )
        self.register_buffer("weight_step", step)
        self.register_buffer("bias", None if original.bias is None else original.bias.detach())
        self.quantize_output = quantize_output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (*x.shape[:-1], self.packed_weight.shape[0])
        x = x.reshape(-1, x.shape[-1])
        rows = x.shape[0]
        activation_step = x.abs().amax().clamp_min(1e-5).div(127)
        activation = (x / activation_step).round().clamp(-127, 127).to(torch.int8)
        padded = max(32, (rows + 7) // 8 * 8)
        if padded > rows:
            activation = functional.pad(activation, (0, 0, 0, padded - rows))
        integer_output = torch._int_mm(activation, self.packed_weight.T)[:rows]
        y = integer_output.float().mul_(activation_step.float() * self.weight_step.float())
        if self.bias is not None:
            y.add_(self.bias)
        y = y.to(x.dtype).reshape(shape)
        return qdq(y, 8) if self.quantize_output else y


@dataclass(frozen=True)
class SmoothingGroup:
    """One LayerNorm and the projections that read its output."""

    id: str
    norm: nn.LayerNorm
    linears: tuple[nn.Linear, ...]
    qkv: bool
    weight_absmax: torch.Tensor


@dataclass(frozen=True)
class Calibration:
    """Per-channel activation maxima at every smoothing group's LayerNorm output."""

    activation_absmax: dict[str, torch.Tensor]
    seconds: float
    weight_stats_seconds: float
    activation_seconds: float


class OPTSmoothing:
    """SmoothQuant groups of a pre-LayerNorm OPT decoder, read from its pristine weights.

    Each decoder layer has two groups: ``layers.{i}.qkv`` (the attention LayerNorm with the Q,
    K and V projections) and ``layers.{i}.fc1`` (the final LayerNorm with FC1). The output
    projection and FC2 are quantized without smoothing. Building the object records each
    group's per-input-channel weight maxima, and the time it took.
    """

    def __init__(self, model: Any) -> None:
        config = model.config
        if config.model_type != "opt" or not config.do_layer_norm_before:
            raise ValueError("Expected a pre-LayerNorm OPT causal LM")
        self.model = model
        parameter = next(model.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self.groups: dict[str, SmoothingGroup] = {}
        self._linear_targets: dict[str, tuple[nn.Module, str, str | None]] = {}
        self._sync()
        started = time.perf_counter()
        for index, layer in enumerate(model.model.decoder.layers):
            prefix = f"layers.{index}"
            attention = layer.self_attn
            self._add_group(
                f"{prefix}.qkv",
                layer,
                "self_attn_layer_norm",
                ((attention, "q_proj"), (attention, "k_proj"), (attention, "v_proj")),
                True,
            )
            self._add_group(f"{prefix}.fc1", layer, "final_layer_norm", ((layer, "fc1"),), False)
            self._linear_targets[f"{prefix}.self_attn.out_proj"] = (attention, "out_proj", None)
            self._linear_targets[f"{prefix}.fc2"] = (layer, "fc2", None)
        self._sync()
        self.weight_stats_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def _add_group(
        self,
        name: str,
        norm_parent: nn.Module,
        norm_attr: str,
        targets: tuple[tuple[nn.Module, str], ...],
        qkv: bool,
    ) -> None:
        norm = getattr(norm_parent, norm_attr)
        linears = tuple(getattr(owner, attr) for owner, attr in targets)
        if not isinstance(norm, nn.LayerNorm) or norm.bias is None:
            raise TypeError(f"Incompatible norm in {name}")
        for linear in linears:
            if not isinstance(linear, nn.Linear) or linear.in_features != norm.weight.numel():
                raise TypeError(f"Incompatible projection in {name}")
        maxima = torch.stack([linear.weight.abs().amax(dim=0) for linear in linears])
        self.groups[name] = SmoothingGroup(name, norm, linears, qkv, maxima.amax(dim=0))
        base = name.rsplit(".", 1)[0]
        for owner, attr in targets:
            full_name = f"{base}.self_attn.{attr}" if qkv else name
            self._linear_targets[full_name] = (owner, attr, name)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def calibrate(self, windows: Iterable[torch.Tensor]) -> Calibration:
        """Run the decoder on token windows and keep each group's per-channel input maxima.

        Each window is a 1-D tensor of token ids, run as one sequence without a cache. The
        reported seconds include the weight statistics gathered when the object was built.
        """
        self._sync()
        started = time.perf_counter()
        maxima: dict[str, torch.Tensor] = {}

        def capture(group_id: str) -> Callable[[nn.Module, Any, torch.Tensor], None]:
            def hook(_module: nn.Module, _inputs: Any, y: torch.Tensor) -> None:
                sample = y.detach().reshape(-1, y.shape[-1])
                channel_absmax = sample.abs().amax(dim=0)
                if group_id in maxima:
                    maxima[group_id] = torch.maximum(maxima[group_id], channel_absmax)
                else:
                    maxima[group_id] = channel_absmax

            return hook

        handles = [
            group.norm.register_forward_hook(capture(group_id))
            for group_id, group in self.groups.items()
        ]
        count = 0
        try:
            for window in windows:
                ids = window.to(self.device).reshape(1, -1)
                self.model.model.decoder(input_ids=ids, attention_mask=None, use_cache=False)
                count += 1
        finally:
            for handle in handles:
                handle.remove()
        if not count:
            raise ValueError("Calibration needs at least one window")
        self._sync()
        activation_seconds = time.perf_counter() - started
        return Calibration(
            activation_absmax=maxima,
            seconds=activation_seconds + self.weight_stats_seconds,
            weight_stats_seconds=self.weight_stats_seconds,
            activation_seconds=activation_seconds,
        )

    def scale_for(
        self, group_id: str, alpha: float, activation_absmax: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """SmoothQuant scale ``a**alpha / w**(1 - alpha)``, computed in the model dtype."""
        group = self.groups[group_id]
        a = activation_absmax[group_id].to(self.device, dtype=self.dtype)
        b = group.weight_absmax.clamp_min(1e-5)
        return (a.pow(alpha) / b.pow(1 - alpha)).clamp_min(1e-5)

    def coverage(self) -> dict[str, Any]:
        """Names of the decoder projections that become INT8 and of those left in FP16."""
        root = "model.decoder."
        quantized = [root + name for name in self._linear_targets]
        quantized_outputs = [
            root + name
            for name, (_, _, group_id) in self._linear_targets.items()
            if group_id is not None and self.groups[group_id].qkv
        ]
        rows = dict(self.model.named_modules())
        return {
            "quantized_linear_names": quantized,
            "quantized_linear_count": len(quantized),
            "quantized_output_names": quantized_outputs,
            "quantized_output_count": len(quantized_outputs),
            "smoothing_group_count": len(self.groups),
            "unchanged_fp_linears": [
                name
                for name, module in rows.items()
                if isinstance(module, nn.Linear) and name not in quantized
            ],
        }


@torch.inference_mode()
def replace_linears(
    smoothing: OPTSmoothing,
    activation_absmax: dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Fold SmoothQuant scales into the model and swap its decoder projections for INT8.

    The fold divides each LayerNorm's weight and bias by the group's scale and multiplies the
    projection weights by it, in place, once, from the pristine model. Every projection listed
    by :meth:`OPTSmoothing.coverage` is then replaced by an :class:`Int8Linear` (Q, K and V
    with output quantization), and the smoothing groups are cleared so the original FP16
    projection weights can be freed. Returns the coverage record with weight byte counts.
    """
    names = smoothing.coverage()
    for name, group in smoothing.groups.items():
        s = smoothing.scale_for(name, alpha, activation_absmax)
        group.norm.weight.div_(s)
        group.norm.bias.div_(s)
        for linear in group.linears:
            linear.weight.mul_(s)
    qkv = set(names["quantized_output_names"])
    packed_bytes = 0
    projection_fp_bytes = 0
    for name in names["quantized_linear_names"]:
        parent_name, _, attribute = name.rpartition(".")
        parent = smoothing.model.get_submodule(parent_name)
        original = getattr(parent, attribute)
        deployment = Int8Linear(original, name in qkv)
        packed_bytes += deployment.packed_weight.numel() * deployment.packed_weight.element_size()
        projection_fp_bytes += original.weight.numel() * original.weight.element_size()
        setattr(parent, attribute, deployment)
    smoothing.groups.clear()
    return {
        **names,
        "packed_projection_weight_bytes": packed_bytes,
        "fp16_projection_weight_bytes": projection_fp_bytes,
        "packed_projection_dtype": str(torch.int8),
        "replaced_linears_checked": len(names["quantized_linear_names"]),
    }
