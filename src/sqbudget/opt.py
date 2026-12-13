"""SmoothQuant with channel shifting and mixed granularity for OPT decoders.

:class:`OPTQuantizer` wraps a pre-LayerNorm OPT causal language model without changing it.
:meth:`OPTQuantizer.calibrate` records each smoothing group's per-channel input range, and
:meth:`OPTQuantizer.apply` swaps in folded LayerNorms and quantized projections for as long as
a ``with`` block lasts, then restores the original modules.

For a group with setting ``(alpha, shift)`` and a channel whose calibrated input range is
``[lo, hi]``, the fold removes the centre ``c = shift * (lo + hi) / 2`` and divides by

    s = max(|lo - c|, |hi - c|) ** alpha / max|W| ** (1 - alpha)

where ``max|W|`` is the largest weight magnitude in that input channel over the group's
projections. With ``shift = 0`` this is SmoothQuant's scale. The LayerNorm absorbs ``1 / s`` and
the centre, the projections absorb ``s`` and correct their bias, and the unquantized model
computes the same function as before.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, TypedDict

import torch
from torch import nn
from torch.nn import functional as F

from .budget import ROLES, Geometry, group_name
from .data import Window
from .methods import GroupSetting, Recipe
from .quant import (
    COARSE,
    FINE,
    FoldedLayerNorm,
    FoldedLinear,
    QuantizedLinear,
    corrected_bias,
)


@dataclass(frozen=True)
class Calibration:
    """Per-channel minimum and maximum of each smoothing group's input."""

    low: dict[str, torch.Tensor]
    high: dict[str, torch.Tensor]
    windows: int

    def absmax(self, name: str) -> torch.Tensor:
        """Per-channel absolute maximum of a group's input."""
        return torch.maximum(self.low[name].abs(), self.high[name].abs())


class WindowLoss(TypedDict):
    id: str
    nll_sum: float
    valid_target_count: int
    mean_nll: float


@dataclass(frozen=True)
class _Group:
    norm_owner: nn.Module
    norm_attr: str
    projections: tuple[tuple[nn.Module, str], ...]
    qkv: bool
    weight_absmax: torch.Tensor = field(repr=False)

    @property
    def norm(self) -> nn.LayerNorm:
        norm = getattr(self.norm_owner, self.norm_attr)
        assert isinstance(norm, nn.LayerNorm)
        return norm


class OPTQuantizer:
    """Simulated W8A8 quantization of an OPT model with SmoothQuant folding.

    ``window_length`` is the length of every scored window: a per-tensor activation step covers
    one window. Q, K and V outputs are quantized too unless ``quantize_qkv_output`` is False.
    """

    def __init__(
        self, model: nn.Module, window_length: int = 512, quantize_qkv_output: bool = True
    ) -> None:
        config = getattr(model, "config", None)
        is_opt = getattr(config, "model_type", None) == "opt"
        if not is_opt or not getattr(config, "do_layer_norm_before", False):
            raise ValueError("expected a pre-LayerNorm OPT causal language model")
        self.model = model
        self.window_length = window_length
        self.quantize_qkv_output = quantize_qkv_output
        wrapped: Any = model
        self.decoder: Any = wrapped.model.decoder
        parameter = next(model.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self.groups: dict[str, _Group] = {}
        self._standalone: list[list[tuple[nn.Module, str]]] = []
        self._active = False
        with torch.inference_mode():
            for index, layer in enumerate(self.decoder.layers):
                attention = layer.self_attn
                q, k, v = ((attention, attr) for attr in ("q_proj", "k_proj", "v_proj"))
                self._add(group_name(index, "qkv"), layer, "self_attn_layer_norm", (q, k, v), True)
                self._add(
                    group_name(index, "fc1"), layer, "final_layer_norm", ((layer, "fc1"),), False
                )
                self._standalone.append([(attention, "out_proj"), (layer, "fc2")])

    def _add(
        self,
        name: str,
        owner: nn.Module,
        attr: str,
        projections: tuple[tuple[nn.Module, str], ...],
        qkv: bool,
    ) -> None:
        norm = getattr(owner, attr)
        linears = [getattr(o, a) for o, a in projections]
        if not isinstance(norm, nn.LayerNorm) or norm.bias is None:
            raise TypeError(f"{name} has no LayerNorm with a bias")
        if any(
            not isinstance(lin, nn.Linear) or lin.in_features != norm.weight.numel()
            for lin in linears
        ):
            raise TypeError(f"{name} has a projection that does not read the LayerNorm output")
        absmax = torch.stack([lin.weight.abs().amax(dim=0) for lin in linears]).amax(dim=0)
        self.groups[name] = _Group(owner, attr, projections, qkv, absmax)

    @property
    def geometry(self) -> Geometry:
        """Layers and widths of the wrapped model, for scale accounting."""
        config: Any = self.model.config
        return Geometry(
            config.num_hidden_layers,
            config.hidden_size,
            config.ffn_dim,
            self.window_length,
            self.quantize_qkv_output,
        )

    def _ids(self, windows: Sequence[Window]) -> torch.Tensor:
        if any(len(w.tokens) != self.window_length for w in windows):
            raise ValueError(f"every window must hold {self.window_length} tokens")
        return torch.tensor([w.tokens for w in windows], dtype=torch.long, device=self.device)

    # Calibration -----------------------------------------------------------------------------

    @torch.inference_mode()
    def calibrate(self, windows: Sequence[Window]) -> Calibration:
        """Record the per-channel input range of every smoothing group, one window at a time."""
        if self._active or not windows:
            raise RuntimeError("calibrate needs the pristine model and at least one window")
        low: dict[str, torch.Tensor] = {}
        high: dict[str, torch.Tensor] = {}

        def hook(name: str) -> Any:
            def record(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
                values = output.reshape(-1, output.shape[-1])
                lo, hi = values.amin(dim=0), values.amax(dim=0)
                if name in low:
                    lo, hi = torch.minimum(lo, low[name]), torch.maximum(hi, high[name])
                low[name], high[name] = lo, hi

            return record

        handles = [g.norm.register_forward_hook(hook(n)) for n, g in self.groups.items()]
        try:
            for window in windows:
                self.decoder(input_ids=self._ids([window]), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return Calibration(low, high, len(windows))

    def scale(
        self, name: str, setting: GroupSetting, calibration: Calibration
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return the removed centre (None without shift) and the smoothing scale of a group."""
        weight = self.groups[name].weight_absmax.clamp_min(1e-5)
        if not setting.shift:
            magnitude = calibration.absmax(name).to(self.device, self.dtype)
            center = None
        else:
            lo = calibration.low[name].to(self.device).float()
            hi = calibration.high[name].to(self.device).float()
            center = ((lo + hi) * (setting.shift / 2)).to(self.dtype)
            c = center.float()
            magnitude = torch.maximum((lo - c).abs(), (hi - c).abs()).to(self.dtype)
        scale = (magnitude.pow(setting.alpha) / weight.pow(1 - setting.alpha)).clamp_min(1e-5)
        return center, scale

    # Variants --------------------------------------------------------------------------------

    @contextmanager
    def layer_variant(
        self,
        index: int,
        recipe: Recipe,
        calibration: Calibration | None = None,
        quantize: bool = True,
    ) -> Iterator[None]:
        """Fold and quantize one decoder layer inside a ``with`` block."""
        if recipe and calibration is None:
            raise ValueError("smoothing needs a calibration")
        saved: list[tuple[nn.Module, str, nn.Module]] = []

        def install(owner: nn.Module, attr: str, module: nn.Module) -> None:
            saved.append((owner, attr, getattr(owner, attr)))
            setattr(owner, attr, module)

        try:
            with torch.inference_mode():
                for role in ROLES:
                    name = group_name(index, role)
                    group = self.groups[name]
                    setting = recipe.get(name)
                    center = scale = None
                    if setting is not None:
                        assert calibration is not None
                        center, scale = self.scale(name, setting, calibration)
                        install(
                            group.norm_owner,
                            group.norm_attr,
                            FoldedLayerNorm(group.norm, scale, center),
                        )
                    elif not quantize:
                        continue
                    fine = setting is not None and setting.fine
                    for owner, attr in group.projections:
                        linear: nn.Linear = getattr(owner, attr)
                        weight = linear.weight if scale is None else linear.weight * scale
                        bias = linear.bias if center is None else corrected_bias(linear, center)
                        if quantize:
                            output = group.qkv and self.quantize_qkv_output
                            granularity = FINE if fine else COARSE
                            install(
                                owner,
                                attr,
                                QuantizedLinear(
                                    weight, bias, granularity, self.window_length, output
                                ),
                            )
                        else:
                            install(owner, attr, FoldedLinear(weight, bias))
                if quantize:
                    for owner, attr in self._standalone[index]:
                        linear = getattr(owner, attr)
                        install(
                            owner,
                            attr,
                            QuantizedLinear(linear.weight, linear.bias, COARSE, self.window_length),
                        )
            yield
        finally:
            for owner, attr, module in reversed(saved):
                setattr(owner, attr, module)

    @contextmanager
    def apply(
        self, recipe: Recipe, calibration: Calibration | None = None, quantize: bool = True
    ) -> Iterator[None]:
        """Fold and quantize the whole decoder inside a ``with`` block."""
        if self._active:
            raise RuntimeError("variants cannot be nested")
        if recipe and set(recipe) != set(self.groups):
            raise ValueError("a recipe must cover every smoothing group")
        self._active = True
        try:
            with ExitStack() as stack:
                for index in range(len(self.decoder.layers)):
                    stack.enter_context(self.layer_variant(index, recipe, calibration, quantize))
                yield
        finally:
            self._active = False

    # Evaluation ------------------------------------------------------------------------------

    @torch.inference_mode()
    def evaluate(self, windows: Sequence[Window], chunk: int = 128) -> list[WindowLoss]:
        """Score each window with teacher forcing and return its summed negative log-likelihood."""
        losses: list[WindowLoss] = []
        for window in windows:
            ids = self._ids([window])
            logits = self.model(input_ids=ids, use_cache=False).logits[0]
            targets = ids[0, 1:]
            total = torch.zeros((), device=self.device, dtype=torch.float64)
            for start in range(0, targets.numel(), chunk):
                end = min(start + chunk, targets.numel())
                total += F.cross_entropy(
                    logits[start:end].float(), targets[start:end], reduction="sum"
                )
            nll = float(total)
            if not math.isfinite(nll):
                raise FloatingPointError(f"non-finite loss on window {window.id}")
            count = targets.numel()
            losses.append(
                {
                    "id": window.id,
                    "nll_sum": nll,
                    "valid_target_count": count,
                    "mean_nll": nll / count,
                }
            )
        return losses

    @torch.inference_mode()
    def check_fold(
        self, window: Window, calibration: Calibration, setting: GroupSetting
    ) -> dict[str, float]:
        """Compare the logits of the folded but unquantized model with the original logits.

        The fold is an exact rewrite in real arithmetic, so the relative difference should stay
        at the level of the model's floating-point rounding.
        """
        ids = self._ids([window])
        original = self.model(input_ids=ids, use_cache=False).logits.float()
        recipe = dict.fromkeys(self.groups, setting)
        with self.apply(recipe, calibration, quantize=False):
            folded = self.model(input_ids=ids, use_cache=False).logits.float()
        restored = self.model(input_ids=ids, use_cache=False).logits.float()
        difference = original - folded
        return {
            "relative_l2": float(difference.norm() / original.norm()),
            "max_abs": float(difference.abs().amax()),
            "top1_agreement": float((original.argmax(-1) == folded.argmax(-1)).float().mean()),
            "restored_exactly": float(torch.equal(original, restored)),
        }


def summarize_losses(losses: Sequence[WindowLoss]) -> dict[str, float | int]:
    """Total loss, target count, mean loss and perplexity of a list of windows."""
    count = sum(row["valid_target_count"] for row in losses)
    if not count:
        raise ValueError("no targets")
    nll = math.fsum(row["nll_sum"] for row in losses)
    return {
        "nll_sum": nll,
        "valid_target_count": count,
        "mean_nll": nll / count,
        "ppl": math.exp(nll / count),
    }
