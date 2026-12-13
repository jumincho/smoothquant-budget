"""Rank smoothing groups by how much finer scales repair their decoder block.

For each decoder layer, the block is run on the same calibration windows three times: in full
precision (the target), quantized with the coarse recipe, and quantized with one of its two
groups made fine. The error of a quantized run is the squared distance of the block output from
the target, divided by the energy of the block's residual update, per window. A group's score is
how much making it fine lowers ``mean + tail_weight * tail`` of those errors (the tail is the
mean of the worst quarter of windows). Every layer reads the full-precision output of the layer
before it, so the scores of different layers do not depend on each other.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any

import torch

from .budget import ROLES, group_name
from .data import Window
from .methods import Recipe
from .opt import Calibration, OPTQuantizer
from .stats import summarize


class _StopForwardError(Exception):
    """Raised by the capture hook to skip the rest of the forward pass."""


def _layer_inputs(
    quantizer: OPTQuantizer, windows: Sequence[Window], batch_size: int
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Capture the hidden states and keyword arguments that reach the first decoder layer."""
    states: list[torch.Tensor] = []
    arguments: list[dict[str, Any]] = []

    def capture(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        states.append(args[0] if args else kwargs.pop("hidden_states"))
        arguments.append(kwargs)
        raise _StopForwardError

    first = quantizer.decoder.layers[0]
    handle = first.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size]
            with suppress(_StopForwardError):
                quantizer.decoder(input_ids=quantizer._ids(batch), use_cache=False)
    finally:
        handle.remove()
    return states, arguments


def _run(layer: torch.nn.Module, hidden: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:
    output = layer(hidden, **kwargs)
    hidden_out: torch.Tensor = output[0] if isinstance(output, tuple) else output
    return hidden_out


@dataclass(frozen=True)
class _Block:
    """One decoder layer with its full-precision inputs, targets and residual energies."""

    quantizer: OPTQuantizer
    calibration: Calibration
    index: int
    layer: torch.nn.Module
    inputs: list[torch.Tensor]
    arguments: list[dict[str, Any]]
    references: list[torch.Tensor]
    energy: list[torch.Tensor]

    def objective(self, recipe: Recipe, tail_weight: float) -> float:
        """Run the quantized block and summarize its per-window relative errors."""
        with self.quantizer.layer_variant(self.index, recipe, self.calibration):
            outputs = [
                _run(self.layer, h, kw) for h, kw in zip(self.inputs, self.arguments, strict=True)
            ]
        ratios = [
            (out.float() - ref).square().sum(dim=(-2, -1)).div_(e)
            for out, ref, e in zip(outputs, self.references, self.energy, strict=True)
        ]
        errors: list[float] = torch.cat(ratios).tolist()
        return summarize(errors).objective(tail_weight)


@torch.inference_mode()
def rank_groups(
    quantizer: OPTQuantizer,
    calibration: Calibration,
    windows: Sequence[Window],
    recipe: Recipe,
    *,
    batch_size: int = 4,
    tail_weight: float = 0.25,
) -> dict[str, float]:
    """Score every smoothing group by the block reconstruction gain of making it fine.

    ``recipe`` is the coarse recipe that the fine groups will be added to. Higher scores mean
    larger gains. Returns one score per group in decoder order.
    """
    if not windows:
        raise ValueError("block ranking needs at least one window")
    inputs, arguments = _layer_inputs(quantizer, windows, batch_size)
    scores: dict[str, float] = {}
    for index, layer in enumerate(quantizer.decoder.layers):
        targets = [_run(layer, h, kw) for h, kw in zip(inputs, arguments, strict=True)]
        references = [t.float() for t in targets]
        energy = [
            (ref - h.float()).square().sum(dim=(-2, -1)).clamp_min(1e-8)
            for ref, h in zip(references, inputs, strict=True)
        ]

        block = _Block(quantizer, calibration, index, layer, inputs, arguments, references, energy)
        coarse = block.objective(recipe, tail_weight)
        for role in ROLES:
            name = group_name(index, role)
            fine = {**recipe, name: replace(recipe[name], fine=True)}
            scores[name] = coarse - block.objective(fine, tail_weight)
        inputs = targets
    return scores
