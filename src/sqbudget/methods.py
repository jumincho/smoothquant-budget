"""The named recipes that the experiments compare.

| Method        | Smoothing                         | Fine groups                            |
|---------------|-----------------------------------|----------------------------------------|
| ``fp16``      | none, no quantization             | none                                   |
| ``w8a8``      | none                              | none                                   |
| ``smoothquant`` | alpha 0.5                       | none                                   |
| ``shifted``   | alpha 0.7, midpoint shift         | none                                   |
| ``uniform``   | as ``shifted``                    | ``per_role`` evenly spaced per role    |
| ``ranked``    | as ``shifted``                    | ``per_role`` best block-ranked per role |
| ``fine-all``  | as ``shifted``                    | every group                            |

The shifted alpha of 0.7 is the best of 0.3, 0.5 and 0.7 on the development windows of both
calibration seeds in the recorded runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .budget import Geometry, ranked_layout, uniform_layout


@dataclass(frozen=True)
class GroupSetting:
    """How one smoothing group is folded and quantized.

    ``alpha`` moves quantization difficulty from activations (0) to weights (1). ``shift``
    removes that fraction of each channel's range midpoint before scaling. ``fine`` gives the
    group per-channel weight steps and per-token activation steps.
    """

    alpha: float
    shift: float = 0.0
    fine: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.alpha <= 1 or not 0 <= self.shift <= 1:
            raise ValueError("alpha and shift must lie in [0, 1]")


# A recipe maps every smoothing group to its setting. An empty recipe quantizes without smoothing.
Recipe = Mapping[str, GroupSetting]


METHODS = ("fp16", "w8a8", "smoothquant", "shifted", "uniform", "ranked", "fine-all")
SMOOTHQUANT_ALPHA = 0.5
SHIFTED_ALPHA = 0.7


@dataclass(frozen=True)
class Plan:
    """What a method does: whether it quantizes, how it folds and which groups are fine."""

    method: str
    quantize: bool
    recipe: dict[str, GroupSetting]

    @property
    def fine_groups(self) -> frozenset[str]:
        return frozenset(name for name, setting in self.recipe.items() if setting.fine)


def plan(
    method: str,
    geometry: Geometry,
    *,
    per_role: int = 4,
    scores: Mapping[str, float] | None = None,
    alpha: float | None = None,
) -> Plan:
    """Build the recipe of a named method for a model of the given geometry."""
    groups = geometry.groups()
    if method == "fp16":
        return Plan(method, False, {})
    if method == "w8a8":
        return Plan(method, True, {})
    if method == "smoothquant":
        a = SMOOTHQUANT_ALPHA if alpha is None else alpha
        return Plan(method, True, dict.fromkeys(groups, GroupSetting(a)))
    a = SHIFTED_ALPHA if alpha is None else alpha
    coarse = GroupSetting(a, shift=1.0)
    if method == "shifted":
        fine: frozenset[str] = frozenset()
    elif method == "uniform":
        fine = uniform_layout(geometry, per_role)
    elif method == "ranked":
        if scores is None:
            raise ValueError("the ranked method needs block-ranking scores")
        fine = ranked_layout(scores, per_role)
    elif method == "fine-all":
        fine = frozenset(groups)
    else:
        raise ValueError(f"unknown method {method!r}, expected one of {', '.join(METHODS)}")
    fine_setting = GroupSetting(a, shift=1.0, fine=True)
    return Plan(method, True, {g: fine_setting if g in fine else coarse for g in groups})
