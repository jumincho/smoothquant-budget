"""Smoothing groups of an OPT decoder and the extra INT8 scales that finer groups cost.

Every decoder layer has two smoothing groups: ``layers.{i}.qkv`` (the Q, K and V projections
behind the attention LayerNorm) and ``layers.{i}.fc1`` (the first MLP projection behind the
final LayerNorm). A coarse group quantizes its weights with one scale per tensor and its
activations with one scale per window. A fine group uses one scale per output channel and one
per token. The extra scales are the budget that this module counts, and the two layouts it
builds (evenly spaced and ranked) spend the same budget in different places.

The module only needs the standard library, so the accounting can be checked anywhere.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

ROLES = ("qkv", "fc1")


def group_name(layer: int, role: str) -> str:
    """Return the name of a smoothing group, such as ``layers.4.qkv``."""
    if role not in ROLES or layer < 0:
        raise ValueError(f"no smoothing group for layer {layer} and role {role!r}")
    return f"layers.{layer}.{role}"


def parse_group(name: str) -> tuple[int, str]:
    """Split ``layers.{i}.{role}`` into the layer index and the role."""
    prefix, layer, role = name.split(".")
    if prefix != "layers" or not layer.isdigit() or role not in ROLES:
        raise ValueError(f"not a smoothing group name: {name!r}")
    return int(layer), role


@dataclass(frozen=True)
class Budget:
    """Extra scales of a recipe compared with coarse quantization everywhere."""

    weight_scales: int
    activation_scales_per_window: int

    def as_record(self) -> dict[str, int]:
        """Return the two counts under the field names that run records use."""
        return {
            "extra_weight_scales": self.weight_scales,
            "extra_activation_scales_per_window": self.activation_scales_per_window,
        }


@dataclass(frozen=True)
class Geometry:
    """The shapes that decide what finer scales cost in a pre-LayerNorm OPT decoder."""

    layers: int
    hidden: int
    ffn: int
    window_length: int = 512
    quantize_qkv_output: bool = True

    def __post_init__(self) -> None:
        if min(self.layers, self.hidden, self.ffn) < 1 or self.window_length < 2:
            raise ValueError("layers, widths and window length must be positive")

    @classmethod
    def opt(cls, model: str, window_length: int = 512) -> Geometry:
        """Return the geometry of a published OPT checkpoint, such as ``opt-1.3b``."""
        key = model.removeprefix("facebook/")
        if key not in OPT_SHAPES:
            known = ", ".join(OPT_SHAPES)
            raise ValueError(f"unknown OPT model {model!r}, expected one of {known}")
        layers, hidden, ffn = OPT_SHAPES[key]
        return cls(layers, hidden, ffn, window_length)

    def groups(self, role: str | None = None) -> list[str]:
        """Return the smoothing groups in decoder order, optionally of one role."""
        roles = ROLES if role is None else (role,)
        return [group_name(layer, r) for layer in range(self.layers) for r in roles]

    def extra_scales(self, fine: Iterable[str]) -> Budget:
        """Count the scales that the fine groups add.

        Going from one weight scale to one per output channel adds ``out_features - 1`` scales
        per projection. Going from one activation scale per window to one per token adds
        ``window_length - 1`` per quantized activation: the projection input, plus the output of
        Q, K and V when those outputs are quantized too.
        """
        weight = activation = 0
        tokens = self.window_length - 1
        for name in set(fine):
            layer, role = parse_group(name)
            if layer >= self.layers:
                raise ValueError(f"{name} is outside a {self.layers}-layer model")
            if role == "qkv":
                weight += 3 * (self.hidden - 1)
                activation += 3 * (1 + int(self.quantize_qkv_output)) * tokens
            else:
                weight += self.ffn - 1
                activation += tokens
        return Budget(weight, activation)


# Decoder layers, hidden width and MLP width of the pre-LayerNorm OPT checkpoints.
# OPT-350m is left out: it normalizes after each block, so the LayerNorm fold does not apply.
OPT_SHAPES: dict[str, tuple[int, int, int]] = {
    "opt-125m": (12, 768, 3072),
    "opt-1.3b": (24, 2048, 8192),
    "opt-2.7b": (32, 2560, 10240),
    "opt-6.7b": (32, 4096, 16384),
    "opt-13b": (40, 5120, 20480),
    "opt-30b": (48, 7168, 28672),
    "opt-66b": (64, 9216, 36864),
}


def uniform_layout(geometry: Geometry, per_role: int) -> frozenset[str]:
    """Spread ``per_role`` fine groups of each role evenly over the depth.

    Group ``k`` of ``n`` sits at layer ``int((k + 0.5) * layers / n)``, the centre of the k-th
    equal slice, so four groups in 24 layers land on layers 3, 9, 15 and 21.
    """
    chosen: list[str] = []
    for role in ROLES:
        names = geometry.groups(role)
        _check_count(per_role, len(names))
        chosen += [names[int((k + 0.5) * len(names) / per_role)] for k in range(per_role)]
    return frozenset(chosen)


def ranked_layout(scores: Mapping[str, float], per_role: int) -> frozenset[str]:
    """Pick the ``per_role`` groups of each role with the highest scores.

    Ties go to the name that sorts first, which keeps the choice reproducible.
    """
    chosen: list[str] = []
    for role in ROLES:
        names = [name for name in scores if parse_group(name)[1] == role]
        _check_count(per_role, len(names))
        chosen += sorted(names, key=lambda name: (-scores[name], name))[:per_role]
    return frozenset(chosen)


def _check_count(per_role: int, available: int) -> None:
    if not 0 <= per_role <= available:
        raise ValueError(f"cannot choose {per_role} of {available} groups")


def sort_groups(names: Collection[str]) -> list[str]:
    """Sort group names by layer, then role, the order of the decoder."""
    return sorted(names, key=lambda name: (parse_group(name)[0], ROLES.index(parse_group(name)[1])))
