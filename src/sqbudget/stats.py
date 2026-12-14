"""Paired statistics over evaluation windows and documents.

Two methods scored on the same windows differ in loss by a small amount, and the windows of one
document are not independent of each other. So a comparison sums the per-window loss
differences of each document and resamples whole documents (a paired document bootstrap). With
two calibration seeds, each document's difference is first averaged over the seeds.

Everything here uses the standard library. The resampling draws from :class:`random.Random`, so
a seed and a repetition count reproduce an interval exactly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 24906


@dataclass(frozen=True)
class ErrorSummary:
    """Mean and upper-quartile mean of per-window reconstruction errors."""

    mean: float
    tail: float

    def objective(self, tail_weight: float) -> float:
        """Return ``mean + tail_weight * tail``, the score that block ranking minimizes."""
        return self.mean + tail_weight * self.tail


def summarize(errors: Sequence[float]) -> ErrorSummary:
    """Summarize errors by their mean and the mean of their largest quarter."""
    if not errors or any(not math.isfinite(e) or e < 0 for e in errors):
        raise ValueError("errors must be a non-empty sequence of finite, non-negative values")
    tail = math.ceil(len(errors) / 4)
    return ErrorSummary(fmean(errors), fmean(sorted(errors)[-tail:]))


def document_key(window_id: str) -> str:
    """Return the document that a window belongs to.

    Window ids of the form ``source:document:offset`` share their middle part when they come
    from one document. Any other id is treated as a document of its own.
    """
    parts = window_id.split(":")
    return parts[1] if len(parts) == 3 else window_id


@dataclass(frozen=True)
class Unit:
    """One resampling unit: a summed loss difference in nats and its number of targets."""

    delta: float
    targets: int


def paired_units(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Unit]:
    """Group the per-window loss differences of two runs by document.

    Both runs must list the same windows in the same order with the same target counts. The
    result keeps the order in which documents first appear.
    """
    left, right = candidate["per_window"], baseline["per_window"]
    if len(left) != len(right):
        raise ValueError("the runs scored a different number of windows")
    deltas: dict[str, list[float]] = {}
    targets: dict[str, int] = {}
    for a, b in zip(left, right, strict=True):
        if (a["id"], a["valid_target_count"]) != (b["id"], b["valid_target_count"]):
            raise ValueError(f"window {a['id']} does not match {b['id']}")
        key = document_key(a["id"])
        deltas.setdefault(key, []).append(a["nll_sum"] - b["nll_sum"])
        targets[key] = targets.get(key, 0) + a["valid_target_count"]
    units = {key: Unit(math.fsum(values), targets[key]) for key, values in deltas.items()}
    delta = mean_delta(units.values())
    if "mean_nll" in candidate and "mean_nll" in baseline:
        recorded = candidate["mean_nll"] - baseline["mean_nll"]
        if not math.isclose(delta, recorded, abs_tol=1e-10):
            raise ValueError("per-window losses do not add up to the recorded mean losses")
    return units


def pool_seeds(per_seed: Sequence[Mapping[str, Unit]]) -> list[Unit]:
    """Average each document's difference over calibration seeds.

    Every seed must cover the same documents with the same target counts.
    """
    if not per_seed:
        raise ValueError("no seeds to pool")
    first = per_seed[0]
    pooled = []
    for key, unit in first.items():
        others = [seed[key] for seed in per_seed[1:]]
        if any(other.targets != unit.targets for other in others):
            raise ValueError(f"document {key} has different target counts across seeds")
        pooled.append(
            Unit(math.fsum([unit.delta, *(o.delta for o in others)]) / len(per_seed), unit.targets)
        )
    if any(seed.keys() != first.keys() for seed in per_seed):
        raise ValueError("the seeds scored different documents")
    return pooled


def mean_delta(units: Iterable[Unit]) -> float:
    """Return the token-weighted mean loss difference in nats per target."""
    units = list(units)
    return math.fsum(u.delta for u in units) / sum(u.targets for u in units)


def bootstrap_interval(
    units: Sequence[Unit],
    repetitions: int = BOOTSTRAP_REPETITIONS,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the mean difference when whole units are resampled.

    Each repetition draws ``len(units)`` units with replacement and records their pooled mean.
    The bounds are the sorted means at ``floor(q * (repetitions - 1))`` for the two tails.
    """
    if len(units) < 2 or repetitions < 100 or not 0 < level < 1:
        raise ValueError("need two or more units, 100 or more repetitions and 0 < level < 1")
    rng = random.Random(seed)
    population = tuple(units)
    means = []
    for _ in range(repetitions):
        drawn = rng.choices(population, k=len(population))
        means.append(math.fsum(u.delta for u in drawn) / sum(u.targets for u in drawn))
    means.sort()
    low, high = (1 - level) / 2, (1 + level) / 2
    return means[math.floor(low * (repetitions - 1))], means[math.floor(high * (repetitions - 1))]


def ppl_change_percent(delta_nll: float) -> float:
    """Turn a mean loss difference into the relative change of perplexity in percent."""
    return 100 * math.expm1(delta_nll)


@dataclass(frozen=True)
class Comparison:
    """A paired comparison of a candidate against a baseline."""

    delta_nll: float
    interval: tuple[float, float]
    documents: int
    targets_per_seed: int
    per_seed: tuple[float, ...]

    @property
    def ppl_change_percent(self) -> float:
        """Relative perplexity change of the candidate in percent."""
        return ppl_change_percent(self.delta_nll)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-ready summary."""
        return {
            "delta_nll": self.delta_nll,
            "ci95": list(self.interval),
            "ppl_change_percent": self.ppl_change_percent,
            "documents": self.documents,
            "targets_per_seed": self.targets_per_seed,
            "delta_nll_by_seed": list(self.per_seed),
        }


def compare(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    repetitions: int = BOOTSTRAP_REPETITIONS,
    seed: int = BOOTSTRAP_SEED,
) -> Comparison:
    """Compare candidate and baseline runs, one (candidate, baseline) pair per calibration seed."""
    per_seed = [paired_units(candidate, baseline) for candidate, baseline in pairs]
    pooled = pool_seeds(per_seed)
    return Comparison(
        delta_nll=mean_delta(pooled),
        interval=bootstrap_interval(pooled, repetitions, seed),
        documents=len(pooled),
        targets_per_seed=sum(u.targets for u in pooled),
        per_seed=tuple(mean_delta(units.values()) for units in per_seed),
    )
