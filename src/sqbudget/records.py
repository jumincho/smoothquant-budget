"""Run records: the JSON file that one evaluation writes and every comparison reads.

A record names the method, model, seed and data, lists the fine groups with the extra scales
they cost, and keeps the loss of every scored window. The per-window losses are what
:func:`sqbudget.stats.compare` pairs, so two records can be compared later without the model.
The field names match the records in ``results/evidence``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .budget import Budget, sort_groups

FORMAT = "sqbudget.run/1"
_REQUIRED = ("method_id", "per_window", "mean_nll", "valid_target_count")


def run_record(
    *,
    method: str,
    model: str,
    revision: str | None,
    seed: int | None,
    fine_groups: Sequence[str],
    budget: Budget,
    data: Mapping[str, Mapping[str, Any]],
    losses: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a run record from an evaluation.

    ``data`` maps each data role (``test``, ``calibration`` and so on) to the fingerprint of its
    windows, and ``losses`` holds one entry per scored window with ``id``, ``nll_sum`` and
    ``valid_target_count``.
    """
    windows = [
        {
            "id": str(row["id"]),
            "nll_sum": float(row["nll_sum"]),
            "valid_target_count": int(row["valid_target_count"]),
            "mean_nll": float(row["nll_sum"]) / int(row["valid_target_count"]),
        }
        for row in losses
    ]
    count = sum(int(row["valid_target_count"]) for row in losses)
    if not count:
        raise ValueError("a run record needs at least one scored target")
    nll = math.fsum(float(row["nll_sum"]) for row in losses)
    return {
        "format": FORMAT,
        "method_id": method,
        "model_id": model,
        "model_revision": revision,
        "seed": seed,
        "settings": dict(settings or {}),
        "fine_groups": sort_groups(fine_groups),
        **budget.as_record(),
        "data_roles": {role: dict(value) for role, value in data.items()},
        "nll_sum": nll,
        "valid_target_count": count,
        "mean_nll": nll / count,
        "ppl": math.exp(nll / count),
        "per_window": windows,
    }


def write_record(record: Mapping[str, Any], path: Path) -> None:
    """Write a record as indented JSON, creating the parent folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def read_record(path: Path) -> dict[str, Any]:
    """Read a run record and check that it has what a comparison needs."""
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    missing = [field for field in _REQUIRED if field not in record]
    if missing:
        raise ValueError(f"{path} is not a run record (missing {', '.join(missing)})")
    return record
