"""Paired document bootstrap and the summaries behind block ranking."""

from __future__ import annotations

import math
from typing import Any

import pytest

from sqbudget.stats import (
    Unit,
    bootstrap_interval,
    compare,
    document_key,
    mean_delta,
    paired_units,
    pool_seeds,
    ppl_change_percent,
    summarize,
)


def run(losses: dict[str, float], targets: int = 4) -> dict[str, Any]:
    rows = [
        {"id": key, "nll_sum": value, "valid_target_count": targets}
        for key, value in losses.items()
    ]
    total = math.fsum(losses.values())
    return {"per_window": rows, "mean_nll": total / (targets * len(rows))}


def test_summarize_uses_the_worst_quarter() -> None:
    summary = summarize([1.0, 2.0, 3.0, 4.0, 10.0])
    assert summary.mean == 4.0
    assert summary.tail == 7.0  # the worst two of five windows
    assert summary.objective(0.25) == 4.0 + 0.25 * 7.0
    with pytest.raises(ValueError, match="non-negative"):
        summarize([])
    with pytest.raises(ValueError, match="non-negative"):
        summarize([1.0, math.nan])


def test_document_key() -> None:
    assert document_key("c4-en-val:abc:512") == "abc"
    assert document_key("test:7") == "test:7"


def test_paired_units_sum_each_document() -> None:
    candidate = run({"c4:a:0": 1.0, "c4:a:512": 2.0, "c4:b:0": 3.0})
    baseline = run({"c4:a:0": 1.5, "c4:a:512": 2.5, "c4:b:0": 2.0})
    units = paired_units(candidate, baseline)
    assert list(units) == ["a", "b"]
    assert units["a"] == Unit(-1.0, 8)
    assert units["b"] == Unit(1.0, 4)
    assert mean_delta(units.values()) == 0.0


def test_paired_units_reject_mismatched_runs() -> None:
    with pytest.raises(ValueError, match="does not match"):
        paired_units(run({"c4:a:0": 1.0}), run({"c4:b:0": 1.0}))
    with pytest.raises(ValueError, match="different number"):
        paired_units(run({"c4:a:0": 1.0}), run({"c4:a:0": 1.0, "c4:a:1": 1.0}))
    broken = run({"c4:a:0": 1.0, "c4:b:0": 1.0})
    broken["mean_nll"] = 9.0
    with pytest.raises(ValueError, match="add up"):
        paired_units(broken, run({"c4:a:0": 1.0, "c4:b:0": 1.0}))


def test_pool_seeds_averages_documents() -> None:
    pooled = pool_seeds([{"a": Unit(-2.0, 4)}, {"a": Unit(-4.0, 4)}])
    assert pooled == [Unit(-3.0, 4)]
    with pytest.raises(ValueError, match="target counts"):
        pool_seeds([{"a": Unit(1.0, 4)}, {"a": Unit(1.0, 5)}])
    with pytest.raises(ValueError, match="different documents"):
        pool_seeds([{"a": Unit(1.0, 4)}, {"a": Unit(1.0, 4), "b": Unit(1.0, 4)}])


def test_bootstrap_is_reproducible_and_brackets_the_mean() -> None:
    units = [Unit(-0.1 * (i % 7), 10) for i in range(50)]
    first = bootstrap_interval(units, repetitions=2000, seed=1)
    assert first == bootstrap_interval(units, repetitions=2000, seed=1)
    assert first[0] <= mean_delta(units) <= first[1]
    assert first != bootstrap_interval(units, repetitions=2000, seed=2)
    with pytest.raises(ValueError, match="repetitions"):
        bootstrap_interval(units, repetitions=10)


def test_compare_pools_seeds() -> None:
    ids = [f"c4:d{i}:0" for i in range(20)]
    pairs = [
        (run(dict.fromkeys(ids, 1.0)), run({k: 1.0 + 0.01 * (i % 3) for i, k in enumerate(ids)}))
        for _ in range(2)
    ]
    result = compare(pairs, repetitions=500)
    assert result.documents == 20
    assert result.targets_per_seed == 80
    assert result.delta_nll < 0
    assert result.interval[0] <= result.delta_nll <= result.interval[1]
    assert result.as_dict()["delta_nll_by_seed"] == [result.delta_nll, result.delta_nll]


def test_ppl_change_percent() -> None:
    assert ppl_change_percent(0.0) == 0.0
    assert ppl_change_percent(math.log(1.01)) == pytest.approx(1.0)
