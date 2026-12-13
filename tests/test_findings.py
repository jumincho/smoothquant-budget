"""The recorded evidence and the findings built from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sqbudget.findings import FINDINGS, build, verify


@pytest.fixture(scope="module")
def findings() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    data: dict[str, Any] = json.loads((root / FINDINGS).read_text(encoding="utf-8"))
    return data


def test_every_check_passes(root: Path) -> None:
    failed = [description for description, passed in verify(root) if not passed]
    assert failed == []


def test_findings_file_is_a_fresh_build(root: Path, findings: dict[str, Any]) -> None:
    assert build(root) == findings


def test_reproduction(findings: dict[str, Any]) -> None:
    reproduction = findings["reproduction"]
    ppl = {m: v["ppl"] for m, v in reproduction["methods"].items()}
    assert ppl["fp16"] < ppl["smoothquant"] < ppl["naive-w8a8"]
    assert reproduction["targets"] == 280_028
    assert reproduction["gap_recovered_percent"] == pytest.approx(73.6, abs=0.05)


def test_headline_comparison(findings: dict[str, Any]) -> None:
    c4 = findings["c4_shard3"]
    headline = c4["ranked_vs_uniform"]
    assert headline["documents"] == 962
    assert headline["ci95"][1] < 0
    assert all(delta < 0 for delta in headline["delta_nll_by_seed"])
    share = c4["share_of_fine_gain_percent"]
    assert share["ranked-8"] > 70 > 10 > share["uniform-8"]
    assert c4["methods"]["ranked-8"]["extra_weight_scales"] == 57_328


def test_confirmations_agree_with_the_headline(findings: dict[str, Any]) -> None:
    rows = findings["confirmations"]
    assert {row["study"] for row in rows} == {"c4-shard5", "c4-shard6", "pg19", "c4-shard8"}
    for row in rows:
        low, high = row["ci95"]
        assert low <= row["delta_nll"] <= high
        if row["baseline"].startswith(("uniform", "range")):
            assert high < 0, row  # ranked beats an equal budget placed another way
        if row["baseline"] == "ranked-8":
            assert high < 0.001, row  # fewer ranked groups stay within the 0.001 nat margin


def test_int8_latency(findings: dict[str, Any]) -> None:
    latency = findings["int8_latency"]
    methods = latency["methods"]
    assert methods["int8-triton"]["latency_ms"] < methods["fp16"]["latency_ms"]
    assert latency["speedup_over_fp16"] == pytest.approx(1.63, abs=0.01)
    assert methods["int8-triton"]["ppl"] == methods["int8-torch"]["ppl"]


def test_evidence_table_lists_every_file(root: Path, findings: dict[str, Any]) -> None:
    listed = {row["path"] for row in findings["evidence"]}
    on_disk = {p.relative_to(root).as_posix() for p in (root / "results/evidence").rglob("*")}
    assert listed == {p for p in on_disk if p.endswith(".json")}
