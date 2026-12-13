"""The standard-library commands of the command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sqbudget.cli import main, parser

SHARD3 = "results/evidence/c4-shard3"


def test_budget(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["budget", "--model", "opt-1.3b", "--per-role", "4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["extra_weight_scales"] == 57_328
    assert result["share_of_all_fine_percent"] == pytest.approx(100 / 6)


def test_ranked_budget_reads_recorded_scores(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = root / "results/evidence/ranking/opt-1.3b-wikitext2-s42.json"
    assert main(["budget", "--layout", "ranked", "--scores", str(scores)]) == 0
    result = json.loads(capsys.readouterr().out)
    recorded = json.loads((root / SHARD3 / "s42/ranked-8.json").read_text(encoding="utf-8"))
    assert set(result["fine_groups"]) == set(recorded["fine_groups"])


def test_ranked_budget_needs_scores() -> None:
    with pytest.raises(SystemExit, match="needs --scores"):
        main(["budget", "--layout", "ranked"])


def test_compare_reproduces_the_recorded_interval(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["compare"]
    for seed in (42, 43):
        folder = root / SHARD3 / f"s{seed}"
        arguments += ["--pair", str(folder / "ranked-8.json"), str(folder / "uniform-8.json")]
    assert main(arguments) == 0
    result = json.loads(capsys.readouterr().out)
    recorded = json.loads((root / SHARD3 / "paired.json").read_text(encoding="utf-8"))
    assert result["ci95"] == recorded["paired_document_ci95"]


def test_verify(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify", "--root", str(root)]) == 0
    assert "FAIL" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["budget", "compare", "verify", "windows", "rank", "evaluate"])
def test_every_command_has_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        parser().parse_args([command, "--help"])
    assert stop.value.code == 0
    assert command in capsys.readouterr().out
