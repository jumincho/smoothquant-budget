"""The numbers behind the README and the demo, rebuilt and checked from ``results/evidence``.

:func:`build` reads the recorded runs and summaries and returns ``results/findings.json``. It
recomputes what can be recomputed without a GPU: the paired document bootstrap of the headline
comparison, the extra scales of every layout and the evenly spaced and ranked layouts
themselves. :func:`verify` then checks the recomputed values against what the runs recorded and
the file on disk against a fresh build, so a number in the README cannot drift from its source.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .budget import Geometry, ranked_layout, sort_groups, uniform_layout
from .stats import bootstrap_interval, compare, mean_delta, paired_units, ppl_change_percent

EVIDENCE = Path("results/evidence")
FINDINGS = Path("results/findings.json")
MODEL = "facebook/opt-1.3b"
SEEDS = (42, 43)
PER_ROLE = 4
# File names of the five methods scored on the blind C4 holdout (shard 3 of 8).
C4_METHODS = {
    "smoothquant": "smoothquant.json",
    "shifted": "shifted.json",
    "uniform-8": "uniform-8.json",
    "ranked-8": "ranked-8.json",
    "fine-48": "fine-48.json",
}
REPRODUCTION = ("fp16", "naive-w8a8", "smoothquant")
_TOLERANCE = 1e-12

Json = dict[str, Any]


def _read(root: Path, relative: str) -> Json:
    data: Json = json.loads((root / EVIDENCE / relative).read_text(encoding="utf-8"))
    return data


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arm(name: str) -> str:
    """``Ranked6`` becomes ``ranked-6``: the method and its number of fine groups."""
    head = name.rstrip("0123456789")
    return f"{head.lower()}-{name[len(head) :]}"


def _contrast(entry: Mapping[str, Any]) -> Json:
    pooled = entry.get("pooled", entry)
    delta = float(pooled["delta_nll"])
    return {
        "delta_nll": delta,
        "ci95": [float(x) for x in pooled["ci95"]],
        "ppl_change_percent": ppl_change_percent(delta),
    }


def _evidence_table(root: Path) -> list[Json]:
    folder = root / EVIDENCE
    return [
        {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path)}
        for path in sorted(folder.rglob("*.json"))
    ]


def _reproduction(root: Path) -> Json:
    runs = {m: _read(root, f"reproduction/opt-1.3b-wikitext2-s42-{m}.json") for m in REPRODUCTION}
    ppl = {m: float(run["ppl"]) for m, run in runs.items()}
    gap = ppl["naive-w8a8"] - ppl["fp16"]
    return {
        "model": MODEL,
        "data": "WikiText-2 test, 512-token windows",
        "windows": len(runs["fp16"]["per_window"]),
        "targets": int(runs["fp16"]["valid_target_count"]),
        "methods": {
            m: {"ppl": ppl[m], "mean_nll": float(runs[m]["mean_nll"])} for m in REPRODUCTION
        },
        "gap_recovered_percent": 100 * (ppl["naive-w8a8"] - ppl["smoothquant"]) / gap,
    }


def _budget(geometry: Geometry) -> Json:
    every = geometry.extra_scales(geometry.groups()).as_record()
    layouts = {}
    for per_role in (2, 3, 4):
        extra = geometry.extra_scales(uniform_layout(geometry, per_role)).as_record()
        layouts[str(2 * per_role)] = {
            **extra,
            "share_of_all_fine_percent": 100
            * extra["extra_weight_scales"]
            / every["extra_weight_scales"],
        }
    return {
        "layers": geometry.layers,
        "hidden": geometry.hidden,
        "ffn": geometry.ffn,
        "window_length": geometry.window_length,
        "groups": len(geometry.groups()),
        "all_fine": every,
        "fine_groups": layouts,
    }


def _ranking(root: Path, geometry: Geometry) -> Json:
    uniform = sort_groups(uniform_layout(geometry, PER_ROLE))
    seeds = {}
    for seed in SEEDS:
        scores = _read(root, f"ranking/opt-1.3b-wikitext2-s{seed}.json")["local_proxy_gain"]
        seeds[str(seed)] = {
            "scores": {name: float(scores[name]) for name in geometry.groups()},
            "ranked": sort_groups(ranked_layout(scores, PER_ROLE)),
        }
    return {"per_role": PER_ROLE, "uniform": uniform, "seeds": seeds}


def _c4_runs(root: Path) -> dict[int, dict[str, Json]]:
    return {
        seed: {m: _read(root, f"c4-shard3/s{seed}/{f}") for m, f in C4_METHODS.items()}
        for seed in SEEDS
    }


def _c4_shard3(root: Path) -> Json:
    runs = _c4_runs(root)
    methods = {}
    for method in C4_METHODS:
        first = runs[SEEDS[0]][method]
        methods[method] = {
            "fine_groups": len(first["fine_groups"]),
            "extra_weight_scales": int(first["extra_weight_scales"]),
            "extra_activation_scales_per_window": int(first["extra_activation_scales_per_window"]),
            "ppl": {str(s): float(runs[s][method]["ppl"]) for s in SEEDS},
            "mean_nll": {str(s): float(runs[s][method]["mean_nll"]) for s in SEEDS},
        }

    def pooled_nll(method: str) -> float:
        return math.fsum(float(runs[s][method]["mean_nll"]) for s in SEEDS) / len(SEEDS)

    span = pooled_nll("shifted") - pooled_nll("fine-48")
    headline = compare([(runs[s]["ranked-8"], runs[s]["uniform-8"]) for s in SEEDS])
    return {
        "model": MODEL,
        "data": "C4 English validation shard 3 of 8, 2048 windows of 512 tokens",
        "documents": headline.documents,
        "targets_per_seed": headline.targets_per_seed,
        "methods": methods,
        "ranked_vs_uniform": headline.as_dict(),
        "share_of_fine_gain_percent": {
            m: 100 * (pooled_nll("shifted") - pooled_nll(m)) / span
            for m in ("uniform-8", "ranked-8")
        },
    }


def _confirmations(root: Path) -> list[Json]:
    rows: list[Json] = []

    def add(study: str, data: str, documents: int, kernel: str, source: str, name: str) -> None:
        summary = _read(root, source)
        entry: Any = summary
        for key in name.split("/"):
            entry = entry[key]
        candidate, baseline = name.split("/")[-1].split("_minus_")
        rows.append(
            {
                "study": study,
                "data": data,
                "documents": documents,
                "quantizer": kernel,
                "candidate": _arm(candidate),
                "baseline": _arm(baseline),
                **_contrast(entry),
                "source": (EVIDENCE / source).as_posix(),
            }
        )

    shard5 = _read(root, "c4-shard5/paired.json")
    rows.append(
        {
            "study": "c4-shard5",
            "data": "C4 English validation shard 5 of 8",
            "documents": int(shard5["independent_document_count"]),
            "quantizer": "simulated",
            "candidate": "ranked-8",
            "baseline": "uniform-8",
            **_contrast(
                {
                    "delta_nll": shard5["delta_nll_seed_mean"],
                    "ci95": shard5["paired_document_ci95"],
                }
            ),
            "source": (EVIDENCE / "c4-shard5/paired.json").as_posix(),
        }
    )
    six = "C4 English validation shard 6 of 8"
    for name in ("Ranked8_minus_Uniform8", "Ranked6_minus_Uniform6", "Ranked4_minus_Uniform4"):
        add("c4-shard6", six, 510, "simulated", "c4-shard6/paired.json", f"estimates/{name}")
    for name in ("Ranked6_minus_Ranked8", "Ranked4_minus_Ranked8"):
        add("c4-shard6", six, 510, "simulated", "c4-shard6/paired.json", f"estimates/{name}")
    books = "PG-19 test books"
    for name in (
        "Ranked8_minus_Uniform8",
        "Ranked6_minus_Uniform6",
        "Ranked6_minus_Ranked8",
        "Ranked6_minus_Range6",
    ):
        add("pg19", books, 99, "simulated", "pg19/paired.json", f"contrasts/{name}")
    eight = "C4 English validation shard 8 of 8"
    for name in ("Ranked4_minus_Uniform4", "Ranked4_minus_Ranked8"):
        add("c4-shard8", eight, 1058, "simulated", "c4-shard8/paired-qdq.json", name)
        add(
            "c4-shard8",
            eight,
            1058,
            "int8",
            "c4-shard8/paired-signed-int8.json",
            f"modes/eager/contrast_values/{name}",
        )
    return rows


def _int8(root: Path) -> Json:
    record = _read(root, "int8/opt-6.7b-request-1536-rtx4090.json")
    names = {
        "FP16": "fp16",
        "SQ_INT8_LEGACY": "int8-torch",
        "SQ_INT8_FUSED_REQUEST": "int8-triton",
    }
    methods = {}
    for run in record["records"]:
        timing = run["timing_modes"]
        methods[names[run["method_id"]]] = {
            "backend": run["inference_metrics"]["backend"],
            "latency_ms": float(timing["cuda_graph"]["latency_ms_median"]),
            "latency_ms_eager": float(timing["eager"]["latency_ms_median"]),
            "peak_gpu_bytes": int(timing["cuda_graph"]["peak_gpu_allocated_bytes"]),
            "ppl": float(run["ppl"]),
            "scored_targets": int(run["valid_target_count"]),
        }
    protocol = record["protocol"]
    return {
        "model": "facebook/opt-6.7b",
        "gpu": record["environment"]["gpu"],
        "context_tokens": int(protocol["context_tokens"]),
        "generated_tokens": int(protocol["measured_tokens_per_call"]),
        "prompts": int(protocol["prompts"]),
        "batch_size": 1,
        "methods": methods,
        "speedup_over_fp16": methods["fp16"]["latency_ms"] / methods["int8-triton"]["latency_ms"],
        "memory_saving_percent": 100
        * (1 - methods["int8-triton"]["peak_gpu_bytes"] / methods["fp16"]["peak_gpu_bytes"]),
    }


def build(root: Path) -> Json:
    """Rebuild the findings from the evidence under ``root``."""
    geometry = Geometry.opt(MODEL)
    return {
        "format": "sqbudget.findings/1",
        "reproduction": _reproduction(root),
        "budget": _budget(geometry),
        "ranking": _ranking(root, geometry),
        "c4_shard3": _c4_shard3(root),
        "confirmations": _confirmations(root),
        "int8_latency": _int8(root),
        "evidence": _evidence_table(root),
    }


def dumps(findings: Mapping[str, Any]) -> str:
    """Serialize findings the way ``results/findings.json`` stores them."""
    return json.dumps(findings, indent=1, ensure_ascii=False) + "\n"


# Verification -------------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0, abs_tol=_TOLERANCE)


def _checks(root: Path) -> list[tuple[str, Callable[[], bool]]]:
    geometry = Geometry.opt(MODEL)
    runs = _c4_runs(root)
    recorded = _read(root, "c4-shard3/paired.json")
    rankings = {s: _read(root, f"ranking/opt-1.3b-wikitext2-s{s}.json") for s in SEEDS}
    reproduction = {
        m: _read(root, f"reproduction/opt-1.3b-wikitext2-s42-{m}.json") for m in REPRODUCTION
    }

    def headline() -> bool:
        fresh = compare([(runs[s]["ranked-8"], runs[s]["uniform-8"]) for s in SEEDS])
        low, high = recorded["paired_document_ci95"]
        return (
            _close(fresh.delta_nll, recorded["delta_nll_seed_mean"])
            and _close(fresh.interval[0], low)
            and _close(fresh.interval[1], high)
            and fresh.documents == recorded["independent_document_count"]
        )

    def per_seed() -> bool:
        for result in recorded["seed_results"]:
            seed = int(result["seed"])
            units = paired_units(runs[seed]["ranked-8"], runs[seed]["uniform-8"])
            low, high = bootstrap_interval(list(units.values()))
            delta = mean_delta(units.values())
            if not (
                _close(delta, result["delta_nll"])
                and _close(low, result["ci95"][0])
                and _close(high, result["ci95"][1])
            ):
                return False
        return True

    def budgets() -> bool:
        return all(
            geometry.extra_scales(run["fine_groups"]).as_record()
            == {k: run[k] for k in ("extra_weight_scales", "extra_activation_scales_per_window")}
            for seed in SEEDS
            for run in runs[seed].values()
        )

    def uniform() -> bool:
        layout = sort_groups(uniform_layout(geometry, PER_ROLE))
        return all(
            sort_groups(runs[s]["uniform-8"]["fine_groups"]) == layout
            and sort_groups(rankings[s]["uniform_groups"]) == layout
            for s in SEEDS
        )

    def ranked() -> bool:
        for seed in SEEDS:
            layout = sort_groups(ranked_layout(rankings[seed]["local_proxy_gain"], PER_ROLE))
            if layout != sort_groups(runs[seed]["ranked-8"]["fine_groups"]):
                return False
            if layout != sort_groups(rankings[seed]["block_ranked_groups"]):
                return False
        return True

    def matched() -> bool:
        return all(
            rankings[s]["matched_budget"]
            == geometry.extra_scales(uniform_layout(geometry, PER_ROLE)).as_record()
            for s in SEEDS
        )

    def losses_add_up() -> bool:
        for run in [*reproduction.values(), *(r for s in SEEDS for r in runs[s].values())]:
            rows = run["per_window"]
            nll = math.fsum(row["nll_sum"] for row in rows)
            count = sum(row["valid_target_count"] for row in rows)
            if count != run["valid_target_count"] or not math.isclose(
                nll / count, run["mean_nll"], rel_tol=1e-12
            ):
                return False
        return True

    def same_windows() -> bool:
        def ids(run: Json) -> list[str]:
            return [row["id"] for row in run["per_window"]]

        first = ids(runs[SEEDS[0]]["ranked-8"])
        same_c4 = all(ids(run) == first for s in SEEDS for run in runs[s].values())
        wiki = ids(reproduction["fp16"])
        return same_c4 and all(ids(run) == wiki for run in reproduction.values())

    def findings_file() -> bool:
        path = root / FINDINGS
        return path.is_file() and path.read_text(encoding="utf-8") == dumps(build(root))

    return [
        ("every run's per-window losses add up to its recorded mean loss", losses_add_up),
        ("all runs of a comparison scored the same windows in the same order", same_windows),
        ("recorded extra scales match the budget of each run's fine groups", budgets),
        ("the evenly spaced layout matches the recorded uniform runs", uniform),
        ("the block-ranking scores give the recorded ranked layouts", ranked),
        ("the recorded matched budget is the budget of 4 + 4 fine groups", matched),
        ("the per-seed bootstrap reproduces the recorded per-seed intervals", per_seed),
        ("the pooled bootstrap reproduces the recorded headline interval", headline),
        ("results/findings.json matches a fresh build from the evidence", findings_file),
    ]


def verify(root: Path) -> list[tuple[str, bool]]:
    """Run every check and return ``(description, passed)`` pairs."""
    results = []
    for description, check in _checks(root):
        try:
            passed = check()
        except (KeyError, ValueError, OSError):
            passed = False
        results.append((description, passed))
    return results
