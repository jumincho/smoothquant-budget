"""Command line interface: ``sqbudget <command>``.

Three commands need only the standard library: ``budget`` counts the extra scales of a layout,
``compare`` runs the paired document bootstrap on two or more run records, and ``verify``
checks the recorded evidence. ``windows``, ``rank`` and ``evaluate`` load a model and data and
need the ``model`` extra.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .budget import Geometry, ranked_layout, sort_groups, uniform_layout

MODEL = "facebook/opt-1.3b"
REVISIONS = {
    "facebook/opt-1.3b": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
    "facebook/opt-6.7b": "a45aa65bbeb77c1558bc99bedc6779195462dab0",
}


def _print(value: Any) -> None:
    print(json.dumps(value, indent=1))


def _scores(path: Path) -> dict[str, float]:
    """Read block-ranking scores from ``sqbudget rank`` output or a recorded ranking file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    scores = data.get("scores", data.get("local_proxy_gain"))
    if not isinstance(scores, dict):
        raise SystemExit(f"{path} holds no block-ranking scores")
    return {str(name): float(value) for name, value in scores.items()}


# Standard-library commands ------------------------------------------------------------------


def _budget(args: argparse.Namespace) -> int:
    geometry = Geometry.opt(args.model, args.window_length)
    if args.layout == "all":
        fine = frozenset(geometry.groups())
    elif args.layout == "uniform":
        fine = uniform_layout(geometry, args.per_role)
    else:
        if args.scores is None:
            raise SystemExit("--layout ranked needs --scores")
        fine = ranked_layout(_scores(args.scores), args.per_role)
    every = geometry.extra_scales(geometry.groups())
    budget = geometry.extra_scales(fine)
    _print(
        {
            "model": args.model,
            "layout": args.layout,
            "fine_groups": sort_groups(fine),
            **budget.as_record(),
            "share_of_all_fine_percent": 100 * budget.weight_scales / every.weight_scales,
        }
    )
    return 0


def _compare(args: argparse.Namespace) -> int:
    from .records import read_record
    from .stats import compare

    pairs = [(read_record(Path(c)), read_record(Path(b))) for c, b in args.pair]
    result = compare(pairs, args.repetitions, args.seed)
    _print(result.as_dict())
    return 0


def _verify(args: argparse.Namespace) -> int:
    from .findings import FINDINGS, build, dumps, verify

    root = args.root.resolve()
    if args.write:
        (root / FINDINGS).write_text(dumps(build(root)), encoding="utf-8")
        print(f"wrote {FINDINGS.as_posix()}")
    failed = 0
    for description, passed in verify(root):
        print(f"{'ok  ' if passed else 'FAIL'}  {description}")
        failed += not passed
    return 1 if failed else 0


# Model commands -----------------------------------------------------------------------------


def _tokenizer(model: str, revision: str | None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision, use_fast=False)


def _load(model: str, revision: str | None, device: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    loaded: Any = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=torch.float16
    )
    return loaded.to(device).eval()


def _test_windows(source: str, tokenizer: Any, count: int) -> list[Any]:
    from . import data

    if source == "wikitext":
        return data.wikitext_test(data.wikitext_documents(data.read_wikitext("test")), tokenizer)
    if source.startswith("c4:"):
        shard = int(source.removeprefix("c4:"))
        documents = data.c4_documents(data.read_c4(shard))
        return data.c4_windows(documents, tokenizer, count=count)
    raise SystemExit(f"unknown data source {source!r}, expected wikitext or c4:1 to c4:8")


def _calibration(tokenizer: Any, seed: int) -> Any:
    from . import data

    return data.wikitext_calibration(
        data.wikitext_documents(data.read_wikitext("train")),
        data.wikitext_documents(data.read_wikitext("validation")),
        tokenizer,
        seed,
    )


def _windows(args: argparse.Namespace) -> int:
    from .data import fingerprint

    tokenizer = _tokenizer(args.model, REVISIONS.get(args.model))
    calibration = _calibration(tokenizer, args.seed)
    roles = {
        "scale": calibration.scale,
        "fit": calibration.fit,
        "guard": calibration.guard,
        "dev": calibration.dev,
    }
    if args.data:
        roles["test"] = _test_windows(args.data, tokenizer, args.count)
    _print({role: fingerprint(windows) for role, windows in roles.items()})
    return 0


def _rank(args: argparse.Namespace) -> int:
    from .data import fingerprint
    from .methods import plan
    from .opt import OPTQuantizer
    from .ranking import rank_groups

    revision = REVISIONS.get(args.model)
    tokenizer = _tokenizer(args.model, revision)
    calibration_data = _calibration(tokenizer, args.seed)
    quantizer = OPTQuantizer(_load(args.model, revision, args.device))
    calibration = quantizer.calibrate(calibration_data.scale)
    recipe = plan("shifted", quantizer.geometry).recipe
    scores = rank_groups(quantizer, calibration, calibration_data.fit, recipe)
    result = {
        "format": "sqbudget.ranking/1",
        "model_id": args.model,
        "model_revision": revision,
        "seed": args.seed,
        "data_roles": {
            "scale": fingerprint(calibration_data.scale),
            "fit": fingerprint(calibration_data.fit),
        },
        "scores": scores,
        "ranked_groups": sort_groups(ranked_layout(scores, args.per_role)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    _print({"wrote": str(args.out), "ranked_groups": result["ranked_groups"]})
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .data import fingerprint
    from .methods import plan
    from .opt import OPTQuantizer
    from .records import run_record, write_record

    if "ranked" in args.method and args.scores is None:
        raise SystemExit("the ranked method needs --scores (from sqbudget rank)")
    revision = REVISIONS.get(args.model)
    tokenizer = _tokenizer(args.model, revision)
    calibration_data = _calibration(tokenizer, args.seed)
    test = _test_windows(args.data, tokenizer, args.count)
    quantizer = OPTQuantizer(_load(args.model, revision, args.device))
    calibration = quantizer.calibrate(calibration_data.scale)
    scores = _scores(args.scores) if args.scores else None
    data_roles = {"test": fingerprint(test), "scale": fingerprint(calibration_data.scale)}
    for method in args.method:
        chosen = plan(method, quantizer.geometry, per_role=args.per_role, scores=scores)
        with quantizer.apply(chosen.recipe, calibration, chosen.quantize):
            losses = quantizer.evaluate(test)
        record = run_record(
            method=method,
            model=args.model,
            revision=revision,
            seed=args.seed,
            fine_groups=sorted(chosen.fine_groups),
            budget=quantizer.geometry.extra_scales(chosen.fine_groups),
            data=data_roles,
            losses=losses,
            settings={"per_role": args.per_role, "data": args.data},
        )
        path = args.out / f"{method}-s{args.seed}.json"
        write_record(record, path)
        print(f"{method:<12} ppl {record['ppl']:.4f}  ->  {path}")
    return 0


# Parser -------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    from .methods import METHODS

    root = argparse.ArgumentParser(
        prog="sqbudget",
        description="SmoothQuant W8A8 for OPT with a budget of finer INT8 scales.",
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(dest="command", required=True)

    budget = commands.add_parser("budget", help="count the extra scales of a layout")
    budget.add_argument("--model", default="opt-1.3b", help="OPT checkpoint, such as opt-6.7b")
    budget.add_argument("--layout", choices=("uniform", "ranked", "all"), default="uniform")
    budget.add_argument("--per-role", type=int, default=4, help="fine groups per role")
    budget.add_argument("--scores", type=Path, help="block-ranking scores for --layout ranked")
    budget.add_argument("--window-length", type=int, default=512)
    budget.set_defaults(run=_budget)

    compare = commands.add_parser("compare", help="paired document bootstrap of run records")
    compare.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("CANDIDATE", "BASELINE"),
        help="one pair of run records per calibration seed",
    )
    compare.add_argument("--repetitions", type=int, default=10_000)
    compare.add_argument("--seed", type=int, default=24906)
    compare.set_defaults(run=_compare)

    verify = commands.add_parser("verify", help="check the recorded evidence and findings")
    verify.add_argument("--root", type=Path, default=Path())
    verify.add_argument("--write", action="store_true", help="rebuild results/findings.json")
    verify.set_defaults(run=_verify)

    def model_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--model", default=MODEL)
        command.add_argument("--seed", type=int, default=42, help="calibration seed")
        command.add_argument("--device", default="cuda")

    windows = commands.add_parser("windows", help="fingerprint the calibration and test windows")
    model_options(windows)
    windows.add_argument("--data", help="wikitext or c4:N, with N from 1 to 8")
    windows.add_argument("--count", type=int, default=2048, help="C4 windows to keep")
    windows.set_defaults(run=_windows)

    rank = commands.add_parser("rank", help="score every group by block reconstruction")
    model_options(rank)
    rank.add_argument("--per-role", type=int, default=4)
    rank.add_argument("--out", type=Path, required=True)
    rank.set_defaults(run=_rank)

    evaluate = commands.add_parser("evaluate", help="score methods and write run records")
    model_options(evaluate)
    evaluate.add_argument("--method", nargs="+", choices=METHODS, required=True)
    evaluate.add_argument("--data", default="wikitext", help="wikitext or c4:N, N from 1 to 8")
    evaluate.add_argument("--count", type=int, default=2048, help="C4 windows to keep")
    evaluate.add_argument("--per-role", type=int, default=4)
    evaluate.add_argument("--scores", type=Path, help="block-ranking scores for ranked")
    evaluate.add_argument("--out", type=Path, default=Path("runs"))
    evaluate.set_defaults(run=_evaluate)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface."""
    args = parser().parse_args(argv)
    code: int = args.run(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
