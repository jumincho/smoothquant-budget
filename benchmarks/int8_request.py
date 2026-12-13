#!/usr/bin/env python3
"""Request latency of OPT with FP16, baseline signed INT8 and fused signed INT8 projections.

What it measures
    One complete generation request at batch size 1: copy the prompt to the GPU, prefill it
    into a static FP16 KV cache, take the first token from the last position's logits, then
    run greedy decode steps until ``--new-tokens`` tokens exist (1536 prompt tokens and 16
    generated tokens by default). Every request is timed with CUDA events, eagerly and as CUDA
    Graph replays (one prefill graph, then the decode-step graph once per further token), with
    4 warmup requests and 16 timed repetitions per prompt.

    Three methods run on the same loaded model, in this order:

    - ``FP16``: the pinned checkpoint with eager attention.
    - ``SQ_INT8_LEGACY``: SmoothQuant with alpha 0.5 folded into the weights, and every decoder
      projection replaced by the baseline signed INT8 linear on ``torch._int_mm`` (CUTLASS).
    - ``SQ_INT8_FUSED_REQUEST``: the same INT8 weights with joint QKV. Prompt rows go through
      the Triton signed Tensor Core GEMM with the rescale fused in its epilogue, and decode rows
      through the Triton signed DP4A GEMV (``--decode separate``, the recorded setting, or
      ``--decode inline``).

    Before loading the model the script checks the kernels on synthetic data against the
    integer reference and looks for the signed ``mma.sync`` and ``dp4a`` instructions in their
    PTX. For every method it checks that the CUDA Graph greedy tokens equal the eager ones,
    that a repeated replay gives the same tokens, how many greedy tokens agree with FP16, and
    which signed CUDA kernels the profiler sees in a full request.

Prompt and calibration
    ``--prompt-file`` is UTF-8 text tokenized with the model's tokenizer without special
    tokens. Its first ``--prompt-tokens`` tokens are the prompt, and ``--prompts N`` adds the
    following windows of the same length. ``--calibration-file`` supplies the SmoothQuant
    activation statistics: ``--calibration-windows`` windows of ``--prompt-tokens`` tokens,
    sampled with ``--seed``. The recorded run calibrated on 32 windows from the WikiText-2 raw
    training split and timed 8 C4 validation prompts.

Hardware
    Recorded on one NVIDIA GeForce RTX 4090 (compute capability 8.9) with torch 2.15 and
    triton 3.9. The record is results/evidence/int8/opt-6.7b-request-1536-rtx4090.json. Its
    median CUDA Graph request latencies over the prompts were 449.14 ms in FP16, 418.52 ms with
    the baseline INT8 linears and 275.34 ms on the fused path.

Command line
    python benchmarks/int8_request.py --prompt-file prompt.txt \\
        --calibration-file calibration.txt --output int8-request.json

Needs ``pip install 'sqbudget[int8]'``, transformers 4.56 or newer and a CUDA GPU with compute
capability 8.0 or newer that holds the FP16 model (about 15 GB for OPT-6.7B).
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import struct
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
from typing import Any

import torch
import transformers
import triton
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

import sqbudget.int8
from sqbudget.int8 import (
    MISSING_KERNELS,
    OPTSmoothing,
    available,
    convert,
    dp4a_gemv,
    fuse_linears,
    inline_dp4a_gemv,
    install_request_path,
    matmul_rescale,
    qdq_output,
    replace_linears,
    rescale,
    signed_mma_instructions,
)

PINNED_REVISIONS = {
    "facebook/opt-125m": "27dcfa74d334bc871f3234de431e71c6eeba5dd6",
    "facebook/opt-1.3b": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
    "facebook/opt-2.7b": "905a4b602cda5c501f1b3a2650a4152680238254",
    "facebook/opt-6.7b": "a45aa65bbeb77c1558bc99bedc6779195462dab0",
}
ALPHA = 0.5
BACKENDS = {
    "FP16": ("PyTorch CUDA FP16", None),
    "SQ_INT8_LEGACY": (
        "PyTorch CUDA aten::_int_mm",
        "Verified signed INT8 CUTLASS GEMMs and packed decoder weights",
    ),
    "SQ_INT8_FUSED_REQUEST": (
        "Triton signed Tensor Core prompt + signed DP4A decoding",
        "Exact signed hardware oracles, PTX and full request profiler",
    ),
}


def now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: Any) -> str:
    """SHA-256 of a value's canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode()).hexdigest()


def write(path: Path, value: Any) -> None:
    """Write JSON through a temporary file so a crash never leaves a partial record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def token_sha(token_ids: Sequence[int]) -> str:
    """SHA-256 of token ids stored as little-endian int64."""
    return sha256(struct.pack(f"<{len(token_ids)}q", *token_ids)).hexdigest()


def trace_sha(token_ids: torch.Tensor) -> str:
    return token_sha(token_ids.cpu().tolist())


def gpu_measure(function: Callable[[], Any], warmup: int, repetitions: int) -> dict[str, Any]:
    """Time ``function`` with CUDA events after ``warmup`` untimed calls."""
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    quartiles = quantiles(samples, n=4, method="inclusive")
    return {
        "latency_ms_median": median(samples),
        "latency_ms_iqr": quartiles[2] - quartiles[0],
        "latency_ms_samples": samples,
        "repetitions": repetitions,
        "warmup": warmup,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def cuda_kernels(function: Callable[[], Any]) -> list[str]:
    """Names of the CUDA kernels the profiler sees while ``function`` runs."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        function()
        torch.cuda.synchronize()
    return sorted({event.name for event in prof.events() if event.device_type.name == "CUDA"})


def dp4a_instructions(kernel: Any) -> list[str]:
    return [line.strip() for line in kernel.asm["ptx"].splitlines() if "dp4a.s32.s32" in line]


def check_prefill_kernel() -> list[str]:
    """Check the Tensor Core epilogue kernel against INT32 ``torch._int_mm`` plus rescale."""
    generator = torch.Generator(device="cuda").manual_seed(274)
    rows, width, columns = 512, 768, 2304
    x = torch.randint(
        -127, 128, (rows, width), device="cuda", dtype=torch.int8, generator=generator
    )
    weight = torch.randint(
        -127, 128, (columns, width), device="cuda", dtype=torch.int8, generator=generator
    )
    input_step = torch.tensor([0.013], device="cuda", dtype=torch.float16)
    weight_steps = torch.tensor([0.011, 0.017, 0.037], device="cuda", dtype=torch.float16)
    bias = torch.randn(columns, device="cuda", dtype=torch.float16, generator=generator)
    accum = torch._int_mm(x, weight.T)
    eager = rescale(accum, input_step, weight_steps, bias, rows)
    fused, kernel = matmul_rescale(x, weight, input_step, weight_steps, bias, rows)
    if not torch.equal(eager, fused):
        raise RuntimeError("Tensor Core epilogue failed the signed INT8 reference")
    instructions = signed_mma_instructions(kernel)
    if not instructions:
        raise RuntimeError("Signed Tensor Core instructions are absent from the Triton kernel PTX")
    return instructions


def check_decode_kernels(inline: bool) -> list[str]:
    """Check the DP4A GEMV kernels against INT32 ``torch._int_mm`` plus rescale.

    With ``inline`` it also checks the single-launch GEMV, its ReLU epilogue and the
    single-row output QDQ. Returns the dp4a lines of the compiled PTX.
    """
    generator = torch.Generator(device="cuda").manual_seed(6424)
    x = torch.randn(1, 768, generator=generator, dtype=torch.float16, device="cuda")
    weight = torch.randint(
        -127, 128, (2304, 768), generator=generator, dtype=torch.int8, device="cuda"
    )
    bias = torch.randn(2304, generator=generator, dtype=torch.float16, device="cuda")
    sw = torch.tensor([0.004, 0.007, 0.011], dtype=torch.float16, device="cuda")
    pack, sx = convert(x, 1, 768)
    expected = rescale(torch._int_mm(pack[0], weight.T), sx, sw, bias, 1)
    actual, kernel = dp4a_gemv(x, weight, sw, bias)
    if not torch.equal(expected, actual):
        raise RuntimeError("Single-row signed GEMV did not match the integer reference")
    instructions = dp4a_instructions(kernel)
    if not instructions:
        raise RuntimeError("Signed DP4A instruction was not found in the compiled projection")
    if inline:
        output, kernel = inline_dp4a_gemv(x, weight, sw, bias)
        if not torch.equal(expected, output):
            raise RuntimeError("Inline packed signed GEMV failed its reference")
        expected_qdq, _ = convert(expected, 1, 768, groups=3, dequantize=True)
        if not torch.equal(expected_qdq, qdq_output(output, 3, 768)):
            raise RuntimeError("Inline output QDQ failed its joint projection reference")
        activated, _ = inline_dp4a_gemv(x, weight, sw, bias, relu=True)
        if not torch.equal(expected.relu(), activated):
            raise RuntimeError("The inline ReLU epilogue changed the projection")
        inline_instructions = dp4a_instructions(kernel)
        if not inline_instructions:
            raise RuntimeError("Signed DP4A instruction was not found in the inline kernel")
        instructions.extend(inline_instructions)
    return instructions


class Request:
    """One batch-1 greedy generation request with fixed buffers, ready for CUDA Graphs.

    The static cache holds the prompt and every generated token but the last. ``prefix`` fills
    it from the prompt and picks the first token, and each ``step`` feeds the previous token at
    the next position and picks the following one.
    """

    def __init__(self, model: Any, example: torch.Tensor, new_tokens: int) -> None:
        self.model = model
        self.context = example.size(1)
        self.new_tokens = new_tokens
        self.prompt = torch.empty_like(example)
        self.cache = StaticCache(config=model.config, max_cache_len=self.context + new_tokens - 1)
        self.prefix_positions = torch.arange(self.context, device=example.device)
        self.prefix_mask = torch.ones_like(example)
        self.decode_mask = torch.ones(
            (1, self.context + new_tokens - 1), device=example.device, dtype=example.dtype
        )
        self.token = torch.empty((1, 1), device=example.device, dtype=example.dtype)
        self.position = torch.empty((1,), device=example.device, dtype=torch.long)
        self.output = torch.empty((new_tokens,), device=example.device, dtype=torch.long)
        # The captured graphs write their logits here, kept alive while the graphs exist.
        self.graph_logits: tuple[torch.Tensor, torch.Tensor] | None = None

    def prefix(self) -> torch.Tensor:
        hidden = self.model.model.decoder(
            input_ids=self.prompt,
            past_key_values=self.cache,
            use_cache=True,
            cache_position=self.prefix_positions,
            position_ids=self.prefix_positions[None, :],
            attention_mask=self.prefix_mask,
        ).last_hidden_state
        scores = self.model.lm_head(hidden[:, -1:])
        first = scores.argmax(-1)
        self.token.copy_(first)
        self.output[:1].copy_(first.view(-1))
        self.position.fill_(self.context)
        return scores

    def step(self) -> torch.Tensor:
        scores = self.model(
            input_ids=self.token,
            past_key_values=self.cache,
            use_cache=True,
            cache_position=self.position,
            position_ids=self.position[None, :],
            attention_mask=self.decode_mask,
        ).logits
        predicted = scores.argmax(-1)
        self.output.index_copy_(0, self.position - self.context + 1, predicted.view(-1))
        self.token.copy_(predicted)
        self.position.add_(1)
        return scores

    def eager(self, prompt: torch.Tensor) -> torch.Tensor:
        self.prompt.copy_(prompt, non_blocking=True)
        self.prefix()
        for _ in range(self.new_tokens - 1):
            self.step()
        return self.output

    def graph(
        self, example: torch.Tensor
    ) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, float]]:
        """Capture the prefill and the decode step as CUDA Graphs after two warmup requests.

        Returns a function that replays a whole request for a prompt, and the capture times.
        """
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.eager(example)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        prefix, step = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        tick = time.perf_counter()
        with torch.cuda.graph(prefix):
            prefix_logits = self.prefix()
        torch.cuda.synchronize()
        prefix_seconds = time.perf_counter() - tick
        prefix.replay()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with torch.cuda.graph(step):
            step_logits = self.step()
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - tick
        self.graph_logits = prefix_logits, step_logits

        def replay(prompt: torch.Tensor) -> torch.Tensor:
            self.prompt.copy_(prompt, non_blocking=True)
            prefix.replay()
            for _ in range(self.new_tokens - 1):
                step.replay()
            return self.output

        return replay, {
            "prefill_capture_seconds": prefix_seconds,
            "decode_capture_seconds": decode_seconds,
        }


def measure_requests(
    model: Any, prompts: list[torch.Tensor], args: argparse.Namespace, signature: Sequence[str]
) -> tuple[list[dict[str, Any]], list[torch.Tensor], list[str], int]:
    """Time eager and CUDA Graph requests for every prompt with the model as it is now.

    Returns the per-prompt records, the CUDA Graph greedy traces, the profiled CUDA kernels
    whose names contain one of ``signature`` and the resident GPU memory.
    """
    request = Request(model, prompts[0], args.new_tokens)
    reference = [request.eager(item).clone() for item in prompts]
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    eager = [
        gpu_measure(partial(request.eager, item), args.warmup, args.repetitions) for item in prompts
    ]
    replay, capture = request.graph(prompts[0])
    per_prompt = []
    traces = []
    for index, prompt in enumerate(prompts):
        actual = replay(prompt).clone()
        if int(request.position) != args.prompt_tokens + args.new_tokens - 1:
            raise RuntimeError(
                "A complete request did not advance through every generated position"
            )
        repeat_exact = torch.equal(actual, replay(prompt))
        graph = gpu_measure(partial(replay, prompt), args.warmup, args.repetitions)
        per_prompt.append(
            {
                "eager": eager[index],
                "cuda_graph": graph,
                **capture,
                "greedy_trace_sha256": trace_sha(actual),
                "eager_greedy_trace_sha256": trace_sha(reference[index]),
                "exact_repeated_graph_trace": repeat_exact,
                "exact_graph_trace_vs_eager": torch.equal(reference[index], actual),
                "matching_greedy_tokens": int((reference[index] == actual).sum()),
            }
        )
        traces.append(actual.cpu())
    del replay
    request.graph_logits = None
    kernels: list[str] = []
    if signature:
        kernels = cuda_kernels(partial(request.eager, prompts[0]))
        missing = [name for name in signature if not any(name in item for item in kernels)]
        if missing:
            raise RuntimeError(f"The profiler saw no signed CUDA kernel named like {missing}")
        kernels = [item for item in kernels if any(name in item for name in signature)]
    del request
    gc.collect()
    torch.cuda.empty_cache()
    return per_prompt, traces, kernels, resident


def fp16_agreement(
    per_prompt: list[dict[str, Any]], traces: list[torch.Tensor], fp16: list[torch.Tensor]
) -> dict[str, int]:
    """Compare each prompt's CUDA Graph greedy tokens with FP16's and add the counts."""
    total = {"matching_tokens": 0, "matching_prefix_tokens": 0, "generated_tokens": 0}
    exact = 0
    for record, trace, reference in zip(per_prompt, traces, fp16, strict=True):
        tokens, expected = trace.tolist(), reference.tolist()
        matching = sum(a == b for a, b in zip(tokens, expected, strict=True))
        prefix = next(
            (i for i, (a, b) in enumerate(zip(tokens, expected, strict=True)) if a != b),
            len(tokens),
        )
        record["fp16_matching_greedy_tokens"] = matching
        record["fp16_matching_greedy_prefix_tokens"] = prefix
        record["exact_fp16_greedy_trace"] = tokens == expected
        total["matching_tokens"] += matching
        total["matching_prefix_tokens"] += prefix
        total["generated_tokens"] += len(tokens)
        exact += tokens == expected
    return {**total, "exact_prompts": exact, "prompts": len(per_prompt)}


def result_row(
    args: argparse.Namespace,
    fingerprint: str,
    code: str,
    method: str,
    per_prompt: list[dict[str, Any]],
    resident: int,
    setup: float | None,
    linears: int,
) -> dict[str, Any]:
    """Build one method's record.

    ``inference_metrics`` and ``timing_modes`` hold the first prompt's timings, the eager one in
    ``inference_metrics`` as in the recorded run. ``per_prompt`` holds every prompt's eager and
    CUDA Graph timings.
    """
    is_fp = method == "FP16"
    eager = per_prompt[0]["eager"]
    quant = None if is_fp else 8
    backend, proof = BACKENDS[method]
    shape = f"{args.prompt_tokens}x{args.new_tokens}"
    return {
        "run_id": f"{Path(args.model).name}_request_{shape}_{method}",
        "method_id": method,
        "execution_kind": "fp_reference" if is_fp else "real_int8",
        "status": "completed",
        "model_id": args.model,
        "model_revision": args.revision,
        "code_revision": code,
        "seed": args.seed,
        "evaluation_split": "not_applicable",
        "data_fingerprint": fingerprint,
        "quantization": {
            "weight_bits": quant,
            "activation_bits": quant,
            "weight_granularity": None if is_fp else "per_tensor",
            "activation_granularity": None if is_fp else "per_tensor",
            "scale_mode": None if is_fp else "dynamic",
            "module_coverage_path": None if is_fp else args.output.name,
            "qkv_output_quantization": None if is_fp else True,
        },
        "alpha": None if is_fp else ALPHA,
        "calibration_total_seconds": setup,
        "inference_metrics": {
            "backend": backend,
            "scope": "end_to_end_generation",
            **eager,
            "tokens_per_second": args.new_tokens * 1000 / eager["latency_ms_median"],
            "proof_of_integer_backend_path": proof,
            "resident_gpu_allocated_bytes": resident,
        },
        "peak_gpu_allocated_bytes": eager["peak_gpu_allocated_bytes"],
        "peak_gpu_reserved_bytes": eager["peak_gpu_reserved_bytes"],
        "timing_modes": {mode: per_prompt[0][mode] for mode in ("eager", "cuda_graph")},
        "transformed_linears": linears,
        "evidence_paths": [args.output.name],
        "per_prompt": per_prompt,
        "distinct_replayed_prompt_traces": len({row["greedy_trace_sha256"] for row in per_prompt}),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over prompts of the per-prompt median latencies, speedups and FP16 agreement."""
    latency = {
        mode: {
            row["method_id"]: median(item[mode]["latency_ms_median"] for item in row["per_prompt"])
            for row in records
        }
        for mode in ("cuda_graph", "eager")
    }
    graph = latency["cuda_graph"]
    return {
        "cuda_graph_latency_ms_median_over_prompts": graph,
        "eager_latency_ms_median_over_prompts": latency["eager"],
        "fp16_over_method_cuda_graph": {
            method: graph["FP16"] / value for method, value in graph.items()
        },
        "legacy_int8_over_fused_cuda_graph": (
            graph["SQ_INT8_LEGACY"] / graph["SQ_INT8_FUSED_REQUEST"]
        ),
        "greedy_agreement_with_fp16": {
            row["method_id"]: row["fp16_greedy_agreement"] for row in records
        },
    }


def tokenize_file(tokenizer: Any, path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )
    return list(encoded["input_ids"])


def load_model(model_id: str, revision: str) -> Any:
    """Load the FP16 checkpoint with eager attention on the first CUDA device."""
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float16,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    model = model.to("cuda").eval().requires_grad_(False)
    if next(model.parameters()).dtype != torch.float16:
        raise RuntimeError("The model did not load in FP16")
    return model


def source_digests() -> dict[str, str]:
    """SHA-256 of this script and of every module of sqbudget.int8."""
    package = Path(sqbudget.int8.__file__).parent
    files = {"benchmarks/int8_request.py": Path(__file__)}
    for name in (
        "__init__.py",
        "linear.py",
        "fused.py",
        "gemv.py",
        "gemv_inline.py",
        "epilogue.py",
    ):
        files[f"sqbudget/int8/{name}"] = package / name
    return {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}


def environment() -> dict[str, Any]:
    gpu = torch.cuda.get_device_properties(0)
    return {
        "gpu": gpu.name,
        "sm": [gpu.major, gpu.minor],
        "gpu_memory_bytes": gpu.total_memory,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "python": platform.python_version(),
    }


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--prompt-file", type=Path, required=True, help="UTF-8 prompt text")
    parser.add_argument(
        "--calibration-file", type=Path, required=True, help="UTF-8 text for SmoothQuant scales"
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON record to write")
    parser.add_argument(
        "--model", default="facebook/opt-6.7b", help="OPT model id on the Hugging Face Hub"
    )
    parser.add_argument("--revision", help="model revision, pinned by default for OPT models")
    parser.add_argument("--prompt-tokens", type=int, default=1536)
    parser.add_argument("--prompts", type=int, default=1, help="consecutive prompt windows")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--calibration-windows", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="calibration window sampling")
    parser.add_argument("--decode", choices=("separate", "inline"), default="separate")
    args = parser.parse_args()
    if args.revision is None:
        args.revision = PINNED_REVISIONS.get(args.model)
        if args.revision is None:
            parser.error(f"no pinned revision for {args.model}, pass --revision")
    if args.prompt_tokens < 2 or args.new_tokens < 2 or args.prompts < 1:
        parser.error("need at least two prompt tokens, two new tokens and one prompt")
    if args.repetitions < 4 or args.warmup < 1 or args.calibration_windows < 1:
        parser.error("need at least 4 repetitions, 1 warmup and 1 calibration window")
    version = tuple(int(part) for part in transformers.__version__.split(".")[:2])
    if version < (4, 56):
        parser.error(f"needs transformers 4.56 or newer, found {transformers.__version__}")
    if not available():
        parser.error(MISSING_KERNELS)
    return parser, args


@torch.inference_mode()
def main() -> None:
    parser, args = parse_args()
    checks = {
        "prefill_signed_tensor_core": check_prefill_kernel(),
        "decode_signed_dp4a": check_decode_kernels(inline=args.decode == "inline"),
    }
    print("Verified signed kernels", checks["prefill_signed_tensor_core"], flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, use_fast=False, trust_remote_code=False
    )
    length = args.prompt_tokens
    prompt_ids = tokenize_file(tokenizer, args.prompt_file)
    if len(prompt_ids) < args.prompts * length:
        parser.error(
            f"{args.prompt_file.name} has {len(prompt_ids)} tokens, "
            f"{args.prompts} prompts of {length} tokens need {args.prompts * length}"
        )
    prompt_ids = prompt_ids[: args.prompts * length]
    prompts = [
        torch.tensor(prompt_ids[i * length : (i + 1) * length], device="cuda")[None, :]
        for i in range(args.prompts)
    ]
    calibration_ids = tokenize_file(tokenizer, args.calibration_file)
    capacity = len(calibration_ids) // length
    if args.calibration_windows > capacity:
        parser.error(
            f"{args.calibration_file.name} holds {capacity} windows of {length} tokens, "
            f"{args.calibration_windows} requested"
        )
    indices = random.Random(args.seed).sample(range(capacity), args.calibration_windows)
    windows = [torch.tensor(calibration_ids[i * length : (i + 1) * length]) for i in indices]

    model = load_model(args.model, args.revision)
    if length + args.new_tokens - 1 > model.config.max_position_embeddings:
        parser.error("the prompt and the generated tokens exceed the model's maximum context")
    smoothing = OPTSmoothing(model)

    sources = source_digests()
    code = digest(sources)
    fingerprint = token_sha(prompt_ids)
    report: dict[str, Any] = {
        "source_sha256": sources,
        "synthetic_checks": checks,
        "records": [],
        "environment": environment(),
        "protocol": {
            "context_tokens": length,
            "measured_tokens_per_call": args.new_tokens,
            "prompts": len(prompts),
            "batch_size": 1,
            "includes_prefix_prefill": True,
            "calibration_windows": len(windows),
            "smoothing_alpha": ALPHA,
            "decode_implementation": args.decode,
            "prompt_source": {
                "file_name": args.prompt_file.name,
                "file_sha256": sha256(args.prompt_file.read_bytes()).hexdigest(),
                "token_sha256": fingerprint,
                "rule": "consecutive windows from the first token, no special tokens",
            },
            "calibration_source": {
                "file_name": args.calibration_file.name,
                "file_sha256": sha256(args.calibration_file.read_bytes()).hexdigest(),
                "window_indices": indices,
                "token_sha256": token_sha([token for item in windows for token in item.tolist()]),
                "rule": "windows of context_tokens tokens sampled without replacement by seed",
            },
            "attention": "eager FP16 attention with an FP16 StaticCache",
            "prefill_logits": "last position for first generated token",
            "timing_includes": (
                "device prompt copy, prefix cache writes, argmax and autoregressive cache updates"
            ),
        },
    }
    fp16_traces: list[torch.Tensor] = []

    def measure(
        method: str, signature: Sequence[str] = (), setup: float | None = None, linears: int = 0
    ) -> None:
        started = now()
        per_prompt, traces, kernels, resident = measure_requests(model, prompts, args, signature)
        if method == "FP16":
            fp16_traces.extend(traces)
        row = result_row(args, fingerprint, code, method, per_prompt, resident, setup, linears)
        row.update(
            started_at_utc=started,
            signed_cuda_kernels=kernels,
            fp16_greedy_agreement=fp16_agreement(per_prompt, traces, fp16_traces),
        )
        report["records"].append(row)
        write(args.output, report)
        print(
            method,
            [
                (
                    item["cuda_graph"]["latency_ms_median"],
                    item["exact_graph_trace_vs_eager"],
                    item["exact_repeated_graph_trace"],
                    item["fp16_matching_greedy_tokens"],
                )
                for item in per_prompt
            ],
            flush=True,
        )

    measure("FP16")
    calibration = smoothing.calibrate(windows)
    tick = time.perf_counter()
    coverage = replace_linears(smoothing, calibration.activation_absmax, ALPHA)
    torch.cuda.synchronize()
    setup = calibration.seconds + time.perf_counter() - tick
    report["coverage"] = coverage
    measure("SQ_INT8_LEGACY", ("gemm_s8",), setup, coverage["replaced_linears_checked"])
    changed = fuse_linears(model)
    install_request_path(model, decode=args.decode)
    dp4a = "_signed_dp4a_gemv" if args.decode == "separate" else "_signed_inline_dp4a"
    measure("SQ_INT8_FUSED_REQUEST", ("_signed_int8_dot_rescale", dp4a), setup, changed)

    report["summary"] = summarize(report["records"])
    write(args.output, report)
    graph = report["summary"]["cuda_graph_latency_ms_median_over_prompts"]
    print("CUDA Graph request latency ms", graph, flush=True)


if __name__ == "__main__":
    main()
