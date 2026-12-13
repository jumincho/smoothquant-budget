"""Tests for sqbudget.int8.

The kernel tests need triton and a CUDA GPU with compute capability 8.0 or newer, and are
skipped elsewhere. Each compares a kernel with a plain torch reference: quantize the activation
with one dynamic absmax step (the kernels' granularity, which is per token for a single decode
row), multiply the INT8 values exactly in integers, and rescale to FP16 with the bias.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest

from tests._optional import require

if TYPE_CHECKING:
    import torch
else:
    torch = require("torch")

ROWS, WIDTH, COLUMNS = 37, 256, 384


def test_import_without_gpu() -> None:
    int8 = importlib.import_module("sqbudget.int8")
    assert isinstance(int8.available(), bool)
    assert "Int8Linear" in int8.__all__
    with pytest.raises(AttributeError, match="no attribute"):
        _ = int8.not_a_kernel


@pytest.fixture
def int8() -> ModuleType:
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs compute capability 8.0 or newer")
    return importlib.import_module("sqbudget.int8")


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def activations(rows: int, width: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    x = torch.randn(rows, width, device="cuda", dtype=torch.float16, generator=generator(seed))
    return x * scale


def int8_weight(columns: int, width: int, seed: int) -> torch.Tensor:
    return torch.randint(
        -127, 128, (columns, width), device="cuda", dtype=torch.int8, generator=generator(seed)
    )


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 values and FP16 step with one symmetric absmax step for the whole matrix."""
    step = x.abs().amax().clamp_min(1e-5).div(127)
    return (x / step).round().clamp(-127, 127).to(torch.int8), step


def int_matmul(q: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact INT8 product ``q @ weight.T`` as INT32, computed in INT64 on the CPU."""
    return (q.cpu().long() @ weight.cpu().long().T).to(torch.int32).to(q.device)


def dequantize(
    accum: torch.Tensor,
    step: torch.Tensor,
    weight_steps: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Rescale INT32 accumulators to FP16 with per-group weight steps, in FP32."""
    group_width = accum.shape[1] // weight_steps.numel()
    scale = step.float() * weight_steps.float().repeat_interleave(group_width)
    y = accum.float() * scale
    if bias is not None:
        y = y + bias.float()
    return y.half()


def qdq(y: torch.Tensor) -> torch.Tensor:
    step = y.abs().amax().clamp_min(1e-5).div(127)
    return (y / step).round().mul(step)


def qdq_groups(y: torch.Tensor, groups: int) -> torch.Tensor:
    """Per-group QDQ of ``(rows, groups * width)``, returned as ``(groups, rows, width)``."""
    return torch.stack([qdq(chunk.contiguous()) for chunk in y.chunk(groups, dim=1)])


def reference_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_steps: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    q, step = quantize(x)
    return dequantize(int_matmul(q, weight), step, weight_steps, bias)


def close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(("rows", "scale"), [(37, 1.0), (512, 1.0), (3, 1e-6)])
def test_convert_quantizes_with_zero_padding(int8: ModuleType, rows: int, scale: float) -> None:
    x = activations(rows, WIDTH, 642, scale)
    packed, step = int8.convert(x, rows, WIDTH)
    expected, expected_step = quantize(x)
    assert packed.shape == (1, max(32, (rows + 7) // 8 * 8), WIDTH)
    assert torch.equal(step[0], expected_step)
    assert torch.equal(packed[0, :rows], expected)
    assert torch.count_nonzero(packed[0, rows:]).item() == 0


def test_convert_dequantize_matches_grouped_qdq(int8: ModuleType) -> None:
    x = activations(ROWS, 3 * 128, 11)
    output, steps = int8.convert(x, ROWS, 128, groups=3, dequantize=True)
    assert output.shape == (3, ROWS, 128)
    assert steps.shape == (3,)
    close(output, qdq_groups(x, 3))


def test_rescale_matches_reference(int8: ModuleType) -> None:
    rows = 64
    q = int8_weight(rows, WIDTH, 12)
    weight = int8_weight(COLUMNS, WIDTH, 13)
    step = torch.tensor([0.013], device="cuda", dtype=torch.float16)
    weight_steps = torch.tensor([0.011, 0.017, 0.037], device="cuda", dtype=torch.float16)
    bias = torch.randn(COLUMNS, device="cuda", dtype=torch.float16, generator=generator(14))
    accum = torch._int_mm(q, weight.T)
    assert torch.equal(accum, int_matmul(q, weight))
    close(
        int8.rescale(accum, step, weight_steps, bias, rows),
        dequantize(accum, step, weight_steps, bias),
    )


def linear_layers(int8: ModuleType, count: int, quantize_output: bool) -> list[Any]:
    """Baseline INT8 projections built from seeded random FP16 linears."""
    torch.manual_seed(15)
    layers = []
    for _ in range(count):
        linear = torch.nn.Linear(WIDTH, WIDTH // 2, device="cuda", dtype=torch.float16)
        layers.append(int8.Int8Linear(linear, quantize_output))
    return layers


def test_int8_and_fused_linear_match_reference(int8: ModuleType) -> None:
    (baseline,) = linear_layers(int8, 1, False)
    fused = int8.FusedInt8Linear.from_int8_linear(baseline)
    x = activations(ROWS, WIDTH, 16)
    expected = reference_linear(
        x, baseline.packed_weight, baseline.weight_step.reshape(1), baseline.bias
    )
    close(baseline(x[None]), expected[None])
    close(fused(x[None]), expected[None])


def test_joint_qkv_matches_three_int8_linears(int8: ModuleType) -> None:
    projections = linear_layers(int8, 3, True)
    joint = int8.FusedInt8Linear.joint_qkv(projections)
    x = activations(ROWS, WIDTH, 17)[None]
    for projection, output in zip(projections, joint(x), strict=True):
        assert torch.equal(projection(x), output)
    weight = torch.cat([projection.packed_weight for projection in projections])
    steps = torch.stack([projection.weight_step for projection in projections])
    bias = torch.cat([projection.bias for projection in projections])
    expected = qdq_groups(reference_linear(x[0], weight, steps, bias), 3)
    for output, reference in zip(joint(x), expected, strict=True):
        close(output[0], reference)


def test_epilogue_matches_reference(int8: ModuleType) -> None:
    x = activations(ROWS, WIDTH, 18)
    weight = int8_weight(COLUMNS, WIDTH, 19)
    weight_steps = torch.tensor([0.011, 0.017, 0.037], device="cuda", dtype=torch.float16)
    bias = torch.randn(COLUMNS, device="cuda", dtype=torch.float16, generator=generator(20))
    packed, step = int8.convert(x, ROWS, WIDTH)
    output, kernel = int8.matmul_rescale(packed[0], weight, step, weight_steps, bias, ROWS)
    close(output, reference_linear(x, weight, weight_steps, bias))
    accum = torch._int_mm(packed[0], weight.T)
    assert torch.equal(output, int8.rescale(accum, step, weight_steps, bias, ROWS))
    assert int8.signed_mma_instructions(kernel)


def test_epilogue_linear_matches_reference(int8: ModuleType) -> None:
    (baseline,) = linear_layers(int8, 1, False)
    module = int8.EpilogueInt8Linear.from_int8_linear(baseline)
    x = activations(ROWS, WIDTH, 21)
    expected = reference_linear(
        x, baseline.packed_weight, baseline.weight_step.reshape(1), baseline.bias
    )
    close(module(x[None]), expected[None])


def test_dp4a_gemv_matches_reference(int8: ModuleType) -> None:
    x = activations(1, 768, 22)
    weight = int8_weight(2304, 768, 23)
    weight_steps = torch.tensor([0.004, 0.007, 0.011], device="cuda", dtype=torch.float16)
    bias = torch.randn(2304, device="cuda", dtype=torch.float16, generator=generator(24))
    output, kernel = int8.dp4a_gemv(x, weight, weight_steps, bias)
    close(output, reference_linear(x, weight, weight_steps, bias))
    assert "dp4a.s32.s32" in kernel.asm["ptx"]


@pytest.mark.parametrize("relu", [False, True])
def test_inline_dp4a_gemv_matches_reference(int8: ModuleType, relu: bool) -> None:
    x = activations(1, 768, 25)
    weight = int8_weight(2304, 768, 26)
    weight_steps = torch.tensor([0.004, 0.007, 0.011], device="cuda", dtype=torch.float16)
    bias = torch.randn(2304, device="cuda", dtype=torch.float16, generator=generator(27))
    output, kernel = int8.inline_dp4a_gemv(x, weight, weight_steps, bias, relu=relu)
    expected = reference_linear(x, weight, weight_steps, bias)
    close(output, expected.relu() if relu else expected)
    assert "dp4a.s32.s32" in kernel.asm["ptx"]


def test_single_row_qdq_matches_grouped_qdq(int8: ModuleType) -> None:
    y = activations(1, 3 * 768, 28)
    close(int8.qdq_output(y, 3, 768), qdq_groups(y, 3))


@pytest.mark.parametrize("kind", ["RequestInt8Linear", "InlineRequestInt8Linear"])
def test_request_linears_match_reference(int8: ModuleType, kind: str) -> None:
    projections = linear_layers(int8, 3, True)
    module = getattr(int8, kind).from_fused(int8.FusedInt8Linear.joint_qkv(projections))
    weight = module.packed_weight
    steps, bias = module.weight_steps, module.bias
    for rows in (ROWS, 1):
        x = activations(rows, WIDTH, 29 + rows)
        expected = qdq_groups(reference_linear(x, weight, steps, bias), 3)
        for output, reference in zip(module(x[None]), expected, strict=True):
            close(output[0], reference)


@pytest.mark.parametrize("decode", ["separate", "inline"])
def test_fused_opt_matches_baseline_int8(int8: ModuleType, decode: str) -> None:
    transformers = require("transformers")
    torch.manual_seed(30)
    config = transformers.OPTConfig(
        vocab_size=128,
        hidden_size=64,
        ffn_dim=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
    )
    model = transformers.OPTForCausalLM(config).to("cuda", torch.float16)
    model = model.eval().requires_grad_(False)
    prompt = torch.randint(0, 128, (1, 24), device="cuda", generator=generator(31))
    windows = [
        torch.randint(0, 128, (24,), generator=torch.Generator().manual_seed(i)) for i in range(4)
    ]
    with torch.inference_mode():
        smoothing = int8.OPTSmoothing(model)
        calibration = smoothing.calibrate(windows)
        coverage = int8.replace_linears(smoothing, calibration.activation_absmax)
        assert coverage["replaced_linears_checked"] == 12
        assert coverage["unchanged_fp_linears"] == ["lm_head"]
        baseline_prompt = model(input_ids=prompt, use_cache=False).logits
        baseline_token = model(input_ids=prompt[:, :1], use_cache=False).logits
        assert int8.fuse_linears(model) == 12
        int8.install_request_path(model, decode=decode)
        assert torch.equal(model(input_ids=prompt, use_cache=False).logits, baseline_prompt)
        close(model(input_ids=prompt[:, :1], use_cache=False).logits, baseline_token)
