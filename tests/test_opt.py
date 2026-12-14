"""SmoothQuant folding, quantized evaluation and block ranking on a tiny random OPT model."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pytest

from tests._optional import require

if TYPE_CHECKING:
    import torch
else:
    torch = require("torch")
transformers = require("transformers")

from sqbudget.budget import Geometry  # noqa: E402
from sqbudget.data import Window  # noqa: E402
from sqbudget.methods import METHODS, GroupSetting, plan  # noqa: E402
from sqbudget.opt import OPTQuantizer, summarize_losses  # noqa: E402
from sqbudget.quant import QuantizedLinear  # noqa: E402
from sqbudget.ranking import rank_groups  # noqa: E402
from sqbudget.records import run_record  # noqa: E402
from sqbudget.stats import compare  # noqa: E402

LENGTH = 16


@pytest.fixture(scope="module")
def model() -> Any:
    torch.manual_seed(0)
    config = transformers.OPTConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        ffn_dim=64,
        num_attention_heads=4,
        max_position_embeddings=64,
        word_embed_proj_dim=32,
        do_layer_norm_before=True,
    )
    loaded = transformers.OPTForCausalLM(config).eval()
    with torch.no_grad():
        # Give a few channels large activations, like the outliers that SmoothQuant targets.
        for layer in loaded.model.decoder.layers:
            for norm in (layer.self_attn_layer_norm, layer.final_layer_norm):
                norm.weight[:3] = 12.0
                norm.bias.normal_(0, 0.5)
    return loaded


@pytest.fixture(scope="module")
def windows() -> list[Window]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(4, 64, (6, LENGTH), generator=generator)
    return [
        Window(f"c4-en-val:doc{i // 2}:{i % 2}", tuple(row.tolist())) for i, row in enumerate(ids)
    ]


@pytest.fixture(scope="module")
def quantizer(model: Any) -> OPTQuantizer:
    return OPTQuantizer(model, window_length=LENGTH)


def logits(model: Any, window: Window) -> torch.Tensor:
    with torch.no_grad():
        out: torch.Tensor = model(input_ids=torch.tensor([window.tokens]), use_cache=False).logits
    return out


def test_geometry_and_groups(quantizer: OPTQuantizer) -> None:
    assert quantizer.geometry == Geometry(2, 32, 64, LENGTH)
    assert list(quantizer.groups) == [
        "layers.0.qkv",
        "layers.0.fc1",
        "layers.1.qkv",
        "layers.1.fc1",
    ]


def test_rejects_other_models() -> None:
    with pytest.raises(ValueError, match="OPT"):
        OPTQuantizer(torch.nn.Linear(2, 2))


@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_fold_without_quantization_is_exact(
    quantizer: OPTQuantizer, windows: list[Window], shift: float
) -> None:
    calibration = quantizer.calibrate(windows)
    report = quantizer.check_fold(windows[0], calibration, GroupSetting(0.7, shift=shift))
    assert report["relative_l2"] < 1e-5
    assert report["top1_agreement"] == 1.0
    assert report["restored_exactly"] == 1.0


def test_apply_restores_the_original_modules(
    quantizer: OPTQuantizer, model: Any, windows: list[Window]
) -> None:
    before = logits(model, windows[0])
    calibration = quantizer.calibrate(windows)
    chosen = plan(
        "ranked", quantizer.geometry, per_role=1, scores=dict.fromkeys(quantizer.groups, 1.0)
    )
    layer = model.model.decoder.layers[0]
    with quantizer.apply(chosen.recipe, calibration):
        assert isinstance(layer.fc1, QuantizedLinear)
        assert isinstance(layer.fc2, QuantizedLinear)
        quantized = logits(model, windows[0])
        with pytest.raises(RuntimeError, match="nested"), quantizer.apply({}):
            pass
    layer = model.model.decoder.layers[0]  # read again now that the context has restored it
    assert isinstance(layer.fc1, torch.nn.Linear)
    assert torch.equal(logits(model, windows[0]), before)
    assert not torch.equal(quantized, before)


def test_fine_groups_get_fine_steps(
    quantizer: OPTQuantizer, model: Any, windows: list[Window]
) -> None:
    calibration = quantizer.calibrate(windows)
    chosen = plan("fine-all", quantizer.geometry)
    with quantizer.apply(chosen.recipe, calibration):
        layer = model.model.decoder.layers[1]
        assert layer.self_attn.q_proj.granularity.weight == "per_channel"
        assert layer.self_attn.q_proj.quantize_output
        assert layer.self_attn.out_proj.granularity.weight == "per_tensor"


def test_evaluate_matches_cross_entropy(
    quantizer: OPTQuantizer, model: Any, windows: list[Window]
) -> None:
    losses = quantizer.evaluate(windows[:2])
    full = logits(model, windows[0])[0, :-1]
    targets = torch.tensor(windows[0].tokens[1:])
    expected = torch.nn.functional.cross_entropy(full, targets, reduction="sum")
    assert losses[0]["nll_sum"] == pytest.approx(float(expected), rel=1e-5)
    assert losses[0]["valid_target_count"] == LENGTH - 1
    summary = summarize_losses(losses)
    assert summary["ppl"] == pytest.approx(math.exp(summary["mean_nll"]))


def test_every_method_runs(quantizer: OPTQuantizer, windows: list[Window]) -> None:
    calibration = quantizer.calibrate(windows)
    scores = rank_groups(
        quantizer,
        calibration,
        windows[:4],
        plan("shifted", quantizer.geometry).recipe,
        batch_size=2,
    )
    records = {}
    for method in METHODS:
        chosen = plan(method, quantizer.geometry, per_role=1, scores=scores)
        with quantizer.apply(chosen.recipe, calibration, chosen.quantize):
            losses = quantizer.evaluate(windows)
        records[method] = run_record(
            method=method,
            model="tiny-opt",
            revision=None,
            seed=0,
            fine_groups=sorted(chosen.fine_groups),
            budget=quantizer.geometry.extra_scales(chosen.fine_groups),
            data={},
            losses=losses,
        )
        assert math.isfinite(records[method]["ppl"])
    assert records["fp16"]["extra_weight_scales"] == 0
    assert len(records["fine-all"]["fine_groups"]) == 4
    assert len(records["ranked"]["fine_groups"]) == 2
    result = compare([(records["ranked"], records["uniform"])], repetitions=200)
    assert result.documents == 3


def test_rank_groups_scores_every_group(quantizer: OPTQuantizer, windows: list[Window]) -> None:
    calibration = quantizer.calibrate(windows)
    recipe = plan("shifted", quantizer.geometry).recipe
    scores = rank_groups(quantizer, calibration, windows[:4], recipe, batch_size=2)
    assert list(scores) == list(quantizer.groups)
    assert all(math.isfinite(value) for value in scores.values())
    again = rank_groups(quantizer, calibration, windows[:4], recipe, batch_size=4)
    for name, value in scores.items():
        assert again[name] == pytest.approx(value, rel=1e-3, abs=1e-6)
