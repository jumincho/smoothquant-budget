"""Simulated INT8 quantizers and the fold modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests._optional import require

if TYPE_CHECKING:
    import torch
else:
    torch = require("torch")

from sqbudget.quant import (
    COARSE,
    FINE,
    FoldedLayerNorm,
    QuantizedLinear,
    corrected_bias,
    qdq,
)


def test_qdq_puts_values_on_the_absmax_grid() -> None:
    x = torch.tensor([-2.0, -0.5, 0.3, 1.0])
    step = 2.0 / 127
    expected = torch.round(x / step) * step
    assert torch.equal(qdq(x), expected)
    assert qdq(x).abs().max() == 2.0


def test_qdq_steps_per_row() -> None:
    x = torch.tensor([[1.0, 0.3], [100.0, 0.3]])
    rows = qdq(x, dim=-1)
    assert rows[0, 1] == pytest.approx(0.3, abs=1 / 127)
    assert qdq(x)[0, 1] == 0.0  # one step for the tensor rounds the small value away


def test_qdq_rejects_odd_widths() -> None:
    with pytest.raises(ValueError, match="bits"):
        qdq(torch.ones(2), bits=9)


def test_per_window_activation_steps_are_independent() -> None:
    layer = QuantizedLinear(torch.eye(2), None, COARSE, window_length=2)
    quiet = torch.tensor([[0.01, 0.02], [0.03, 0.04]])
    loud = quiet * 1000
    both = layer.quantize_activation(torch.cat([quiet, loud]))
    assert torch.equal(both[:2], layer.quantize_activation(quiet))
    assert torch.equal(both[2:], layer.quantize_activation(loud))


def test_fine_layers_use_channel_and_token_steps() -> None:
    weight = torch.tensor([[1.0, 0.001], [100.0, 1.0]])
    coarse = QuantizedLinear(weight, None, COARSE, window_length=1)
    fine = QuantizedLinear(weight, None, FINE, window_length=1)
    assert coarse.weight[0, 0] != 1.0
    assert fine.weight[0, 0] == 1.0
    assert (fine.in_features, fine.out_features) == (2, 2)


def test_quantized_output_is_quantized_again() -> None:
    torch.manual_seed(0)
    layer = QuantizedLinear(torch.randn(4, 4), torch.randn(4), COARSE, 3, quantize_output=True)
    x = torch.randn(1, 3, 4)
    y = layer(x)
    assert torch.equal(y, layer.quantize_activation(y))


def test_fold_with_centre_is_exact() -> None:
    torch.manual_seed(0)
    norm = torch.nn.LayerNorm(6)
    norm.weight.data.uniform_(0.5, 2)
    norm.bias.data.normal_()
    linear = torch.nn.Linear(6, 5)
    x = torch.randn(3, 6)
    scale = torch.rand(6) + 0.5
    center = torch.randn(6)
    folded = FoldedLayerNorm(norm, scale, center)
    expected = linear(norm(x))
    rebuilt = torch.nn.functional.linear(
        folded(x), linear.weight * scale, corrected_bias(linear, center)
    )
    assert torch.allclose(rebuilt, expected, atol=1e-5)
