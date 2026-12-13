"""Scale accounting and the two layouts that spend the same budget."""

from __future__ import annotations

import pytest

from sqbudget.budget import (
    OPT_SHAPES,
    Geometry,
    group_name,
    parse_group,
    ranked_layout,
    sort_groups,
    uniform_layout,
)

OPT_13B = Geometry.opt("opt-1.3b")


def test_group_names_round_trip() -> None:
    assert group_name(4, "qkv") == "layers.4.qkv"
    assert parse_group("layers.23.fc1") == (23, "fc1")
    with pytest.raises(ValueError, match="no smoothing group"):
        group_name(0, "fc2")
    with pytest.raises(ValueError, match="not a smoothing group"):
        parse_group("layers.x.qkv")


def test_groups_follow_decoder_order() -> None:
    groups = OPT_13B.groups()
    assert len(groups) == 48
    assert groups[:3] == ["layers.0.qkv", "layers.0.fc1", "layers.1.qkv"]
    assert OPT_13B.groups("fc1")[-1] == "layers.23.fc1"
    assert sort_groups(list(reversed(groups))) == groups


def test_known_checkpoints() -> None:
    assert Geometry.opt("facebook/opt-1.3b") == OPT_13B
    assert (OPT_13B.layers, OPT_13B.hidden, OPT_13B.ffn) == (24, 2048, 8192)
    assert "opt-350m" not in OPT_SHAPES
    with pytest.raises(ValueError, match="unknown OPT model"):
        Geometry.opt("opt-350m")


def test_four_plus_four_budget_matches_the_recorded_runs() -> None:
    budget = OPT_13B.extra_scales(uniform_layout(OPT_13B, 4))
    assert budget.as_record() == {
        "extra_weight_scales": 57_328,
        "extra_activation_scales_per_window": 14_308,
    }


def test_all_fine_budget() -> None:
    budget = OPT_13B.extra_scales(OPT_13B.groups())
    assert (budget.weight_scales, budget.activation_scales_per_window) == (343_968, 85_848)


def test_one_group_of_each_role() -> None:
    qkv = OPT_13B.extra_scales(["layers.0.qkv"])
    fc1 = OPT_13B.extra_scales(["layers.0.fc1"])
    assert (qkv.weight_scales, qkv.activation_scales_per_window) == (3 * 2047, 3 * 2 * 511)
    assert (fc1.weight_scales, fc1.activation_scales_per_window) == (8191, 511)
    plain = Geometry(24, 2048, 8192, quantize_qkv_output=False)
    assert plain.extra_scales(["layers.0.qkv"]).activation_scales_per_window == 3 * 511


def test_budget_ignores_repeats_and_rejects_missing_layers() -> None:
    assert OPT_13B.extra_scales(["layers.1.fc1"] * 3) == OPT_13B.extra_scales(["layers.1.fc1"])
    with pytest.raises(ValueError, match="outside"):
        OPT_13B.extra_scales(["layers.24.qkv"])


def test_uniform_layout_takes_slice_centres() -> None:
    layout = uniform_layout(OPT_13B, 4)
    assert {parse_group(name)[0] for name in layout} == {3, 9, 15, 21}
    assert len(layout) == 8
    assert uniform_layout(OPT_13B, 0) == frozenset()
    with pytest.raises(ValueError, match="cannot choose"):
        uniform_layout(OPT_13B, 25)


def test_ranked_layout_picks_the_best_of_each_role() -> None:
    scores = {name: float(parse_group(name)[0]) for name in Geometry(6, 8, 16).groups()}
    scores["layers.0.fc1"] = 99.0
    layout = ranked_layout(scores, 2)
    assert layout == {"layers.5.qkv", "layers.4.qkv", "layers.0.fc1", "layers.5.fc1"}


def test_ranked_layout_breaks_ties_by_name() -> None:
    scores = dict.fromkeys(Geometry(3, 8, 16).groups(), 1.0)
    assert ranked_layout(scores, 1) == {"layers.0.qkv", "layers.0.fc1"}


def test_geometry_rejects_empty_shapes() -> None:
    with pytest.raises(ValueError, match="positive"):
        Geometry(0, 8, 16)
