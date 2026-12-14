// The page's budget math and group layouts must agree with the Python package, which the
// recorded findings come from.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as lib from "../lib.js";

const findings = JSON.parse(readFileSync(new URL("../../results/findings.json", import.meta.url), "utf8"));
const geometry = {
  layers: findings.budget.layers,
  hidden: findings.budget.hidden,
  ffn: findings.budget.ffn,
  windowLength: findings.budget.window_length,
};

test("group names round trip", () => {
  assert.deepEqual(lib.parseGroup(lib.groupName(23, "fc1")), { layer: 23, role: "fc1" });
  assert.throws(() => lib.parseGroup("layers.1.out_proj"), /not a group name/);
});

test("the extra scales of every budget match the findings", () => {
  for (const perRole of [2, 3, 4]) {
    const layout = lib.uniformLayout(geometry, perRole);
    const used = lib.extraScales(geometry, layout);
    const recorded = findings.budget.fine_groups[String(perRole * 2)];
    assert.equal(used.weight, recorded.extra_weight_scales);
    assert.equal(used.activation, recorded.extra_activation_scales_per_window);
  }
  const all = lib.extraScales(geometry, lib.groups(geometry));
  assert.equal(all.weight, findings.budget.all_fine.extra_weight_scales);
  assert.equal(all.activation, findings.budget.all_fine.extra_activation_scales_per_window);
  assert.throws(() => lib.extraScales(geometry, ["layers.24.qkv"]), /outside/);
});

test("the evenly spaced layout is layers 3, 9, 15 and 21", () => {
  assert.deepEqual(lib.uniformLayout(geometry, findings.ranking.per_role), findings.ranking.uniform);
});

test("the ranked layout follows from the recorded scores for both seeds", () => {
  for (const seed of Object.values(findings.ranking.seeds)) {
    assert.deepEqual(lib.rankedLayout(seed.scores, findings.ranking.per_role), seed.ranked);
  }
});

test("ties in the ranking go to the name that sorts first", () => {
  const scores = { "layers.0.qkv": 1, "layers.1.qkv": 1, "layers.0.fc1": 2, "layers.1.fc1": 1 };
  assert.deepEqual(lib.rankedLayout(scores, 1), ["layers.0.qkv", "layers.0.fc1"]);
});

test("the random numbers are seeded and uniform", () => {
  const a = lib.rng(1);
  const b = lib.rng(1);
  const draws = Array.from({ length: 2000 }, () => a());
  assert.deepEqual(draws.slice(0, 5), Array.from({ length: 5 }, () => b()));
  assert.ok(draws.every((v) => v >= 0 && v < 1));
  const mean = draws.reduce((s, v) => s + v, 0) / draws.length;
  assert.ok(Math.abs(mean - 0.5) < 0.03);
});

test("qdq keeps at most 255 levels and an error of half a step", () => {
  const values = Float64Array.from({ length: 1000 }, (_, i) => Math.sin(i) * 3);
  const max = lib.absmax(values);
  const q = lib.qdq(values, max);
  const step = max / 127;
  assert.ok(new Set(q).size <= 255);
  values.forEach((v, i) => assert.ok(Math.abs(v - q[i]) <= step / 2 + 1e-12));
});

test("smoothing scales follow the SmoothQuant formula", () => {
  const s = lib.smoothScales(Float64Array.of(16, 1), Float64Array.of(1, 4), 0.5);
  assert.ok(Math.abs(s[0] - 4) < 1e-12);
  assert.ok(Math.abs(s[1] - 0.5) < 1e-12);
});

test("smoothing beats plain W8A8 on the simulated matrices, best at alpha 0.5", () => {
  const demo = lib.alphaDemo();
  const errors = [0, 0.25, 0.5, 0.75, 1].map((a) => lib.smoothedProduct(demo.x, demo.w, a).error);
  assert.ok(errors.slice(1, 4).every((e) => e < demo.plain));
  assert.equal(errors.indexOf(Math.min(...errors)), 2);
});

test("SmoothQuant moves the uneven range from the activations to the weights as alpha grows", () => {
  const demo = lib.alphaDemo();
  const sweep = [0, 0.25, 0.5, 0.75, 1].map((a) => lib.smoothedProduct(demo.x, demo.w, a));
  const act = sweep.map((r) => lib.spread(r.activationRange));
  const weight = sweep.map((r) => lib.spread(r.weightRange));
  assert.ok(act.every((v, i) => i === 0 || v < act[i - 1]));
  assert.ok(weight.every((v, i) => i === 0 || v > weight[i - 1]));
  assert.ok(act[0] > 20 && weight[4] > 20);
});

test("the hero's INT8 pictures lose detail without smoothing and keep it with it", () => {
  const outliers = [9, 30, 47];
  const x = lib.simulateActivations({ rows: 24, channels: 64, outliers, gain: 40, seed: 3 });
  const states = lib.heroStates(x, 0.5);
  const naive = lib.quietError(x.values, states.naive, 64, outliers);
  const smooth = lib.quietError(x.values, states.smooth, 64, outliers);
  assert.ok(naive > 0.1);
  assert.ok(smooth < naive / 3);
  assert.ok(states.levels.naive <= 255 && states.levels.smooth <= 255);
});

test("colour ramps interpolate between their stops", () => {
  assert.equal(lib.mix("#000000", "#ffffff", 0.5), "#808080");
  assert.equal(lib.ramp(["#000000", "#ff0000", "#ffffff"], 0), "#000000");
  assert.equal(lib.ramp(["#000000", "#ff0000", "#ffffff"], 0.5), "#ff0000");
  assert.equal(lib.ramp(["#000000", "#ff0000", "#ffffff"], 2), "#ffffff");
});
