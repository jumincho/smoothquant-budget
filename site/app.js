// Wires the page together. Every measured number comes from findings.json, which the build
// copies from results/findings.json, so the page cannot drift from the recorded evidence.

import { barRows, columnChart, dotRows, intervalRows, lineChart, setupTooltip } from "./charts.js";
import { createHero } from "./hero.js";
import { fill, STRINGS } from "./i18n.js";
import { alphaDemo, extraScales, groupName, ramp, ROLES, smoothedProduct, sortGroups, uniformLayout } from "./lib.js";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const BLUE = "#338ced";
const ORANGE = "#e76624";
const MUTED = "#4a4a4a";
const SCORE_RAMP = ["#22303f", "#1b64be", "#6aabf1", "#cce3fd"];
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// The page starts in English. A language picked with the switch is kept under this page's own
// key. The demos on this site used to share the key "lang", which is no longer read.
const LANG_KEY = "smoothquant-budget.language";
let lang = savedLanguage() ?? "en";
const t = (key, values) => fill(STRINGS[lang][key] ?? key, values);
const locale = () => (lang === "ko" ? "ko-KR" : "en-US");

const number = (value, digits = 0) =>
  new Intl.NumberFormat(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
const signed = (value, digits) => (value < 0 ? "−" : value > 0 ? "+" : "") + number(Math.abs(value), digits);

let findings = null;
let hero = null;
const state = { alpha: 0.5, layout: "ranked", seed: "42", fine: new Set() };
const demo = alphaDemo();
const sweep = Array.from({ length: 21 }, (_, i) => smoothedProduct(demo.x, demo.w, i / 20));
const curve = sweep.map((result, i) => ({ x: i / 20, y: result.error }));
const topX = Math.max(...sweep.flatMap((r) => [...r.activationRange]));
const topW = Math.max(...sweep.flatMap((r) => [...r.weightRange]));

// ------------------------------------------------------------------ language

function savedLanguage() {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    return saved === "ko" || saved === "en" ? saved : null;
  } catch {
    return null;
  }
}

function applyLanguage() {
  document.documentElement.lang = lang;
  for (const el of $$("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  $("#lang").textContent = t("switchTo");
  $("#lang").lang = lang === "en" ? "ko" : "en";
  relabelPlay();
  if (findings) render();
}

$("#lang").addEventListener("click", () => {
  lang = lang === "en" ? "ko" : "en";
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // Storage can be off in private windows. The choice then lasts for this visit only.
  }
  applyLanguage();
});

function relabelPlay() {
  const play = $("#hero-play");
  play.textContent = t(play.dataset.playing === "true" ? "heroPause" : "heroPlay");
  play.setAttribute("aria-pressed", String(play.dataset.playing !== "true"));
}

// ------------------------------------------------------------------ hero

function setupHero() {
  const play = $("#hero-play");
  play.addEventListener("relabel", relabelPlay);
  hero = createHero({
    canvas: $("#hero"),
    tabs: $$(".screen__tabs [data-state]"),
    play,
    reducedMotion,
    onState: (name, stats) => {
      $("#hero-error").textContent = `${number(stats.error * 100, 1)}%`;
      $("#hero-levels").textContent = number(stats.levels);
      const label = { fp16: "heroFp16", naive: "heroNaive", smooth: "heroSmooth" }[name];
      $("#hero").setAttribute("aria-label", `${t(label)}. ${t("heroCaption")} ${t("heroError")} ${$("#hero-error").textContent}.`);
    },
  });
}

function renderStats() {
  const f = findings;
  const values = {
    gap: t("statGapValue", { gap: number(f.reproduction.gap_recovered_percent, 1) }),
    rank: t("statRankValue", { change: signed(f.c4_shard3.ranked_vs_uniform.ppl_change_percent, 2) }),
    share: t("statShareValue", { share: number(f.c4_shard3.share_of_fine_gain_percent["ranked-8"], 0) }),
    speed: t("statSpeedValue", { speedup: number(f.int8_latency.speedup_over_fp16, 2) }),
  };
  for (const el of $$("[data-stat]")) el.textContent = values[el.dataset.stat];
  $('[data-stat-note="rank"]').textContent = t("statRankNote", { docs: number(f.c4_shard3.documents) });
}

// ------------------------------------------------------------------ alpha

function renderAlpha() {
  const result = sweep[Math.round(state.alpha * 20)];
  $("#alpha-value").textContent = state.alpha.toFixed(2);
  $("#alpha-error").textContent = `${number(result.error * 100, 2)}%`;
  $("#alpha-plain").textContent = t("alphaPlain", { plain: number(demo.plain * 100, 1) });
  const loud = new Set(demo.outliers);
  const common = { label: t("channel"), summary: t("showTable"), headers: [t("channel"), t("range")], highlight: loud };
  columnChart($("#chart-act"), {
    ...common,
    title: t("actTitle"),
    note: t("actNote"),
    values: result.activationRange,
    max: topX,
    color: { base: "#1b64be", highlight: BLUE },
    format: (v) => number(v, 1),
  });
  columnChart($("#chart-w"), {
    ...common,
    title: t("wTitle"),
    note: t("wNote"),
    values: result.weightRange,
    max: topW,
    color: { base: "#b8443f", highlight: "#eb6263" },
    format: (v) => number(v, 2),
  });
  lineChart($("#chart-curve"), {
    title: t("curveTitle"),
    note: t("curveNote"),
    points: curve,
    current: state.alpha,
    references: [{ x: 0.5, label: "0.5" }, { x: 0.7, label: "0.7" }],
    color: BLUE,
    xLabel: "α",
    format: (v) => `${number(v * 100, 2)}%`,
    summary: t("showTable"),
    headers: ["α", t("error")],
  });
}

$("#alpha").addEventListener("input", (event) => {
  state.alpha = Number(event.target.value);
  renderAlpha();
});

// ------------------------------------------------------------------ budget map

const geometry = () => ({
  layers: findings.budget.layers,
  hidden: findings.budget.hidden,
  ffn: findings.budget.ffn,
  windowLength: findings.budget.window_length,
});

function layoutGroups(layout) {
  if (layout === "none") return [];
  if (layout === "uniform") return uniformLayout(geometry(), findings.ranking.per_role);
  if (layout === "ranked") return findings.ranking.seeds[state.seed].ranked;
  if (layout === "all") return sortGroups(Object.keys(findings.ranking.seeds[state.seed].scores));
  return sortGroups(state.fine);
}

function buildMap() {
  const grid = $("#map-grid");
  const layers = findings.budget.layers;
  const parts = [];
  for (const role of ROLES) {
    parts.push(`<span class="map__role">${role === "qkv" ? "QKV" : "FC1"}</span>`);
    for (let layer = 0; layer < layers; layer += 1) {
      parts.push(`<button type="button" class="cell" data-group="${groupName(layer, role)}" aria-pressed="false"></button>`);
    }
  }
  parts.push("<span></span>");
  for (let layer = 0; layer < layers; layer += 1) parts.push(`<span class="map__axis">${layer % 3 === 0 ? layer : ""}</span>`);
  grid.innerHTML = parts.join("");
  grid.addEventListener("click", (event) => {
    const cell = event.target.closest(".cell");
    if (!cell) return;
    const fine = new Set(layoutGroups(state.layout));
    if (fine.has(cell.dataset.group)) fine.delete(cell.dataset.group);
    else fine.add(cell.dataset.group);
    state.fine = fine;
    state.layout = matchLayout(fine);
    renderBudget(false);
  });
}

// A hand-made layout that equals a recorded one is shown as that one.
function matchLayout(fine) {
  const key = (names) => sortGroups(names).join(",");
  for (const layout of ["none", "uniform", "ranked", "all"]) {
    if (key(layoutGroups(layout)) === key(fine)) return layout;
  }
  return "custom";
}

function scoreColours(scores) {
  const values = Object.values(scores).map((v) => Math.log10(Math.max(v, 1e-6)));
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return Object.fromEntries(Object.entries(scores).map(([name, v]) => [name, ramp(SCORE_RAMP, (Math.log10(Math.max(v, 1e-6)) - lo) / (hi - lo))]));
}

function rankWithinRole(scores, name) {
  const role = name.split(".")[2];
  const names = Object.keys(scores).filter((n) => n.endsWith(`.${role}`));
  names.sort((a, b) => scores[b] - scores[a] || (a < b ? -1 : 1));
  return names.indexOf(name) + 1;
}

function renderBudget(animate = true) {
  const scores = findings.ranking.seeds[state.seed].scores;
  const colours = scoreColours(scores);
  const fine = new Set(state.layout === "custom" ? state.fine : layoutGroups(state.layout));
  state.fine = fine;
  $$("#layouts [data-layout]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.layout === state.layout)));
  $$("#seeds [data-seed]").forEach((b) => {
    b.setAttribute("aria-checked", String(b.dataset.seed === state.seed));
    b.textContent = b.dataset.seed;
  });

  let order = 0;
  for (const cell of $$("#map-grid .cell")) {
    const name = cell.dataset.group;
    const [, layer, role] = name.split(".");
    const roleName = role === "qkv" ? "QKV" : "FC1";
    const on = fine.has(name);
    cell.style.setProperty("--fill", colours[name]);
    cell.style.setProperty("--delay", animate && on && !reducedMotion ? `${(order += 1) * 45}ms` : "0ms");
    cell.setAttribute("aria-pressed", String(on));
    const lines = [
      t("mapCell", { layer, role: roleName }),
      t("mapScore", { score: number(scores[name], 5) }),
      t("mapRank", { rank: rankWithinRole(scores, name), role: roleName }),
      t(on ? "mapFine" : "mapCoarse"),
    ];
    cell.dataset.tip = lines.join("\n");
    cell.setAttribute("aria-label", lines.join(", "));
  }

  const used = extraScales(geometry(), fine);
  const all = findings.budget.all_fine;
  const share = (100 * used.weight) / all.extra_weight_scales;
  $("#budget-weights").textContent = number(used.weight);
  $("#budget-acts").textContent = number(used.activation);
  $("#budget-bar").style.setProperty("--fill", `${share}%`);
  $("#budget-bar").setAttribute("aria-valuenow", share.toFixed(1));
  $("#budget-groups").textContent = t("budgetGroups", { count: fine.size });
  $("#budget-share").textContent = t("budgetShare", { share: number(share, 1) });

  renderLadder();
  renderShare();
}

const LADDER = [
  ["smoothquant", "methodSmoothquant", null],
  ["shifted", "methodShifted", "none"],
  ["uniform-8", "methodUniform", "uniform"],
  ["ranked-8", "methodRanked", "ranked"],
  ["fine-48", "methodFine", "all"],
];

function renderLadder() {
  const methods = findings.c4_shard3.methods;
  const custom = state.layout === "custom";
  const rows = LADDER.map(([key, label, layout]) => ({
    label: t(label),
    value: methods[key].ppl[state.seed],
    highlight: custom ? undefined : layout === state.layout,
    tip: [
      `PPL ${number(methods[key].ppl[state.seed], 3)}`,
      `${t("budgetWeights")} ${number(methods[key].extra_weight_scales)}`,
      layout === state.layout ? t("resultCurrent") : null,
    ],
  }));
  dotRows($("#chart-ladder"), {
    title: t("resultTitle", { seed: state.seed }),
    note: custom ? t("resultCustom") : t("resultNote", { docs: number(findings.c4_shard3.documents) }),
    rows,
    domain: [18, 18.4],
    color: BLUE,
    mutedColor: MUTED,
    format: (v, axis) => number(v, axis ? 1 : 3),
    summary: t("showTable"),
    headers: ["", "PPL"],
  });
}

function renderShare() {
  const share = findings.c4_shard3.share_of_fine_gain_percent;
  const rows = [
    ["uniform-8", "methodUniform", "uniform"],
    ["ranked-8", "methodRanked", "ranked"],
  ].map(([key, label, layout]) => ({
    label: t(label),
    value: share[key],
    color: BLUE,
    muted: ["uniform", "ranked"].includes(state.layout) && state.layout !== layout,
  }));
  barRows($("#chart-share"), {
    title: t("shareTitle"),
    note: t("shareNote"),
    rows,
    max: 100,
    format: (v) => `${number(v, 1)}%`,
    summary: t("showTable"),
    headers: ["", "%"],
  });
}

$("#layouts").addEventListener("click", (event) => {
  const button = event.target.closest("[data-layout]");
  if (!button) return;
  state.layout = button.dataset.layout;
  renderBudget();
});

$("#seeds").addEventListener("click", (event) => {
  const button = event.target.closest("[data-seed]");
  if (!button) return;
  state.seed = button.dataset.seed;
  if (state.layout === "custom") state.layout = matchLayout(state.fine);
  renderBudget();
});

// ------------------------------------------------------------------ results

function renderReproduction() {
  const r = findings.reproduction;
  dotRows($("#chart-repro"), {
    title: t("reproTitle"),
    note: t("reproNote", { windows: number(r.windows), targets: number(r.targets) }),
    rows: [
      { label: t("reproFp16"), value: r.methods.fp16.ppl, color: "#9c9c9c" },
      { label: t("reproNaive"), value: r.methods["naive-w8a8"].ppl, color: ORANGE },
      { label: t("reproSmooth"), value: r.methods.smoothquant.ppl, color: BLUE },
    ],
    domain: [17, 19.5],
    color: BLUE,
    format: (v, axis) => number(v, axis ? 1 : 3),
    summary: t("showTable"),
    headers: ["", "PPL"],
  });
}

function layoutName(id) {
  const [kind, k] = id.split("-");
  return t({ ranked: "nameRanked", uniform: "nameUniform", range: "nameRange" }[kind], { k });
}

function dataName(study) {
  return study === "pg19" ? t("dataPg19") : t("dataC4", { n: study.replace("c4-shard", "") });
}

function renderForest() {
  const headline = { ...findings.c4_shard3.ranked_vs_uniform, study: "c4-shard3", candidate: "ranked-8", baseline: "uniform-8", quantizer: "simulated" };
  const rows = [headline, ...findings.confirmations].map((c) => {
    const [low, high] = c.ci95;
    return {
      same: c.candidate.split("-")[1] === c.baseline.split("-")[1],
      label: t("forestRow", { data: dataName(c.study), candidate: layoutName(c.candidate), baseline: layoutName(c.baseline) }),
      delta: c.delta_nll,
      low,
      high,
      color: c.quantizer === "int8" ? ORANGE : BLUE,
      tip: [
        t(c.quantizer === "int8" ? "forestReal" : "forestSimulated"),
        t("forestDelta", { delta: signed(c.delta_nll, 5) }),
        t("forestInterval", { low: signed(low, 5), high: signed(high, 5) }),
        t("forestPpl", { change: signed(c.ppl_change_percent, 3) }),
        t("forestDocs", { docs: number(c.documents) }),
      ],
    };
  });
  intervalRows($("#chart-forest"), {
    title: t("forestTitle"),
    note: t("forestNote"),
    sections: [
      { title: t("forestSame"), rows: rows.filter((r) => r.same) },
      { title: t("forestFewer"), rows: rows.filter((r) => !r.same) },
    ],
    legend: [
      { label: t("forestSimulated"), color: BLUE },
      { label: t("forestReal"), color: ORANGE },
      { label: t("forestMargin"), dash: true },
    ],
    margin: 0.001,
    marginLabel: "+0.001",
    format: (v, axis) => signed(v, axis ? 3 : 5),
    summary: t("showTable"),
    headers: ["", "Δ", "2.5%", "97.5%"],
  });
}

function renderServing() {
  const s = findings.int8_latency;
  const rows = [
    ["fp16", "latencyFp16"],
    ["int8-torch", "latencyTorch"],
    ["int8-triton", "latencyTriton"],
  ].map(([key, label]) => ({
    label: t(label),
    value: s.methods[key].latency_ms,
    color: BLUE,
    tip: [s.methods[key].backend, `CUDA Graph ${t("ms", { value: number(s.methods[key].latency_ms, 1) })}`, `Eager ${t("ms", { value: number(s.methods[key].latency_ms_eager, 1) })}`],
  }));
  barRows($("#chart-latency"), {
    title: t("latencyTitle"),
    note: t("latencyNote"),
    rows,
    format: (v) => t("ms", { value: number(v, 0) }),
    summary: t("showTable"),
    headers: ["", "ms"],
  });
  const gb = (bytes) => number(bytes / 1e9, 2);
  $("#memory-value").textContent = t("memoryValue", { fp16: gb(s.methods.fp16.peak_gpu_bytes), int8: gb(s.methods["int8-triton"].peak_gpu_bytes) });
  $("#memory-note").textContent = t("memoryNote", { saving: number(s.memory_saving_percent, 1) });
  $("#ppl-value").textContent = t("pplValue", { fp16: number(s.methods.fp16.ppl, 3), int8: number(s.methods["int8-triton"].ppl, 3) });
}

// ------------------------------------------------------------------ reproduce

function setupCopy() {
  for (const pre of $$(".steps pre")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.dataset.i18n = "copy";
    button.textContent = t("copy");
    button.addEventListener("click", async () => {
      await navigator.clipboard.writeText($("code", pre).textContent);
      button.textContent = t("copied");
      setTimeout(() => (button.textContent = t("copy")), 1600);
    });
    pre.append(button);
  }
}

// ------------------------------------------------------------------ start

function render() {
  renderStats();
  hero?.refresh();
  renderAlpha();
  renderBudget(false);
  renderReproduction();
  renderForest();
  renderServing();
}

async function start() {
  setupTooltip($("#tip"));
  setupCopy();
  setupHero();
  applyLanguage();
  try {
    const response = await fetch("findings.json");
    if (!response.ok) throw new Error(response.statusText);
    findings = await response.json();
  } catch {
    $("#status").dataset.i18n = "loadFailed";
    $("#status").textContent = t("loadFailed");
    return;
  }
  $("#status").hidden = true;
  buildMap();
  render();
  let width = window.innerWidth;
  let pending = null;
  window.addEventListener("resize", () => {
    if (window.innerWidth === width) return;
    width = window.innerWidth;
    clearTimeout(pending);
    pending = setTimeout(render, 150);
  });
}

start();
