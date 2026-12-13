// The math behind the demo page, kept free of the DOM so that Node can test it.
//
// Budget counting and the two group layouts follow src/sqbudget/budget.py line by line, and
// the tests check them against results/findings.json. The activation and weight matrices
// below are simulated: seeded random numbers with a few outlier channels, the pattern that
// SmoothQuant was designed for. They illustrate the method and are labelled as simulated on
// the page. Every measured number on the page comes from findings.json instead.

export const ROLES = ["qkv", "fc1"];

export const groupName = (layer, role) => `layers.${layer}.${role}`;

export function parseGroup(name) {
  const match = /^layers\.(\d+)\.(qkv|fc1)$/.exec(name);
  if (!match) throw new Error(`not a group name: ${name}`);
  return { layer: Number(match[1]), role: match[2] };
}

// Extra scales that finer granularity adds to the chosen groups, as in Geometry.extra_scales.
export function extraScales(geometry, fine) {
  const tokens = geometry.windowLength - 1;
  let weight = 0;
  let activation = 0;
  for (const name of new Set(fine)) {
    const { layer, role } = parseGroup(name);
    if (layer >= geometry.layers) throw new Error(`${name} is outside the model`);
    if (role === "qkv") {
      weight += 3 * (geometry.hidden - 1);
      activation += 3 * 2 * tokens;
    } else {
      weight += geometry.ffn - 1;
      activation += tokens;
    }
  }
  return { weight, activation };
}

export function groups(geometry, role) {
  const roles = role ? [role] : ROLES;
  const names = [];
  for (let layer = 0; layer < geometry.layers; layer += 1) {
    for (const r of roles) names.push(groupName(layer, r));
  }
  return names;
}

export function uniformLayout(geometry, perRole) {
  const chosen = [];
  for (const role of ROLES) {
    const names = groups(geometry, role);
    for (let k = 0; k < perRole; k += 1) {
      chosen.push(names[Math.floor(((k + 0.5) * names.length) / perRole)]);
    }
  }
  return sortGroups(chosen);
}

export function rankedLayout(scores, perRole) {
  const chosen = [];
  for (const role of ROLES) {
    const names = Object.keys(scores).filter((name) => parseGroup(name).role === role);
    names.sort((a, b) => scores[b] - scores[a] || (a < b ? -1 : a > b ? 1 : 0));
    chosen.push(...names.slice(0, perRole));
  }
  return sortGroups(chosen);
}

export function sortGroups(names) {
  const key = (name) => {
    const { layer, role } = parseGroup(name);
    return layer * ROLES.length + ROLES.indexOf(role);
  };
  return [...names].sort((a, b) => key(a) - key(b));
}

// ------------------------------------------------------------------ simulated matrices

// A small, fast, seeded generator (mulberry32), so every visitor sees the same matrices.
export function rng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function normal(random) {
  const u = Math.max(random(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

// Activations of shape rows x channels. A few channels carry values about `gain` times larger
// than the rest, and each token row drifts a little, as in the hidden states of OPT.
export function simulateActivations({ rows, channels, outliers, gain = 40, seed = 7 }) {
  const random = rng(seed);
  const values = new Float64Array(rows * channels);
  const loud = new Set(outliers);
  const wave = Array.from({ length: channels }, (_, c) => 0.6 + 0.4 * Math.sin(c * 0.7));
  for (let r = 0; r < rows; r += 1) {
    const drift = 0.25 * Math.sin(r * 0.45);
    for (let c = 0; c < channels; c += 1) {
      const base = wave[c] * normal(random) + drift;
      values[r * channels + c] = loud.has(c) ? gain * (1 + 0.15 * normal(random)) * Math.sign(Math.sin(c + 1)) + base : base;
    }
  }
  return { rows, channels, values };
}

export function simulateWeights({ rows, columns, seed = 11 }) {
  const random = rng(seed);
  const values = new Float64Array(rows * columns);
  for (let i = 0; i < values.length; i += 1) values[i] = 0.05 * normal(random);
  return { rows, columns, values };
}

// The pair of matrices behind the alpha slider, and the error of plain W8A8 on them.
export function alphaDemo() {
  const outliers = [5, 17, 26];
  const x = simulateActivations({ rows: 48, channels: 32, outliers, gain: 40 });
  const w = simulateWeights({ rows: 32, columns: 32 });
  return { x, w, outliers, plain: plainError(x, w) };
}

// Output error of INT8 activations and weights with no smoothing at all.
export function plainError(x, w) {
  return smoothedProduct(x, w, null).error;
}

// Quantize to signed integers and back, with one step for the whole tensor.
export function qdq(values, absmax, bits = 8) {
  const levels = 2 ** (bits - 1) - 1;
  const step = Math.max(absmax, 1e-5) / levels;
  return Float64Array.from(values, (v) => Math.round(v / step) * step);
}

export function absmax(values) {
  let max = 0;
  for (const v of values) max = Math.max(max, Math.abs(v));
  return max;
}

// How unevenly a range is spread over channels: the largest over the median.
export function spread(range) {
  const sorted = [...range].sort((a, b) => a - b);
  return sorted[sorted.length - 1] / Math.max(sorted[Math.floor(sorted.length / 2)], 1e-12);
}

// Largest magnitude of each column of a row-major matrix.
export function columnAbsmax(values, rows, columns) {
  const max = new Float64Array(columns);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) max[c] = Math.max(max[c], Math.abs(values[r * columns + c]));
  }
  return max;
}

export function rowAbsmax(values, rows, columns) {
  const max = new Float64Array(rows);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) max[r] = Math.max(max[r], Math.abs(values[r * columns + c]));
  }
  return max;
}

// SmoothQuant's per-channel scale, s = max|X|^alpha / max|W|^(1 - alpha).
export function smoothScales(xMax, wMax, alpha) {
  return Float64Array.from(xMax, (x, j) => {
    const s = Math.max(x, 1e-5) ** alpha / Math.max(wMax[j], 1e-5) ** (1 - alpha);
    return Math.max(s, 1e-5);
  });
}

// Quantize X / s and s * W with one INT8 step each, multiply, and compare with the exact
// product. Returns the smoothed ranges and the relative error of the output. An alpha of null
// skips smoothing, which is plain W8A8.
export function smoothedProduct(x, w, alpha) {
  const { rows, channels } = x;
  const { columns } = w;
  const s =
    alpha === null
      ? new Float64Array(channels).fill(1)
      : smoothScales(columnAbsmax(x.values, rows, channels), rowAbsmax(w.values, channels, columns), alpha);
  const xs = Float64Array.from(x.values, (v, i) => v / s[i % channels]);
  const ws = Float64Array.from(w.values, (v, i) => v * s[Math.floor(i / columns)]);
  const xq = qdq(xs, absmax(xs));
  const wq = qdq(ws, absmax(ws));
  let error = 0;
  let norm = 0;
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      let exact = 0;
      let quantized = 0;
      for (let k = 0; k < channels; k += 1) {
        exact += x.values[r * channels + k] * w.values[k * columns + c];
        quantized += xq[r * channels + k] * wq[k * columns + c];
      }
      error += (exact - quantized) ** 2;
      norm += exact ** 2;
    }
  }
  return {
    scales: s,
    activationRange: columnAbsmax(xs, rows, channels),
    weightRange: rowAbsmax(ws, channels, columns),
    error: Math.sqrt(error / norm),
  };
}

// The three states of the hero picture: the activations as they are, after INT8 with one
// step for the whole tensor, and after SmoothQuant moved the outliers' range into the weights.
export function heroStates(x, alpha = 0.5, wMax = null) {
  const { rows, channels, values } = x;
  const naive = qdq(values, absmax(values));
  const xMax = columnAbsmax(values, rows, channels);
  const s = smoothScales(xMax, wMax ?? new Float64Array(channels).fill(1), alpha);
  const smoothed = Float64Array.from(values, (v, i) => v / s[i % channels]);
  const back = qdq(smoothed, absmax(smoothed));
  const restored = Float64Array.from(back, (v, i) => v * s[i % channels]);
  return { fp16: values, naive, smooth: restored, levels: { naive: distinct(naive), smooth: distinct(back) } };
}

function distinct(values) {
  return new Set(Array.from(values, (v) => v.toFixed(9))).size;
}

// Relative error of a quantized copy, over the channels that are not outliers.
export function quietError(original, quantized, channels, outliers) {
  const loud = new Set(outliers);
  let error = 0;
  let norm = 0;
  original.forEach((v, i) => {
    if (loud.has(i % channels)) return;
    error += (v - quantized[i]) ** 2;
    norm += v ** 2;
  });
  return Math.sqrt(error / norm);
}

// ------------------------------------------------------------------ colour

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const toHex = (rgb) => `#${rgb.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("")}`;

export function mix(a, b, t) {
  const x = hex(a);
  const y = hex(b);
  return toHex(x.map((v, i) => v + (y[i] - v) * Math.min(1, Math.max(0, t))));
}

// Piecewise linear colour ramp through the given stops.
export function ramp(stops, t) {
  const u = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(u));
  return mix(stops[i], stops[i + 1], u - i);
}
