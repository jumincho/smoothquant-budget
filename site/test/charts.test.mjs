// The charts render well-formed SVG with real numbers, on a stand-in for the DOM.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { barRows, columnChart, dotRows, intervalRows, lineChart, ticks } from "../charts.js";

const findings = JSON.parse(readFileSync(new URL("../../results/findings.json", import.meta.url), "utf8"));

function element(width = 640) {
  const plot = { innerHTML: "", getBoundingClientRect: () => ({ width }) };
  return { innerHTML: "", plot, querySelector: () => plot };
}

function check(el) {
  const svg = el.plot.innerHTML;
  assert.match(svg, /^<svg[\s\S]*<\/svg>$/);
  assert.doesNotMatch(svg, /NaN|undefined|Infinity/);
  for (const tag of ["g", "svg"]) {
    const open = svg.match(new RegExp(`<${tag}[ >]`, "g"))?.length ?? 0;
    const close = svg.match(new RegExp(`</${tag}>`, "g"))?.length ?? 0;
    assert.equal(open, close, tag);
  }
  assert.match(el.innerHTML, /<table>[\s\S]*<\/table>/);
  return svg;
}

const table = { summary: "Show the numbers", headers: ["", "value"] };

test("ticks land on round numbers inside the range", () => {
  assert.deepEqual(ticks(0, 100, 4), [0, 25, 50, 75, 100]);
  assert.deepEqual(ticks(18, 18.4, 4), [18, 18.1, 18.2, 18.3, 18.4]);
  const t = ticks(-0.0047, 0.0013, 5);
  assert.ok(t.includes(0) && t.every((v) => v >= -0.0047 && v <= 0.0013));
});

test("column, line, dot and bar charts render at phone and desktop widths", () => {
  for (const width of [320, 900]) {
    const values = Float64Array.from({ length: 32 }, (_, i) => (i % 7 === 0 ? 40 : 1));
    const columns = element(width);
    columnChart(columns, { ...table, title: "Columns", values, color: { base: "#1b64be", highlight: "#338ced" }, highlight: new Set([0]), label: "Channel", format: String });
    assert.equal(check(columns).match(/class="mark"/g).length, 32);

    const line = element(width);
    lineChart(line, { ...table, title: "Line", points: [0, 0.5, 1].map((x) => ({ x, y: 1 + (x - 0.5) ** 2 })), current: 0.5, references: [{ x: 0.7, label: "0.7" }], color: "#338ced", xLabel: "α", format: String });
    assert.match(check(line), /class="reference"/);

    const dots = element(width);
    const methods = findings.c4_shard3.methods;
    dotRows(dots, { ...table, title: "Dots", rows: Object.entries(methods).map(([label, m], i) => ({ label, value: m.ppl["42"], highlight: i === 3 })), domain: [18, 18.4], color: "#338ced", mutedColor: "#4a4a4a", format: (v) => v.toFixed(3) });
    assert.equal(check(dots).match(/class="mark"/g).length, 5);

    const bars = element(width);
    barRows(bars, { ...table, title: "Bars", rows: [{ label: "a", value: 449.3, color: "#338ced" }, { label: "b", value: 275.1, color: "#338ced" }], format: String });
    assert.equal(check(bars).match(/class="mark/g).length, 2);
  }
});

test("the interval chart draws every confirmation with its margin", () => {
  for (const width of [320, 1000]) {
    const el = element(width);
    const rows = findings.confirmations.map((c) => ({ label: c.study, delta: c.delta_nll, low: c.ci95[0], high: c.ci95[1], color: "#338ced", tip: ["x"] }));
    intervalRows(el, { ...table, headers: ["", "d", "lo", "hi"], title: "Forest", sections: [{ title: "All", rows }], margin: 0.001, marginLabel: "+0.001", format: (v) => v.toFixed(4), legend: [{ label: "Margin", dash: true }] });
    const svg = check(el);
    assert.equal(svg.match(/class="mark"/g).length, findings.confirmations.length);
    assert.match(svg, /class="reference"/);
  }
});

test("text from the data is escaped", () => {
  const el = element();
  barRows(el, { ...table, title: "<b>", rows: [{ label: "<script>", value: 1, color: "#338ced" }], format: String });
  assert.doesNotMatch(el.innerHTML + el.plot.innerHTML, /<script>|<b>/);
});
