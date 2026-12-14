// Both languages carry every string, and no string uses the symbols this project avoids.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { fill, STRINGS } from "../i18n.js";

const read = (name) => readFileSync(new URL(`../${name}`, import.meta.url), "utf8");

test("English and Korean have the same keys and placeholders", () => {
  assert.deepEqual(Object.keys(STRINGS.ko).sort(), Object.keys(STRINGS.en).sort());
  const holes = (text) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
  for (const key of Object.keys(STRINGS.en)) {
    assert.deepEqual(holes(STRINGS.ko[key]), holes(STRINGS.en[key]), key);
    assert.ok(STRINGS.en[key].trim() && STRINGS.ko[key].trim(), key);
  }
});

test("no string uses em dashes, middle dots or semicolons", () => {
  for (const [lang, strings] of Object.entries(STRINGS)) {
    for (const [key, text] of Object.entries(strings)) {
      assert.doesNotMatch(text, /[\u2014\u00b7\u30fb;\uff1b]/, `${lang}.${key}`);
    }
  }
});

test("every key the page and its scripts use exists", () => {
  const html = read("index.html");
  const used = [...html.matchAll(/data-i18n="(\w+)"/g)].map((m) => m[1]);
  for (const name of ["app.js", "hero.js"]) {
    const code = read(name);
    used.push(...[...code.matchAll(/\bt\(\s*"(\w+)"/g)].map((m) => m[1]));
  }
  assert.ok(used.length > 40);
  for (const key of used) assert.ok(key in STRINGS.en, key);
});

test("placeholders are filled and unknown ones are left alone", () => {
  assert.equal(fill("Seed {seed}", { seed: 42 }), "Seed 42");
  assert.equal(fill("{a} and {b}", { a: 1 }), "1 and {b}");
});

test("the page links every script and style it needs", () => {
  const html = read("index.html");
  for (const file of ["styles.css", "app.js", "favicon.svg"]) assert.match(html, new RegExp(`"${file.replace(".", "\\.")}"`));
  for (const id of ["hero", "alpha", "map-grid", "chart-forest", "chart-latency", "tip", "status"]) {
    assert.match(html, new RegExp(`id="${id}"`), id);
  }
});
