// The hero screen: a pixel picture of simulated activations, one pixel per value.
//
// INT8 is a grid of 255 integer levels, so a pixel per value is the honest picture of it. With
// one scale for the whole tensor, the three outlier channels set the step and the ordinary
// channels fall onto a few levels, which shows as flat, blocky colour. SmoothQuant shrinks the
// outlier channels first, so the same 255 levels resolve the ordinary channels again.

import { heroStates, quietError, ramp, rng, simulateActivations } from "./lib.js";

const ROWS = 24;
const CHANNELS = 64;
const OUTLIERS = [9, 30, 47];
const ORDER = ["fp16", "naive", "smooth"];
const NEGATIVE = ["#383838", "#1b64be", "#338ced", "#9dc8f7"];
const POSITIVE = ["#383838", "#b8443f", "#eb6263", "#f6b3b3"];
const CLIP = 2.2;

export function colour(value) {
  const t = Math.max(-1, Math.min(1, value / CLIP));
  return t < 0 ? ramp(NEGATIVE, -t) : ramp(POSITIVE, t);
}

export function createHero({ canvas, tabs, play, onState, reducedMotion }) {
  const x = simulateActivations({ rows: ROWS, channels: CHANNELS, outliers: OUTLIERS, gain: 40, seed: 3 });
  const states = heroStates(x, 0.5);
  const stats = {
    fp16: { error: 0, levels: x.values.length },
    naive: { error: quietError(x.values, states.naive, CHANNELS, OUTLIERS), levels: states.levels.naive },
    smooth: { error: quietError(x.values, states.smooth, CHANNELS, OUTLIERS), levels: states.levels.smooth },
  };
  const colours = Object.fromEntries(ORDER.map((name) => [name, Array.from(states[name], colour)]));

  // Pixels switch in a seeded random order, so each change sweeps across the screen.
  const random = rng(5);
  const order = Float64Array.from({ length: ROWS * CHANNELS }, (_, i) => 0.7 * random() + 0.3 * ((i % CHANNELS) / CHANNELS));

  const ctx = canvas.getContext("2d");
  const cell = canvas.width / CHANNELS;
  let shown = colours.fp16.slice();
  let current = "fp16";
  let timer = null;
  let frame = null;
  let playing = !reducedMotion;

  const draw = () => {
    ctx.fillStyle = "#101010";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    shown.forEach((fill, i) => {
      ctx.fillStyle = fill;
      ctx.fillRect((i % CHANNELS) * cell, Math.floor(i / CHANNELS) * cell, cell - 1, cell - 1);
    });
  };

  const show = (name, animate = true) => {
    const target = colours[name];
    const from = shown.slice();
    current = name;
    tabs.forEach((tab) => tab.setAttribute("aria-checked", String(tab.dataset.state === name)));
    onState(name, stats[name]);
    cancelAnimationFrame(frame);
    if (!animate || reducedMotion) {
      shown = target.slice();
      draw();
      return;
    }
    const start = performance.now();
    const step = (now) => {
      const progress = Math.min(1, (now - start) / 700);
      shown = from.map((fill, i) => (order[i] < progress ? target[i] : fill));
      draw();
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  };

  const schedule = () => {
    clearInterval(timer);
    if (!playing) return;
    timer = setInterval(() => show(ORDER[(ORDER.indexOf(current) + 1) % ORDER.length]), 3200);
  };

  const setPlaying = (value) => {
    playing = value;
    play.dataset.playing = String(value);
    play.dispatchEvent(new CustomEvent("relabel"));
    schedule();
  };

  tabs.forEach((tab) =>
    tab.addEventListener("click", () => {
      setPlaying(false);
      show(tab.dataset.state);
    }),
  );
  play.addEventListener("click", () => setPlaying(!playing));

  // Stop the cycle while the screen is out of view.
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) clearInterval(timer);
    else schedule();
  }).observe(canvas);

  show("fp16", false);
  setPlaying(playing);
  return { refresh: () => onState(current, stats[current]), stats };
}
