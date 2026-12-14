// Small SVG charts for the page: columns, a line, dot rows, bars and an interval plot.
//
// Each chart is drawn into a <figure> with a caption, an optional legend and a table view of
// the same numbers. Marks follow one set of rules: thin bars with rounded data ends, 2px
// lines, round markers with a ring in the surface colour, hairline grid, and a dashed
// reference line in the secondary text colour. Every mark has a hover and focus tooltip.

const SURFACE = "#191919";

const esc = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Tooltip text is stored on the hit target as lines separated by newlines.
const tipAttrs = (lines) => {
  const text = lines.filter(Boolean).join("\n");
  return `class="hit" tabindex="0" data-tip="${esc(text)}" aria-label="${esc(lines.filter(Boolean).join(", "))}"`;
};

export function setupTooltip(tip) {
  const show = (target, x, y) => {
    const lines = target.dataset.tip.split("\n");
    tip.innerHTML = `<b>${esc(lines[0])}</b>${lines.slice(1).map((l) => `<span>${esc(l)}</span>`).join("")}`;
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const left = Math.min(window.innerWidth - box.width - 8, Math.max(8, x + 14));
    const top = y + 14 + box.height > window.innerHeight ? y - box.height - 10 : y + 14;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  document.addEventListener("pointermove", (event) => {
    const target = event.target.closest?.("[data-tip]");
    if (target) show(target, event.clientX, event.clientY);
    else tip.hidden = true;
  });
  document.addEventListener("focusin", (event) => {
    const target = event.target.closest?.("[data-tip]");
    if (!target) return;
    const box = target.getBoundingClientRect();
    show(target, box.left + box.width / 2, box.top + box.height / 2);
  });
  document.addEventListener("focusout", () => {
    tip.hidden = true;
  });
  window.addEventListener("scroll", () => {
    tip.hidden = true;
  }, { passive: true });
}

// Caption, legend, plot and table. Returns the element the plot goes in.
function frame(el, { title, note, legend = [], table }) {
  const keys = legend
    .map((item) => `<li><i class="${item.dash ? "dash" : ""}" style="${item.dash ? "" : `background:${item.color}`}"></i>${esc(item.label)}</li>`)
    .join("");
  const head = table.headers.map((h, i) => `<th class="${table.numeric?.[i] ? "num" : ""}">${esc(h)}</th>`).join("");
  const body = table.rows
    .map((row) => `<tr>${row.map((v, i) => `<td class="${table.numeric?.[i] ? "num" : ""}">${esc(v)}</td>`).join("")}</tr>`)
    .join("");
  el.innerHTML = `
    <figcaption><span class="chart__title">${esc(title)}</span>${note ? `<span class="chart__note">${esc(note)}</span>` : ""}</figcaption>
    ${keys ? `<ul class="legend">${keys}</ul>` : ""}
    <div class="plot"></div>
    <details class="table"><summary>${esc(table.summary)}</summary><div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div></details>`;
  return el.querySelector(".plot");
}

const width = (el) => Math.max(260, Math.round(el.getBoundingClientRect().width || 320));

// A path for a bar with a rounded data end and a square end at the baseline.
function bar(x0, x1, y, h, r = 4) {
  const [a, b] = x1 >= x0 ? [x0, x1] : [x1, x0];
  const len = b - a;
  const rr = Math.min(r, len, h / 2);
  if (x1 >= x0) {
    return `M${a},${y}H${b - rr}Q${b},${y} ${b},${y + rr}V${y + h - rr}Q${b},${y + h} ${b - rr},${y + h}H${a}Z`;
  }
  return `M${b},${y}H${a + rr}Q${a},${y} ${a},${y + rr}V${y + h - rr}Q${a},${y + h} ${a + rr},${y + h}H${b}Z`;
}

function column(x, w, y0, y1, r = 3) {
  const top = Math.min(y0, y1);
  const h = Math.abs(y1 - y0);
  const rr = Math.min(r, h, w / 2);
  return `M${x},${y0}V${top + rr}Q${x},${top} ${x + rr},${top}H${x + w - rr}Q${x + w},${top} ${x + w},${top + rr}V${y0}Z`;
}

export function ticks(lo, hi, count = 4) {
  const span = hi - lo;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= count) ?? power * 10;
  const first = Math.ceil(lo / step - 1e-9) * step;
  const out = [];
  for (let v = first; v <= hi + step * 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

// Columns, one per channel, with an optional set of highlighted columns.
export function columnChart(el, { title, note, values, color, highlight = new Set(), max, label, format, summary, headers }) {
  const plot = frame(el, {
    title,
    note,
    table: { summary, headers, numeric: [false, true], rows: Array.from(values, (v, i) => [String(i), format(v)]) },
  });
  const W = width(plot);
  const H = 150;
  const m = { l: 34, r: 6, t: 8, b: 22 };
  const top = max ?? Math.max(...values);
  const y = (v) => m.t + (H - m.t - m.b) * (1 - v / top);
  const band = (W - m.l - m.r) / values.length;
  const w = Math.min(24, Math.max(2, band - 2));
  const grid = ticks(0, top, 3)
    .map((t) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/><text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${esc(format(t))}</text>`)
    .join("");
  const cols = Array.from(values, (v, i) => {
    const x = m.l + i * band + (band - w) / 2;
    const fill = highlight.has(i) ? color.highlight : color.base;
    return `<g class="row"><rect ${tipAttrs([`${label} ${i}`, format(v)])} x="${m.l + i * band}" y="${m.t}" width="${band}" height="${H - m.t - m.b}"/><path class="mark" d="${column(x, w, y(0), y(Math.max(v, 0)))}" fill="${fill}"/></g>`;
  }).join("");
  const axis = `<line class="axisline" x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}"/>`;
  const xticks = [0, values.length - 1].map((i) => `<text x="${m.l + i * band + band / 2}" y="${H - 6}" text-anchor="middle">${i}</text>`).join("");
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(title)}">${grid}${axis}${cols}${xticks}</svg>`;
}

// One line over x in [0, 1], a marker at the current x, and dashed vertical reference lines.
export function lineChart(el, { title, note, points, current, references = [], format, xLabel, summary, headers, color }) {
  const plot = frame(el, {
    title,
    note,
    table: { summary, headers, numeric: [true, true], rows: points.map((p) => [p.x.toFixed(2), format(p.y)]) },
  });
  const W = width(plot);
  const H = 150;
  const m = { l: 40, r: 10, t: 18, b: 22 };
  const ys = points.map((p) => p.y);
  const hi = Math.max(...ys) * 1.08;
  const lo = 0;
  const x = (v) => m.l + (W - m.l - m.r) * v;
  const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo));
  const grid = ticks(lo, hi, 3)
    .map((t) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/><text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${esc(format(t))}</text>`)
    .join("");
  const refs = references
    .map((r) => `<line class="reference" x1="${x(r.x)}" x2="${x(r.x)}" y1="${m.t - 6}" y2="${H - m.b}"/><text x="${x(r.x) + 4}" y="${m.t - 8}">${esc(r.label)}</text>`)
    .join("");
  const d = points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
  const step = (W - m.l - m.r) / (points.length - 1);
  const hits = points
    .map((p) => `<rect ${tipAttrs([`${xLabel} ${p.x.toFixed(2)}`, format(p.y)])} x="${x(p.x) - step / 2}" y="${m.t}" width="${step}" height="${H - m.t - m.b}"/>`)
    .join("");
  const at = points.reduce((best, p) => (Math.abs(p.x - current) < Math.abs(best.x - current) ? p : best), points[0]);
  const marker = `<circle cx="${x(at.x)}" cy="${y(at.y)}" r="5" fill="${color}" stroke="${SURFACE}" stroke-width="2"/>`;
  const axis = `<line class="axisline" x1="${m.l}" x2="${W - m.r}" y1="${y(lo)}" y2="${y(lo)}"/>`;
  const xticks = [0, 0.5, 1].map((t) => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t}</text>`).join("");
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(title)}">${grid}${axis}${refs}<path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>${marker}${hits}${xticks}</svg>`;
}

// Labelled rows with one dot each on a shared axis that need not start at zero.
export function dotRows(el, { title, note, rows, format, summary, headers, domain, color, mutedColor, legend }) {
  const plot = frame(el, {
    title,
    note,
    legend,
    table: { summary, headers, numeric: [false, true], rows: rows.map((r) => [r.label, format(r.value)]) },
  });
  const W = width(plot);
  const rowH = 30;
  const labelW = Math.min(190, Math.round(W * 0.42));
  const m = { l: labelW, r: 56, t: 6, b: 24 };
  const H = m.t + rows.length * rowH + m.b;
  const [lo, hi] = domain;
  const x = (v) => m.l + (W - m.l - m.r) * ((v - lo) / (hi - lo));
  const grid = ticks(lo, hi, 4)
    .map((t) => `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${esc(format(t, true))}</text>`)
    .join("");
  const marks = rows
    .map((r, i) => {
      const cy = m.t + i * rowH + rowH / 2;
      const fill = r.highlight === false ? mutedColor : r.color ?? color;
      const ring = r.highlight ? `<circle cx="${x(r.value)}" cy="${cy}" r="9" fill="none" stroke="#efefef" stroke-width="1.5"/>` : "";
      return `<g class="row"><rect ${tipAttrs([r.label, ...(r.tip ?? [format(r.value)])])} x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}"/>
        <line class="gridline" x1="${m.l}" x2="${x(r.value)}" y1="${cy}" y2="${cy}"/>
        <text class="label" x="${m.l - 12}" y="${cy + 4}" text-anchor="end">${esc(r.label)}</text>
        ${ring}<circle class="mark" cx="${x(r.value)}" cy="${cy}" r="5" fill="${fill}" stroke="${SURFACE}" stroke-width="2"/>
        <text class="value" x="${x(r.value) + 14}" y="${cy + 4}">${esc(format(r.value))}</text></g>`;
    })
    .join("");
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(title)}">${grid}${marks}</svg>`;
}

// Horizontal bars from zero with the value at the tip.
export function barRows(el, { title, note, rows, format, summary, headers, max, legend }) {
  const plot = frame(el, {
    title,
    note,
    legend,
    table: { summary, headers, numeric: [false, true], rows: rows.map((r) => [r.label, format(r.value)]) },
  });
  const W = width(plot);
  const rowH = 34;
  const labelW = Math.min(180, Math.round(W * 0.4));
  const m = { l: labelW, r: 70, t: 4, b: 22 };
  const H = m.t + rows.length * rowH + m.b;
  const top = max ?? Math.max(...rows.map((r) => r.value));
  const x = (v) => m.l + (W - m.l - m.r) * (v / top);
  const grid = ticks(0, top, 4)
    .map((t) => `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${esc(format(t, true))}</text>`)
    .join("");
  const bars = rows
    .map((r, i) => {
      const y = m.t + i * rowH + (rowH - 18) / 2;
      return `<g class="row"><rect ${tipAttrs([r.label, ...(r.tip ?? [format(r.value)])])} x="0" y="${m.t + i * rowH}" width="${W}" height="${rowH}"/>
        <text class="label" x="${m.l - 12}" y="${y + 13}" text-anchor="end">${esc(r.label)}</text>
        <path class="mark${r.muted ? " muted" : ""}" d="${bar(x(0), x(r.value), y, 18)}" fill="${r.color}"/>
        <text class="value" x="${x(r.value) + 8}" y="${y + 13}">${esc(format(r.value))}</text></g>`;
    })
    .join("");
  const axis = `<line class="axisline" x1="${x(0)}" x2="${x(0)}" y1="${m.t}" y2="${H - m.b}"/>`;
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(title)}">${grid}${bars}${axis}</svg>`;
}

// Intervals around a point estimate, in sections, with a zero line and a dashed margin.
export function intervalRows(el, { title, note, sections, format, summary, headers, legend, margin, marginLabel }) {
  const all = sections.flatMap((s) => s.rows);
  const plot = frame(el, {
    title,
    note,
    legend,
    table: { summary, headers, numeric: [false, true, true, true], rows: all.map((r) => [r.label, format(r.delta), format(r.low), format(r.high)]) },
  });
  const W = width(plot);
  const rowH = 26;
  const headH = 30;
  const narrow = W < 640;
  const labelW = narrow ? 0 : Math.min(300, Math.round(W * 0.42));
  const m = { l: labelW + 8, r: 16, t: 20, b: 26 };
  const perRow = narrow ? rowH + 16 : rowH;
  const H = m.t + sections.length * headH + all.length * perRow + m.b;
  const lo = Math.min(...all.map((r) => r.low), -margin) * 1.08;
  const hi = Math.max(...all.map((r) => r.high), margin) * 1.25;
  const x = (v) => m.l + (W - m.l - m.r) * ((v - lo) / (hi - lo));
  const grid = ticks(lo, hi, narrow ? 3 : 5)
    .map((t) => `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(t)}" y="${H - 8}" text-anchor="middle">${esc(format(t, true))}</text>`)
    .join("");
  let cursor = m.t;
  const body = sections
    .map((section) => {
      const head = `<text class="label" x="${narrow ? 0 : 0}" y="${cursor + 20}" font-weight="600">${esc(section.title)}</text>`;
      cursor += headH;
      const rows = section.rows
        .map((r) => {
          const top = cursor;
          const cy = narrow ? top + 16 + rowH / 2 : top + rowH / 2;
          cursor += perRow;
          const label = narrow
            ? `<text class="label" x="0" y="${top + 12}">${esc(r.label)}</text>`
            : `<text class="label" x="${labelW}" y="${cy + 4}" text-anchor="end">${esc(r.label)}</text>`;
          return `<g class="row"><rect ${tipAttrs([r.label, ...r.tip])} x="0" y="${top}" width="${W}" height="${perRow}"/>${label}
            <line x1="${x(r.low)}" x2="${x(r.high)}" y1="${cy}" y2="${cy}" stroke="${r.color}" stroke-width="2" stroke-linecap="round"/>
            <circle class="mark" cx="${x(r.delta)}" cy="${cy}" r="5" fill="${r.color}" stroke="${SURFACE}" stroke-width="2"/></g>`;
        })
        .join("");
      return head + rows;
    })
    .join("");
  const zero = `<line class="axisline" x1="${x(0)}" x2="${x(0)}" y1="${m.t}" y2="${H - m.b}"/>`;
  const ref = `<line class="reference" x1="${x(margin)}" x2="${x(margin)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(margin) + 4}" y="${m.t - 6}">${esc(marginLabel)}</text>`;
  plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(title)}">${grid}${zero}${ref}${body}</svg>`;
}
