"""Draw the README's banner and figures from results/findings.json.

    python scripts/make_figures.py          # write docs/banner.svg and docs/figures/*.svg
    python scripts/make_figures.py --check  # fail if a committed figure is out of date

The figures use the same dark palette as the demo page. The banner is the 24 by 2 map of
quantization groups, coloured by the block-ranking score of each group, with the evenly spaced
and the ranked layouts drawn in turn. Its animation is plain CSS inside the SVG, so it plays
on GitHub and stops for readers who ask for reduced motion.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
FINDINGS = ROOT / "results" / "findings.json"
BANNER = ROOT / "docs" / "banner.svg"
CONFIRMATIONS = ROOT / "docs" / "figures" / "confirmations.svg"

SURFACE = "#191919"
INK = "#efefef"
MUTED = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
BLUE = "#338ced"
ORANGE = "#e76624"
SCORE_RAMP = ("#22303f", "#1b64be", "#6aabf1", "#cce3fd")
SANS = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MINUS = "\N{MINUS SIGN}"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"


def ramp(stops: Sequence[str], t: float) -> str:
    """Piecewise linear colour through the stops, as in site/lib.js."""
    u = min(1.0, max(0.0, t)) * (len(stops) - 1)
    i = min(len(stops) - 2, math.floor(u))
    a = [int(stops[i][k : k + 2], 16) for k in (1, 3, 5)]
    b = [int(stops[i + 1][k : k + 2], 16) for k in (1, 3, 5)]
    mixed = [round(x + (y - x) * (u - i)) for x, y in zip(a, b, strict=True)]
    return "#" + "".join(f"{v:02x}" for v in mixed)


def score_colours(scores: dict[str, float]) -> dict[str, str]:
    logs = {name: math.log10(max(v, 1e-6)) for name, v in scores.items()}
    lo, hi = min(logs.values()), max(logs.values())
    return {name: ramp(SCORE_RAMP, (v - lo) / (hi - lo)) for name, v in logs.items()}


def fmt(value: float, digits: int) -> str:
    """Signed number with a real minus sign."""
    text = f"{abs(value):.{digits}f}"
    if round(value, digits) == 0:
        return text
    return (MINUS if value < 0 else "+") + text


# ------------------------------------------------------------------ banner


def banner(findings: dict[str, Any]) -> str:
    width, height = 960, 300
    seed = findings["ranking"]["seeds"]["42"]
    colours = score_colours(seed["scores"])
    uniform = set(findings["ranking"]["uniform"])
    ranked = set(seed["ranked"])
    layers = findings["budget"]["layers"]
    change = findings["c4_shard3"]["ranked_vs_uniform"]["ppl_change_percent"]
    share = findings["budget"]["fine_groups"]["8"]["share_of_all_fine_percent"]

    x0, y0, pitch, cell = 96, 176, 34.5, 29
    cells: list[str] = []
    rings: list[str] = []
    order = {"uniform": 0, "ranked": 0}
    for row, role in enumerate(("qkv", "fc1")):
        y = y0 + row * pitch
        label = "QKV" if role == "qkv" else "FC1"
        cells.append(
            f'<text x="{x0 - 14}" y="{y + cell / 2 + 4:.1f}" text-anchor="end" class="axis">{label}</text>'
        )
        for layer in range(layers):
            name = f"layers.{layer}.{role}"
            x = x0 + layer * pitch
            cells.append(
                f'<rect x="{x:.1f}" y="{y}" width="{cell}" height="{cell}" rx="4" fill="{colours[name]}"/>'
            )
            for kind, chosen in (("uniform", uniform), ("ranked", ranked)):
                if name in chosen:
                    delay = 0.12 * order[kind]
                    order[kind] += 1
                    rings.append(
                        f'<rect class="ring {kind}" style="animation-delay:{delay:.2f}s" '
                        f'x="{x - 3:.1f}" y="{y - 3}" width="{cell + 6}" height="{cell + 6}" rx="6"/>'
                    )
    ticks = "".join(
        f'<text x="{x0 + layer * pitch + cell / 2:.1f}" y="{y0 + 2 * pitch + 12}" '
        f'text-anchor="middle" class="axis">{layer}</text>'
        for layer in range(0, layers, 3)
    )
    scan_width = 24 * pitch
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">
<title id="t">smoothquant-budget</title>
<desc id="d">A map of the 48 quantization groups of OPT-1.3B, 24 layers by QKV and FC1, coloured by how much each group gains from finer INT8 scales. The evenly spaced layout rings layers 3, 9, 15 and 21, then the ranked layout rings the 8 groups that gain most. At the same budget of {share:.1f}% of the extra scales, the ranked layout lowers perplexity by {abs(change):.2f}% on held-out C4 text.</desc>
<style>
.title{{font:700 34px {SANS};fill:{INK};letter-spacing:-.5px}}
.name{{font:500 15px {MONO};fill:{MUTED}}}
.sub{{font:400 16px {SANS};fill:#cfcfcf}}
.axis{{font:400 12px {MONO};fill:{MUTED}}}
.caption{{font:500 15px {SANS};fill:{INK}}}
.ring{{fill:none;stroke-width:2.5;opacity:0}}
.uniform{{stroke:{MUTED};stroke-dasharray:5 3;animation:uniform 12s infinite}}
.ranked{{stroke:{INK};animation:ranked 12s infinite}}
.scan{{opacity:0;animation:scan 12s linear infinite}}
.c1{{animation:c1 12s infinite}}
.c2{{opacity:0;animation:c2 12s infinite}}
@keyframes uniform{{0%,4%{{opacity:0}}8%,40%{{opacity:1}}44%,100%{{opacity:0}}}}
@keyframes ranked{{0%,58%{{opacity:0}}61%,94%{{opacity:1}}98%,100%{{opacity:0}}}}
@keyframes scan{{0%,43%{{opacity:0;transform:translateX(0)}}45%{{opacity:.9;transform:translateX(0)}}56%{{opacity:.9;transform:translateX({scan_width:.0f}px)}}58%,100%{{opacity:0;transform:translateX({scan_width:.0f}px)}}}}
@keyframes c1{{0%,44%{{opacity:1}}47%,97%{{opacity:0}}100%{{opacity:1}}}}
@keyframes c2{{0%,58%{{opacity:0}}61%,94%{{opacity:1}}98%,100%{{opacity:0}}}}
@media (prefers-reduced-motion:reduce){{.uniform,.scan,.c1{{animation:none;opacity:0}}.ranked,.c2{{animation:none;opacity:1}}}}
</style>
<rect width="{width}" height="{height}" rx="18" fill="{SURFACE}"/>
<text x="40" y="52" class="name">smoothquant-budget</text>
<text x="40" y="96" class="title">Spend finer INT8 scales where they help most</text>
<text x="40" y="128" class="sub">SmoothQuant W8A8 on OPT, with 8 of 48 groups made fine by block ranking</text>
{"".join(cells)}
{ticks}
<rect class="scan" x="{x0 - 8}" y="{y0 - 8}" width="6" height="{pitch + cell + 16}" rx="3" fill="{BLUE}"/>
{"".join(rings)}
<text x="{x0}" y="{height - 22}" class="caption c1">Evenly spaced: layers 3, 9, 15 and 21</text>
<text x="{x0}" y="{height - 22}" class="caption c2">Ranked by block error: {fmt(change, 2)}% perplexity on held-out C4 at the same budget</text>
</svg>
"""


# ------------------------------------------------------------------ confirmations


def text_width(text: str, size: float) -> float:
    return len(text) * size * 0.56


def layout_name(layout: str) -> str:
    kind, count = layout.split("-")
    return {"ranked": "Ranked", "uniform": "Evenly spaced", "range": "Widest range"}[
        kind
    ] + f" {count}"


def data_name(study: str) -> str:
    return "PG-19 books" if study == "pg19" else "C4 shard " + study.removeprefix("c4-shard")


def confirmations(findings: dict[str, Any]) -> str:
    headline = {
        **findings["c4_shard3"]["ranked_vs_uniform"],
        "study": "c4-shard3",
        "candidate": "ranked-8",
        "baseline": "uniform-8",
        "quantizer": "simulated",
    }
    rows = [headline, *findings["confirmations"]]

    def same(row: dict[str, Any]) -> bool:
        return bool(row["candidate"].split("-")[1] == row["baseline"].split("-")[1])

    sections = [
        ("Same number of fine groups", [r for r in rows if same(r)]),
        ("Fewer ranked groups against 8 ranked", [r for r in rows if not same(r)]),
    ]
    width, row_h, head_h = 960, 26, 34
    label_w = 330
    left, right, top = label_w + 16, 28, 118
    count = sum(len(section) for _, section in sections)
    height = top + len(sections) * head_h + count * row_h + 56
    lo: float = min(min(r["ci95"][0] for r in rows), -0.001) * 1.08
    hi: float = max(max(r["ci95"][1] for r in rows), 0.001) * 1.35

    def x(v: float) -> float:
        return left + (width - left - right) * (v - lo) / (hi - lo)

    out: list[str] = []
    step = 0.001
    tick = math.ceil(lo / step) * step
    bottom = height - 40
    while tick <= hi + 1e-12:
        out.append(
            f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{bottom}" stroke="{GRID}"/>'
            f'<text x="{x(tick):.1f}" y="{bottom + 18}" text-anchor="middle" class="axis">'
            f"{fmt(tick, 3)}</text>"
        )
        tick += step
    out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{bottom}" stroke="{AXIS}"/>')
    out.append(
        f'<line x1="{x(0.001):.1f}" x2="{x(0.001):.1f}" y1="{top - 8}" y2="{bottom}" '
        f'stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>'
        f'<text x="{x(0.001) + 5:.1f}" y="{top - 10}" class="axis">margin +0.001</text>'
    )
    y = top
    for title, section in sections:
        out.append(f'<text x="24" y="{y + 22}" class="head">{escape(title)}</text>')
        y += head_h
        for r in section:
            cy = y + row_h / 2
            colour = ORANGE if r["quantizer"] == "int8" else BLUE
            label = f"{data_name(r['study'])}: {layout_name(r['candidate'])} vs {layout_name(r['baseline'])}"
            low, high = r["ci95"]
            out.append(
                f'<text x="{label_w}" y="{cy + 4:.1f}" text-anchor="end" class="label">{escape(label)}</text>'
                f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" '
                f'stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
                f'<circle cx="{x(r["delta_nll"]):.1f}" cy="{cy:.1f}" r="5" fill="{colour}" '
                f'stroke="{SURFACE}" stroke-width="2"/>'
            )
            y += row_h
    legend_x: float = 24
    legend: list[str] = []
    for label, colour in (("Simulated INT8", BLUE), ("Real INT8 kernels", ORANGE)):
        legend.append(
            f'<rect x="{legend_x}" y="78" width="12" height="12" rx="3" fill="{colour}"/>'
            f'<text x="{legend_x + 18}" y="89" class="legend">{label}</text>'
        )
        legend_x += 18 + text_width(label, 13) + 28
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">
<title id="t">Ranked layouts against the alternatives on held-out text</title>
<desc id="d">Difference in loss per token between two layouts of fine groups, with 95% paired bootstrap intervals over documents, for {count} comparisons on C4 shards 3, 5, 6 and 8 and on PG-19. Every interval for ranked against evenly spaced or widest range lies left of zero. Six ranked groups cannot be told apart from eight. Four are measurably worse than eight but stay inside the 0.001 margin.</desc>
<style>
.title{{font:600 20px {SANS};fill:{INK}}}
.note{{font:400 14px {SANS};fill:{MUTED}}}
.head{{font:600 14px {SANS};fill:{INK}}}
.label{{font:400 13px {SANS};fill:{INK}}}
.legend{{font:400 13px {SANS};fill:{MUTED}}}
.axis{{font:400 12px {MONO};fill:{MUTED}}}
</style>
<rect width="{width}" height="{height}" rx="18" fill="{SURFACE}"/>
<text x="24" y="40" class="title">Does the ranking hold up on new text?</text>
<text x="24" y="63" class="note">Loss per token, first layout minus second, with a 95% paired bootstrap interval over documents. Left of zero, the first layout is better.</text>
{"".join(legend)}
{"".join(out)}
<text x="{(left + width - right) / 2:.1f}" y="{height - 6}" text-anchor="middle" class="axis">nats per token</text>
</svg>
"""


# ------------------------------------------------------------------ main

FIGURES: dict[Path, Callable[[dict[str, Any]], str]] = {
    BANNER: banner,
    CONFIRMATIONS: confirmations,
}


def render() -> dict[Path, str]:
    findings = json.loads(FINDINGS.read_text(encoding="utf-8"))
    return {path: draw(findings) for path, draw in FIGURES.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="fail if a figure is out of date")
    args = parser.parse_args(argv)
    stale = []
    for path, text in render().items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path.relative_to(ROOT).as_posix())
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    if stale:
        print("out of date, run python scripts/make_figures.py: " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
