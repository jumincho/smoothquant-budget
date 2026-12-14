<div align="center">

🇺🇸 **English** | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

<a href="https://jumincho.github.io/smoothquant-budget/"><img src="docs/banner.svg" alt="The 48 quantization groups of OPT-1.3B as a 24 by 2 grid of pixels, coloured by how much each gains from finer INT8 scales, with the evenly spaced and the ranked layouts ringed in turn" width="880"></a>

# smoothquant-budget

**SmoothQuant W8A8 for OPT, plus a way to spend a small budget of finer INT8 scales
where they help most.**

[![CI](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-interactive-338ced.svg)](https://jumincho.github.io/smoothquant-budget/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**[Try the demo](https://jumincho.github.io/smoothquant-budget/)**: watch INT8 lose and recover
detail, move α, and pick which 8 of 48 groups get finer scales.

</div>

## Overview

[SmoothQuant](https://arxiv.org/abs/2211.10438) makes 8-bit weights and 8-bit activations (W8A8)
work for large language models. It divides each activation channel by a factor and multiplies
the matching weight row by the same factor. The product does not change, but the few huge
activation channels stop setting the INT8 step for everything else.

This project reproduces SmoothQuant on OPT-1.3B and then asks a practical question. Finer
granularity (one scale per output channel for weights, one per token for activations) recovers
more quality but costs memory and bandwidth. If the budget allows finer scales in only 8 of the
48 linear groups, which 8 should get them?

- **Block ranking** measures, on 8 calibration windows, how much each decoder layer's output
  error drops when one group turns fine, and keeps the best four groups of each kind.
- At the same budget, the ranked layout beats the evenly spaced one on every held-out set tried:
  four C4 shards and PG-19 books, with simulated and with real INT8.
- Everything is recorded. `sqbudget verify` checks every number in this README and on the demo
  page against the shipped evidence, without a GPU.

`sqbudget` is a small Python package and command-line tool. The budget math, the evidence
checks and the statistics need only the standard library. The model code needs PyTorch and
Transformers, and the INT8 kernels need Triton and a GPU.

## Results

### Reproducing SmoothQuant

OPT-1.3B on the WikiText-2 test split, 548 windows of 512 tokens (280,028 predicted tokens):

| Method | Perplexity |
|---|---:|
| FP16 | 17.386 |
| Naive W8A8, coarse scales | 19.258 |
| SmoothQuant W8A8, α = 0.5 | 17.880 |

SmoothQuant closes **73.6%** of the gap that naive W8A8 opens.

### A budget for finer scales

C4 English validation shard 3, held out from calibration and ranking: 962 documents,
2048 windows of 512 tokens, 1,046,528 predicted tokens per calibration seed. The last four
layouts use the shifted SmoothQuant recipe (α = 0.7 with a midpoint shift) and differ only in
which groups are fine.

| Layout | Fine groups | Extra weight scales | PPL, seed 42 | PPL, seed 43 |
|---|---:|---:|---:|---:|
| SmoothQuant, α = 0.5 | 0 | 0 | 18.342 | 18.335 |
| Shifted, no fine groups | 0 | 0 | 18.146 | 18.148 |
| Evenly spaced | 8 | 57,328 | 18.136 | 18.143 |
| **Ranked** | 8 | 57,328 | **18.063** | **18.072** |
| All fine | 48 | 343,968 | 18.034 | 18.037 |

Ranked against evenly spaced, pooled over both seeds with a paired bootstrap over documents:
Δ loss **−0.00398 nats per token**, 95% interval [−0.00427, −0.00368], or **−0.40% perplexity**.
With one sixth of the extra scales of making every group fine, the ranked layout captures
**71.3%** of its gain, against 6.8% for the evenly spaced one.

### Held-out confirmations

The same comparison on text that neither the ranking nor the main test saw, with fewer fine
groups, and with real signed INT8 instead of simulated quantization:

<img src="docs/figures/confirmations.svg" alt="Interval plot of 15 comparisons. Every ranked layout beats the evenly spaced or widest range layout of the same size, with intervals left of zero. Six ranked groups match eight, and four are slightly worse but inside the 0.001 margin." width="880">

- Ranked beats evenly spaced at 8, 6 and 4 fine groups on C4 shards 5, 6 and 8 and on PG-19,
  by 0.38% to 0.43% perplexity, and on shard 8 with real INT8 kernels as well (−0.38%).
- Ranked also beats the rule of thumb that picks the groups with the widest calibration range
  (PG-19, 6 groups, −0.10%).
- Six ranked groups cannot be told apart from eight. Four are measurably worse than eight, but
  stay inside a non-inferiority margin of 0.001 nats per token.

### Real INT8 kernels

OPT-6.7B on an RTX 4090, 1,536-token prompt plus 16 new tokens, batch 1, median of 16 timed runs
with CUDA Graphs. All 8 test prompts land within 0.5 ms of each other.

| Backend | Latency | Peak GPU memory |
|---|---:|---:|
| PyTorch FP16 | 449.3 ms | 14.13 GB |
| PyTorch INT8 (`aten::_int_mm`) | 418.4 ms | 7.69 GB |
| Triton fused INT8 | **275.1 ms** | 7.69 GB |

The Triton kernels (a signed Tensor Core GEMM for the prompt and a signed DP4A GEMV for decoding,
with the rescaling fused into the kernel) serve **1.63×** faster than FP16 in **45.6%** less
memory. They match PyTorch INT8 exactly in perplexity, 12.215 against 12.084 for FP16 on 1,024
scored tokens.

## How it works

```mermaid
flowchart LR
    A[WikiText-2 train<br>128 windows] --> B[Activation ranges<br>per channel]
    B --> C[SmoothQuant fold<br>into LayerNorm and linears]
    A --> D[Block ranking<br>on 8 windows]
    C --> D
    D --> E[Layout<br>4 QKV + 4 FC1 fine]
    C --> F[Evaluate on held-out text]
    E --> F
    F --> G[Paired bootstrap<br>over documents]
```

### Granularity

Each OPT decoder layer has two groups whose granularity can change: the Q, K and V projections
together, and FC1. The output projection and FC2 always stay coarse.

| | Weights | Activations |
|---|---|---|
| Coarse | one scale per tensor | one scale per 512-token window |
| Fine | one scale per output channel | one scale per token |

The outputs of Q, K and V are quantized too, so a fine QKV group adds scales for its input and
for those three outputs.

### Smoothing

For each input channel `j`, SmoothQuant computes `s = max|X_j|^α / max|W_j|^(1 − α)`, divides
the LayerNorm weight and bias by `s` and multiplies the next linear layer's weight rows by `s`.
The shifted variant also moves each activation channel's midpoint into the LayerNorm bias and
corrects the linear bias to match, so the INT8 range is spent on both signs evenly. Every
shifted run here uses α = 0.7.

### Block ranking

The ranking runs the FP16 model once to collect each decoder layer's input on 8 calibration
windows. For every group it then quantizes one layer with only that group fine and measures the
layer's output error against FP16, relative to how much the layer changes its input. The
objective is the mean error plus a quarter of the mean over the worst quarter of windows, and
the score of a group is how much it lowers that objective against the all-coarse layer. The top
four QKV groups and the top four FC1 groups make the layout.

### Counting the budget

Turning a QKV group fine adds `3 × (hidden − 1)` weight scales and `6 × 511` activation scales
per window. Turning FC1 fine adds `ffn − 1` and `511`. For OPT-1.3B (hidden 2048, ffn 8192) the
8-group budget is 57,328 weight scales and 14,308 activation scales per window, 16.7% of making
all 48 groups fine.

## Quickstart

```bash
pip install "sqbudget @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget verify                                  # check every recorded number
sqbudget budget --layout uniform --per-role 4    # count a layout's extra scales
sqbudget --help
```

`verify` prints one line per check:

```text
ok    every run's per-window losses add up to its recorded mean loss
ok    all runs of a comparison scored the same windows in the same order
ok    recorded extra scales match the budget of each run's fine groups
ok    the evenly spaced layout matches the recorded uniform runs
ok    the block-ranking scores give the recorded ranked layouts
ok    the recorded matched budget is the budget of 4 + 4 fine groups
ok    the per-seed bootstrap reproduces the recorded per-seed intervals
ok    the pooled bootstrap reproduces the recorded headline interval
ok    results/findings.json matches a fresh build from the evidence
```

### On a GPU

The `model` extra adds PyTorch, Transformers and the dataset readers. Models and data are pinned
to exact Hugging Face revisions.

```bash
pip install "sqbudget[model] @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget rank --seed 42 --out rankings/seed42.json
sqbudget evaluate --seed 42 --data c4:3 \
  --method smoothquant shifted uniform ranked fine-all --scores rankings/seed42.json
sqbudget compare --pair runs/ranked-s42.json runs/uniform-s42.json
```

### Python API

```python
from sqbudget import Geometry, uniform_layout

opt = Geometry.opt("opt-1.3b")
even = uniform_layout(opt, per_role=4)
print(opt.extra_scales(even))
# Budget(weight_scales=57328, activation_scales_per_window=14308)
```

`ranked_layout(scores, per_role=4)` does the same from block-ranking scores, and
`sqbudget.compare` runs the paired document bootstrap on run records.

## Evidence

`results/evidence/` holds the recorded runs behind every number above, and
`results/findings.json` is the summary that the README and the demo page read. `sqbudget verify`
rebuilds the summary from the evidence and checks the budgets, the layouts and the bootstrap
intervals.

| Path | What it holds |
|---|---|
| `reproduction/` | FP16, naive W8A8 and SmoothQuant on WikiText-2, seed 42 |
| `ranking/` | block-ranking scores for seeds 42 and 43 |
| `c4-shard3/` | the five layouts on C4 shard 3 for both seeds, with per-window losses |
| `c4-shard5/`, `c4-shard6/`, `c4-shard8/`, `pg19/` | paired summaries of the confirmations |
| `int8/` | the OPT-6.7B serving benchmark on an RTX 4090 |

The data is pinned: WikiText-2 raw from `Salesforce/wikitext` and C4 English validation from
`allenai/c4`, both at fixed revisions, with OPT-1.3B and OPT-6.7B at fixed revisions too.
Calibration windows come from WikiText-2 train only, and the held-out sets never touch
calibration, ranking or the choice of α. Intervals are 95% percentile intervals from 10,000
paired bootstrap draws over documents, with seed 24906.

## Demo page

The [demo](https://jumincho.github.io/smoothquant-budget/) is a static page in `site/` with no
build step and no dependencies. It reads `results/findings.json`, so it shows exactly the
recorded numbers. Its pixel pictures are deliberate: an INT8 tensor is a grid of integers, so
the hero draws one pixel per value, and the budget map draws one pixel per group. The α slider
runs on simulated matrices and says so.

```bash
bash scripts/build_site.sh _site
python -m http.server --directory _site 8000
```

## Project structure

```text
src/sqbudget/
  budget.py      groups, layouts and the extra-scale count (standard library)
  stats.py       paired document bootstrap (standard library)
  findings.py    builds and verifies results/findings.json (standard library)
  cli.py         the sqbudget command
  quant.py       fake quantization, folded LayerNorm and linear layers (PyTorch)
  opt.py         calibration, smoothing and evaluation of OPT (PyTorch)
  ranking.py     block ranking (PyTorch)
  data.py        pinned WikiText-2 and C4 windows
  int8/          Triton INT8 GEMM and GEMV kernels
benchmarks/      the INT8 serving benchmark
results/         evidence and findings
site/            the demo page and its tests
scripts/         page build and README figures
tests/           pytest suite
```

## Development

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
node --test site/test/*.test.mjs
python scripts/make_figures.py --check
```

The model tests run a tiny random OPT on CPU, so they need PyTorch but no download. CI runs
them with `SQBUDGET_REQUIRE_EXTRAS=1`, which turns a missing package into a failure instead of
a skip, and with the Hugging Face Hub offline. The Triton kernel tests need a CUDA GPU with
compute capability 8.0 or newer and skip elsewhere.

## Limitations

- The main study is one model, OPT-1.3B, with two calibration seeds. Larger OPT models and other
  families are untested.
- Most quality numbers use simulated INT8, which quantizes and dequantizes in FP16. Real signed
  INT8 was checked on C4 shard 8 and agrees.
- The ranking needs FP16 activations and one layer pass per group, so its cost grows with the
  number of groups.
- The latency numbers come from one GPU and one request shape. Batching and other GPUs will
  change them.

## License

MIT, see [LICENSE](LICENSE). SmoothQuant is the work of Xiao et al.,
[ICML 2023](https://arxiv.org/abs/2211.10438).

## Credits

The December 2026 remake of this project, including the demo page and these READMEs, was done
by Claude in Claude Duet, using the [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer).
