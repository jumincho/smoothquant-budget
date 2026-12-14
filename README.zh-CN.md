<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 **简体中文** | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

<a href="https://jumincho.github.io/smoothquant-budget/"><img src="docs/banner.svg" alt="OPT-1.3B 的 48 个量化组排成 24 × 2 的像素网格，颜色表示每组能从更细的 INT8 缩放因子中获益多少，均匀间隔布局和排序布局依次被圈出" width="880"></a>

# smoothquant-budget

**在 OPT 上实现 SmoothQuant W8A8，并把少量更细粒度的 INT8 缩放因子预算花在最能发挥作用的地方。**

[![CI](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-interactive-338ced.svg)](https://jumincho.github.io/smoothquant-budget/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**[试用演示](https://jumincho.github.io/smoothquant-budget/)**：观察 INT8 如何丢失又找回细节，调节 α，并从 48 个组中挑出 8 个使用更细的缩放因子。

</div>

## 概述

[SmoothQuant](https://arxiv.org/abs/2211.10438) 让 8 位权重和 8 位激活（W8A8）能够用于大语言模型。它把每个激活通道除以一个因子，再把对应的权重行乘以同一个因子。乘积不变，但少数数值极大的激活通道不再决定其他所有通道的 INT8 步长。

本项目在 OPT-1.3B 上复现 SmoothQuant，然后提出一个实际问题。更细的粒度（权重每个输出通道一个缩放因子，激活每个 token 一个）能恢复更多质量，但要付出内存和带宽。如果预算只允许 48 个线性层组中的 8 个使用更细的缩放因子，应该选哪 8 个？

- **块级排序**在 8 个校准窗口上测量：把某一组切换为细粒度后，每个解码器层的输出误差下降多少，然后每类各保留效果最好的四组。
- 在相同预算下，排序布局在所有尝试过的留出集上都优于均匀间隔布局：四个 C4 分片和 PG-19 书籍，模拟 INT8 和真实 INT8 均是如此。
- 所有结果都有记录。`sqbudget verify` 无需 GPU，即可对照随附的证据检查本 README 和演示页面上的每一个数字。

`sqbudget` 是一个小型 Python 包，也是命令行工具。预算计算、证据检查和统计只需要标准库。模型代码需要 PyTorch 和 Transformers，INT8 内核需要 Triton 和 GPU。

## 结果

### 复现 SmoothQuant

OPT-1.3B 在 WikiText-2 测试集上的结果，共 548 个窗口，每个窗口 512 个 token（预测 280,028 个 token）：

| 方法 | 困惑度 |
|---|---:|
| FP16 | 17.386 |
| 朴素 W8A8，粗粒度缩放因子 | 19.258 |
| SmoothQuant W8A8，α = 0.5 | 17.880 |

朴素 W8A8 拉开的差距，SmoothQuant 弥补了 **73.6%**。

### 细粒度缩放因子的预算

C4 英文验证集第 3 分片，未参与校准和排序：962 篇文档，2048 个 512 token 的窗口，每个校准种子预测 1,046,528 个 token。后四种布局使用平移版 SmoothQuant 方案（α = 0.7，并做中点平移），区别只在于哪些组是细粒度。

| 布局 | 细粒度组数 | 额外权重缩放因子 | PPL，种子 42 | PPL，种子 43 |
|---|---:|---:|---:|---:|
| SmoothQuant，α = 0.5 | 0 | 0 | 18.342 | 18.335 |
| 平移版，无细粒度组 | 0 | 0 | 18.146 | 18.148 |
| 均匀间隔 | 8 | 57,328 | 18.136 | 18.143 |
| **排序** | 8 | 57,328 | **18.063** | **18.072** |
| 全部细粒度 | 48 | 343,968 | 18.034 | 18.037 |

排序布局对比均匀间隔布局，合并两个种子并按文档做配对 bootstrap：Δ 损失为 **每 token −0.00398 nats**，95% 区间为 [−0.00427, −0.00368]，即 **困惑度 −0.40%**。排序布局只用了全部组都设为细粒度时额外缩放因子的六分之一，就拿到了其收益的 **71.3%**，而均匀间隔布局只有 6.8%。

### 留出集验证

在排序和主测试都没见过的文本上做同样的对比，同时减少细粒度组数，并用真实的有符号 INT8 代替模拟量化：

<img src="docs/figures/confirmations.svg" alt="15 组对比的区间图。每个排序布局都优于同等规模的均匀间隔布局或最宽范围布局，区间都位于零的左侧。六个排序组与八个相当，四个略差，但仍在 0.001 的界值之内。" width="880">

- 在 C4 第 5、6、8 分片和 PG-19 上，排序布局在 8、6、4 个细粒度组时都优于均匀间隔布局，困惑度低 0.38% 到 0.43%。在第 8 分片上改用真实 INT8 内核时同样如此（−0.38%）。
- 排序布局也优于“挑选校准范围最宽的组”这一经验做法（PG-19，6 组，−0.10%）。
- 六个排序组与八个组无从区分。四个组可测出比八个差，但仍在每 token 0.001 nats 的非劣效界值之内。

### 真实的 INT8 内核

OPT-6.7B 运行在 RTX 4090 上，1,536 token 的提示加 16 个新 token，批大小为 1，使用 CUDA Graphs，取 16 次计时运行的中位数。全部 8 个测试提示的结果彼此相差不超过 0.5 ms。

| 后端 | 延迟 | 峰值显存 |
|---|---:|---:|
| PyTorch FP16 | 449.3 ms | 14.13 GB |
| PyTorch INT8 (`aten::_int_mm`) | 418.4 ms | 7.69 GB |
| Triton 融合 INT8 | **275.1 ms** | 7.69 GB |

Triton 内核（提示阶段使用有符号 Tensor Core GEMM，解码阶段使用有符号 DP4A GEMV，并把重缩放融合进内核）推理速度比 FP16 快 **1.63×**，内存占用少 **45.6%**。它们的困惑度与 PyTorch INT8 完全一致：在 1,024 个计分 token 上为 12.215，FP16 为 12.084。

## 工作原理

```mermaid
flowchart LR
    A[WikiText-2 训练集<br>128 个窗口] --> B[逐通道的<br>激活范围]
    B --> C[SmoothQuant 折叠<br>进 LayerNorm 和线性层]
    A --> D[块级排序<br>使用 8 个窗口]
    C --> D
    D --> E[布局<br>4 个 QKV + 4 个 FC1 设为细粒度]
    C --> F[在留出文本上评估]
    E --> F
    F --> G[按文档的<br>配对 bootstrap]
```

### 粒度

每个 OPT 解码器层有两个可以调整粒度的组：Q、K、V 三个投影合为一组，FC1 为另一组。输出投影和 FC2 始终保持粗粒度。

| | 权重 | 激活 |
|---|---|---|
| 粗粒度 | 每个张量一个缩放因子 | 每个 512 token 窗口一个缩放因子 |
| 细粒度 | 每个输出通道一个缩放因子 | 每个 token 一个缩放因子 |

Q、K、V 的输出也会被量化，因此一个细粒度 QKV 组会为其输入和这三个输出都增加缩放因子。

### 平滑

对每个输入通道 `j`，SmoothQuant 计算 `s = max|X_j|^α / max|W_j|^(1 − α)`，把 LayerNorm 的权重和偏置除以 `s`，再把下一个线性层的权重行乘以 `s`。平移版还会把每个激活通道的中点移入 LayerNorm 偏置，并相应修正线性层偏置，让 INT8 范围在正负两侧均匀使用。这里所有平移版运行都使用 α = 0.7。

### 块级排序

排序先运行一次 FP16 模型，在 8 个校准窗口上收集每个解码器层的输入。然后对每个组，只把该组设为细粒度来量化一个层，测量该层相对 FP16 的输出误差，并以该层对其输入的改变量作为基准。目标函数是平均误差加上最差四分之一窗口平均误差的四分之一。一个组的得分，就是它相对全粗粒度层把该目标降低了多少。QKV 组的前四名和 FC1 组的前四名构成布局。

### 预算计算

把一个 QKV 组设为细粒度，会增加 `3 × (hidden − 1)` 个权重缩放因子，以及每个窗口 `6 × 511` 个激活缩放因子。把 FC1 设为细粒度则分别增加 `ffn − 1` 和 `511` 个。对 OPT-1.3B（hidden 2048，ffn 8192）而言，8 组预算为 57,328 个权重缩放因子和每个窗口 14,308 个激活缩放因子，相当于把全部 48 组设为细粒度的 16.7%。

## 快速上手

```bash
pip install "sqbudget @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget verify                                  # 检查每一个记录的数字
sqbudget budget --layout uniform --per-role 4    # 统计某个布局的额外缩放因子
sqbudget --help
```

`verify` 每项检查输出一行：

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

### 在 GPU 上运行

`model` 可选依赖会加入 PyTorch、Transformers 和数据集读取器。模型和数据都锁定到确切的 Hugging Face 版本。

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

`ranked_layout(scores, per_role=4)` 用块级排序得分做同样的事，`sqbudget.compare` 则在运行记录上执行按文档的配对 bootstrap。

## 证据

`results/evidence/` 保存了上面每个数字背后的运行记录，`results/findings.json` 是 README 和演示页面读取的汇总。`sqbudget verify` 会从证据重建该汇总，并检查预算、布局和 bootstrap 区间。

| 路径 | 内容 |
|---|---|
| `reproduction/` | WikiText-2 上的 FP16、朴素 W8A8 和 SmoothQuant，种子 42 |
| `ranking/` | 种子 42 和 43 的块级排序得分 |
| `c4-shard3/` | 两个种子在 C4 第 3 分片上的五种布局，含逐窗口损失 |
| `c4-shard5/`、`c4-shard6/`、`c4-shard8/`、`pg19/` | 各项验证的配对汇总 |
| `int8/` | RTX 4090 上的 OPT-6.7B 推理服务基准测试 |

数据都已锁定：WikiText-2 raw 来自 `Salesforce/wikitext`，C4 英文验证集来自 `allenai/c4`，两者都固定在特定版本，OPT-1.3B 和 OPT-6.7B 也是如此。校准窗口只取自 WikiText-2 训练集，留出集从不参与校准、排序或 α 的选择。区间为 95% 百分位区间，来自按文档进行的 10,000 次配对 bootstrap 抽样，种子为 24906。

## 演示页面

[演示](https://jumincho.github.io/smoothquant-budget/)是 `site/` 中的一个静态页面，没有构建步骤，也没有依赖。它读取 `results/findings.json`，因此显示的正是记录下来的数字。页面中的像素画是有意为之：INT8 张量本身就是一个整数网格，所以首屏大图每个值画一个像素，预算图每个组画一个像素。α 滑块运行在模拟矩阵上，页面上也注明了这一点。

```bash
bash scripts/build_site.sh _site
python -m http.server --directory _site 8000
```

## 项目结构

```text
src/sqbudget/
  budget.py      组、布局和额外缩放因子计数（标准库）
  stats.py       按文档的配对 bootstrap（标准库）
  findings.py    构建并验证 results/findings.json（标准库）
  cli.py         sqbudget 命令
  quant.py       伪量化、折叠后的 LayerNorm 和线性层（PyTorch）
  opt.py         OPT 的校准、平滑和评估（PyTorch）
  ranking.py     块级排序（PyTorch）
  data.py        锁定版本的 WikiText-2 和 C4 窗口
  int8/          Triton INT8 GEMM 和 GEMV 内核
benchmarks/      INT8 推理服务基准测试
results/         证据和结论
site/            演示页面及其测试
scripts/         页面构建和 README 图表
tests/           pytest 测试套件
```

## 开发

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
node --test site/test/*.test.mjs
python scripts/make_figures.py --check
```

模型测试在 CPU 上运行一个很小的随机 OPT，所以需要 PyTorch，但无需下载。CI 运行这些测试时设置了 `SQBUDGET_REQUIRE_EXTRAS=1`，让缺少的包直接算作失败而不是跳过，同时让 Hugging Face Hub 处于离线状态。Triton 内核测试需要计算能力 8.0 或更高的 CUDA GPU，在其他环境中会跳过。

## 局限性

- 主要研究只涉及一个模型 OPT-1.3B，使用两个校准种子。更大的 OPT 模型和其他模型系列尚未测试。
- 大多数质量数据使用模拟 INT8，即在 FP16 中量化再反量化。真实的有符号 INT8 已在 C4 第 8 分片上验证，结果一致。
- 排序需要 FP16 激活，并且每个组都要做一次单层前向计算，因此开销随组数增长。
- 延迟数据来自一块 GPU 和一种请求形态。批处理和其他 GPU 会改变这些结果。

## 许可证

MIT，见 [LICENSE](LICENSE)。SmoothQuant 是 Xiao 等人的工作，发表于 [ICML 2023](https://arxiv.org/abs/2211.10438)。

## 致谢

本项目 2026 年 12 月的重制（包括演示页面和这些 README）由 Claude 在 Claude Duet 中完成，使用了 [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)。
