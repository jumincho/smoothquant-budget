<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 **繁體中文** | 🇯🇵 [日本語](README.ja.md)

<a href="https://jumincho.github.io/smoothquant-budget/"><img src="docs/banner.svg" alt="OPT-1.3B 的 48 個量化組排成 24 × 2 的像素格，顏色代表每組從較精細的 INT8 縮放因子得到多少好處，平均分佈佈局和排序佈局輪流被圈出" width="880"></a>

# smoothquant-budget

**在 OPT 上實現 SmoothQuant W8A8，並把有限的精細 INT8 縮放因子預算，用在最見效的地方。**

[![CI](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-interactive-338ced.svg)](https://jumincho.github.io/smoothquant-budget/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**[試用示範](https://jumincho.github.io/smoothquant-budget/)**：看看 INT8 如何失去又找回細節，調校 α，並從 48 組之中揀選 8 組使用較精細的縮放因子。

</div>

## 概覽

[SmoothQuant](https://arxiv.org/abs/2211.10438) 令 8 位元權重和 8 位元激活值（W8A8）可以用於大型語言模型。它把每個激活通道除以一個因子，再把對應的權重行乘以同一個因子。乘積不變，但少數數值極大的激活通道不再左右其餘所有通道的 INT8 步長。

本項目在 OPT-1.3B 上重現 SmoothQuant，然後探討一個實際問題。較精細的粒度（權重每個輸出通道一個縮放因子，激活值每個 token 一個）可挽回更多質素，代價是記憶體和頻寬。假如預算只容許 48 個線性層組之中的 8 個用上較精細的縮放因子，應該揀哪 8 個？

- **區塊排序**用 8 個校準窗口量度：把某一組轉為細粒度後，每個解碼器層的輸出誤差下降多少，然後每類保留表現最好的四組。
- 在相同預算下，排序佈局在每個試過的保留數據集上都勝過平均分佈佈局：包括四個 C4 分片和 PG-19 書籍，模擬 INT8 和真實 INT8 皆然。
- 所有結果都有記錄。`sqbudget verify` 毋須 GPU，就能對照隨附的證據，核對本 README 和示範頁面上的每個數字。

`sqbudget` 是一個細小的 Python 套件兼命令列工具。預算計算、證據核對和統計只需用到標準庫。模型程式碼需要 PyTorch 和 Transformers，INT8 kernel 則需要 Triton 和 GPU。

## 結果

### 重現 SmoothQuant

OPT-1.3B 於 WikiText-2 測試集上的結果，共 548 個窗口，每個 512 個 token（合共預測 280,028 個 token）：

| 方法 | 困惑度 |
|---|---:|
| FP16 | 17.386 |
| 簡單 W8A8，粗粒度縮放因子 | 19.258 |
| SmoothQuant W8A8，α = 0.5 | 17.880 |

簡單 W8A8 造成的差距，SmoothQuant 收回了 **73.6%**。

### 較精細縮放因子的預算

C4 英文驗證集第 3 分片，沒有用於校準和排序：962 份文件，2048 個 512 token 的窗口，每個校準種子預測 1,046,528 個 token。最後四個佈局採用平移版 SmoothQuant 方案（α = 0.7，另加中點平移），唯一分別在於哪些組用細粒度。

| 佈局 | 細粒度組數 | 額外權重縮放因子 | PPL，種子 42 | PPL，種子 43 |
|---|---:|---:|---:|---:|
| SmoothQuant，α = 0.5 | 0 | 0 | 18.342 | 18.335 |
| 平移版，無細粒度組 | 0 | 0 | 18.146 | 18.148 |
| 平均分佈 | 8 | 57,328 | 18.136 | 18.143 |
| **排序** | 8 | 57,328 | **18.063** | **18.072** |
| 全部細粒度 | 48 | 343,968 | 18.034 | 18.037 |

排序佈局對比平均分佈佈局，合併兩個種子，以文件為單位做配對 bootstrap：Δ 損失為 **每個 token −0.00398 nats**，95% 區間 [−0.00427, −0.00368]，即 **困惑度 −0.40%**。排序佈局只用上全部組別轉為細粒度所需額外縮放因子的六分之一，便取得其增益的 **71.3%**，平均分佈佈局則只有 6.8%。

### 保留數據上的驗證

同一比較改用排序和主要測試都未見過的文本，並減少細粒度組數，以及用真實的有號 INT8 取代模擬量化：

<img src="docs/figures/confirmations.svg" alt="15 項比較的區間圖。每個排序佈局都勝過同等大小的平均分佈或最闊範圍佈局，區間都在零的左邊。六個排序組與八個不相伯仲，四個稍遜，但仍在 0.001 的界限之內。" width="880">

- 在 C4 第 5、6、8 分片及 PG-19 上，排序佈局於 8、6、4 個細粒度組時都勝過平均分佈佈局，困惑度低 0.38% 至 0.43%。在第 8 分片改用真實 INT8 kernel 亦然（−0.38%）。
- 排序佈局亦勝過「揀校準範圍最闊的組」這條經驗法則（PG-19，6 組，−0.10%）。
- 六個排序組與八個無法分辨。四個可量度出比八個差，但仍在每個 token 0.001 nats 的非劣效界限之內。

### 真實 INT8 kernel

OPT-6.7B 在 RTX 4090 上執行，1,536 token 的提示加 16 個新 token，批次大小為 1，使用 CUDA Graphs，取 16 次計時運行的中位數。全部 8 個測試提示的結果相差都在 0.5 ms 以內。

| 後端 | 延遲 | GPU 記憶體峰值 |
|---|---:|---:|
| PyTorch FP16 | 449.3 ms | 14.13 GB |
| PyTorch INT8 (`aten::_int_mm`) | 418.4 ms | 7.69 GB |
| Triton 融合 INT8 | **275.1 ms** | 7.69 GB |

Triton kernel（提示階段用有號 Tensor Core GEMM，解碼階段用有號 DP4A GEMV，並把重新縮放融合進 kernel）推理時比 FP16 快 **1.63×**，記憶體用量少 **45.6%**。它們的困惑度與 PyTorch INT8 完全一致：在 1,024 個計分 token 上為 12.215，FP16 則為 12.084。

## 運作原理

```mermaid
flowchart LR
    A[WikiText-2 訓練集<br>128 個窗口] --> B[逐通道的<br>激活值範圍]
    B --> C[SmoothQuant 摺入<br>LayerNorm 和線性層]
    A --> D[區塊排序<br>用 8 個窗口]
    C --> D
    D --> E[佈局<br>4 個 QKV + 4 個 FC1 用細粒度]
    C --> F[在保留文本上評估]
    E --> F
    F --> G[以文件為單位的<br>配對 bootstrap]
```

### 粒度

每個 OPT 解碼器層有兩組可以調整粒度：Q、K、V 三個投影合為一組，FC1 為另一組。輸出投影和 FC2 一律維持粗粒度。

| | 權重 | 激活值 |
|---|---|---|
| 粗粒度 | 每個張量一個縮放因子 | 每個 512 token 窗口一個縮放因子 |
| 細粒度 | 每個輸出通道一個縮放因子 | 每個 token 一個縮放因子 |

Q、K、V 的輸出同樣會被量化，所以一個細粒度 QKV 組會為其輸入及這三個輸出都增加縮放因子。

### 平滑化

對於每個輸入通道 `j`，SmoothQuant 計算 `s = max|X_j|^α / max|W_j|^(1 − α)`，把 LayerNorm 的權重和偏差除以 `s`，再把下一個線性層的權重行乘以 `s`。平移版還會把每個激活通道的中點移入 LayerNorm 的偏差，並相應修正線性層的偏差，令 INT8 範圍平均用於正負兩邊。這裏所有平移版的運行都採用 α = 0.7。

### 區塊排序

排序會先執行一次 FP16 模型，在 8 個校準窗口上收集每個解碼器層的輸入。之後針對每一組，只把該組設為細粒度來量化單一層，量度該層相對 FP16 的輸出誤差，並以該層對輸入的改變幅度作基準。目標函數是平均誤差，加上最差四分之一窗口平均值的四分之一。一個組的分數，就是它相比全粗粒度層令目標函數下降了多少。QKV 組的頭四名和 FC1 組的頭四名組成佈局。

### 計算預算

把一個 QKV 組轉為細粒度，會增加 `3 × (hidden − 1)` 個權重縮放因子，以及每個窗口 `6 × 511` 個激活縮放因子。把 FC1 轉為細粒度則分別增加 `ffn − 1` 和 `511` 個。以 OPT-1.3B（hidden 2048，ffn 8192）計，8 組的預算是 57,328 個權重縮放因子和每個窗口 14,308 個激活縮放因子，相當於全部 48 組都轉為細粒度的 16.7%。

## 快速開始

```bash
pip install "sqbudget @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget verify                                  # 核對每個已記錄的數字
sqbudget budget --layout uniform --per-role 4    # 計算某個佈局的額外縮放因子數目
sqbudget --help
```

`verify` 每項核對輸出一行：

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

### 在 GPU 上執行

`model` 可選依賴會加入 PyTorch、Transformers 和數據集讀取器。模型和數據都鎖定在指定的 Hugging Face 版本。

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

`ranked_layout(scores, per_role=4)` 以區塊排序分數做同樣的事，`sqbudget.compare` 則對運行記錄執行以文件為單位的配對 bootstrap。

## 證據

`results/evidence/` 存放上述每個數字背後的運行記錄，`results/findings.json` 則是 README 和示範頁面讀取的摘要。`sqbudget verify` 會從證據重建這份摘要，並核對預算、佈局和 bootstrap 區間。

| 路徑 | 內容 |
|---|---|
| `reproduction/` | WikiText-2 上的 FP16、簡單 W8A8 和 SmoothQuant，種子 42 |
| `ranking/` | 種子 42 和 43 的區塊排序分數 |
| `c4-shard3/` | 兩個種子在 C4 第 3 分片上的五個佈局，連同逐窗口損失 |
| `c4-shard5/`、`c4-shard6/`、`c4-shard8/`、`pg19/` | 各項驗證的配對摘要 |
| `int8/` | 在 RTX 4090 上的 OPT-6.7B 推理服務基準測試 |

數據均已鎖定：WikiText-2 raw 取自 `Salesforce/wikitext`，C4 英文驗證集取自 `allenai/c4`，兩者都固定在特定版本，OPT-1.3B 和 OPT-6.7B 亦一樣。校準窗口只取自 WikiText-2 訓練集，保留數據集從不參與校準、排序或 α 的選擇。區間是以文件為單位、10,000 次配對 bootstrap 抽樣得出的 95% 百分位區間，種子為 24906。

## 示範頁面

[示範](https://jumincho.github.io/smoothquant-budget/)是 `site/` 內的一個靜態網頁，毋須建置，亦沒有任何依賴。它讀取 `results/findings.json`，所以顯示的正是記錄下來的數字。頁面上的像素圖是刻意設計的：INT8 張量本身就是一格格整數，所以主視覺每個值畫一個像素，預算圖則每組畫一個像素。α 滑桿用的是模擬矩陣，頁面上亦有註明。

```bash
bash scripts/build_site.sh _site
python -m http.server --directory _site 8000
```

## 項目結構

```text
src/sqbudget/
  budget.py      組別、佈局和額外縮放因子計數（標準庫）
  stats.py       以文件為單位的配對 bootstrap（標準庫）
  findings.py    建立並核對 results/findings.json（標準庫）
  cli.py         sqbudget 指令
  quant.py       模擬量化、摺入後的 LayerNorm 和線性層（PyTorch）
  opt.py         OPT 的校準、平滑化和評估（PyTorch）
  ranking.py     區塊排序（PyTorch）
  data.py        鎖定版本的 WikiText-2 和 C4 窗口
  int8/          Triton INT8 GEMM 和 GEMV kernel
benchmarks/      INT8 推理服務基準測試
results/         證據和結論
site/            示範頁面及其測試
scripts/         網頁建置和 README 圖表
tests/           pytest 測試套件
```

## 開發

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
node --test site/test/*.test.mjs
python scripts/make_figures.py --check
```

模型測試會在 CPU 上運行一個細小的隨機 OPT，所以需要 PyTorch，但毋須下載。CI 執行這些測試時會設定 `SQBUDGET_REQUIRE_EXTRAS=1`，令缺少套件時判為失敗而非略過，並讓 Hugging Face Hub 保持離線。Triton kernel 測試需要運算能力 8.0 或以上的 CUDA GPU，在其他環境會略過。

## 限制

- 主要研究只涵蓋一個模型 OPT-1.3B，用了兩個校準種子。較大的 OPT 模型和其他模型系列未經測試。
- 大部分質素數據用的是模擬 INT8，即在 FP16 中量化再反量化。真實的有號 INT8 已在 C4 第 8 分片上驗證，結果吻合。
- 排序需要 FP16 激活值，而且每組都要跑一次單層運算，所以成本隨組數增加。
- 延遲數據來自單一 GPU 和單一請求形態。批次處理和換用其他 GPU 都會令結果有所不同。

## 授權

MIT，詳見 [LICENSE](LICENSE)。SmoothQuant 是 Xiao 等人的研究成果，發表於 [ICML 2023](https://arxiv.org/abs/2211.10438)。

## 鳴謝

本項目 2026 年 12 月的重製（包括示範頁面和這些 README）由 Claude 在 Claude Duet 中完成，使用了 [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)。
