<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 **日本語**

<a href="https://jumincho.github.io/smoothquant-budget/"><img src="docs/banner.svg" alt="OPT-1.3B の 48 個の量子化グループを 24 × 2 のピクセルグリッドに並べ、細かい INT8 スケールでどれだけ改善するかで色分けした図。等間隔のレイアウトとランキングによるレイアウトを順に丸で囲んでいます" width="880"></a>

# smoothquant-budget

**OPT 向けの SmoothQuant W8A8 と、細かい INT8 スケールの限られた予算を最も効く箇所に割り当てる方法。**

[![CI](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-interactive-338ced.svg)](https://jumincho.github.io/smoothquant-budget/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**[デモを試す](https://jumincho.github.io/smoothquant-budget/)**：INT8 で細部が失われて戻る様子を見たり、α を動かしたり、48 グループのうちどの 8 つを細かいスケールにするかを選んだりできます。

</div>

## 概要

[SmoothQuant](https://arxiv.org/abs/2211.10438) は、大規模言語モデルで 8 ビットの重みと 8 ビットの活性化（W8A8）を使えるようにする手法です。各活性化チャネルをある係数で割り、対応する重みの行に同じ係数を掛けます。積は変わりませんが、ごく一部の巨大な活性化チャネルが他のすべての INT8 ステップ幅を決めてしまうことはなくなります。

このプロジェクトでは、OPT-1.3B で SmoothQuant を再現したうえで、実用上の問いを立てます。粒度を細かくする（重みは出力チャネルごと、活性化はトークンごとに 1 つのスケールを持たせる）ほど品質は戻りますが、メモリと帯域幅を消費します。予算の都合で 48 個の線形層グループのうち 8 個にしか細かいスケールを使えないとしたら、どの 8 個を選ぶべきでしょうか。

- **ブロックランキング**は、8 個のキャリブレーションウィンドウで、あるグループを細かくしたときに各デコーダ層の出力誤差がどれだけ下がるかを測り、種類ごとに上位 4 グループを残します。
- 同じ予算で比べると、試したすべてのホールドアウトセットで、ランキングによるレイアウトが等間隔のレイアウトを上回りました。対象は C4 の 4 シャードと PG-19 の書籍で、シミュレーションの INT8 と実際の INT8 の両方で確認しています。
- すべての結果を記録しています。`sqbudget verify` は、この README とデモページに載っているすべての数値を、同梱のエビデンスと照合して確認します。GPU は不要です。

`sqbudget` は小さな Python パッケージ兼コマンドラインツールです。予算の計算、エビデンスのチェック、統計処理には標準ライブラリしか使いません。モデルのコードには PyTorch と Transformers が、INT8 カーネルには Triton と GPU が必要です。

## 結果

### SmoothQuant の再現

WikiText-2 テスト分割での OPT-1.3B の結果です。512 トークンのウィンドウ 548 個（予測トークン数 280,028）を使っています：

| 手法 | パープレキシティ |
|---|---:|
| FP16 | 17.386 |
| 単純な W8A8、粗いスケール | 19.258 |
| SmoothQuant W8A8、α = 0.5 | 17.880 |

単純な W8A8 で生じる差のうち **73.6%** を SmoothQuant が埋めます。

### 細かいスケールの予算

C4 英語 validation のシャード 3 を使います。キャリブレーションにもランキングにも使っていないデータで、962 文書、512 トークンのウィンドウ 2048 個、キャリブレーションシードごとに予測トークン 1,046,528 個です。最後の 4 つのレイアウトはシフト付き SmoothQuant（α = 0.7 に中点シフトを加えたもの）を使い、どのグループを細かくするかだけが異なります。

| レイアウト | 細かいグループ数 | 追加の重みスケール | PPL、シード 42 | PPL、シード 43 |
|---|---:|---:|---:|---:|
| SmoothQuant、α = 0.5 | 0 | 0 | 18.342 | 18.335 |
| シフト付き、細かいグループなし | 0 | 0 | 18.146 | 18.148 |
| 等間隔 | 8 | 57,328 | 18.136 | 18.143 |
| **ランキング** | 8 | 57,328 | **18.063** | **18.072** |
| すべて細かく | 48 | 343,968 | 18.034 | 18.037 |

ランキングと等間隔を比べ、2 つのシードをまとめて文書単位の対応ありブートストラップで評価すると、Δ 損失は **トークンあたり −0.00398 nats**、95% 区間は [−0.00427, −0.00368]、パープレキシティでは **−0.40%** になります。すべてのグループを細かくする場合の 6 分の 1 の追加スケールで、ランキングのレイアウトはその改善幅の **71.3%** を得ます。等間隔のレイアウトでは 6.8% にとどまります。

### ホールドアウトでの確認

ランキングにもメインのテストにも使っていないテキストで、細かいグループを減らし、シミュレーションの量子化の代わりに実際の符号付き INT8 も使って、同じ比較を行いました：

<img src="docs/figures/confirmations.svg" alt="15 件の比較の区間プロット。どのランキングレイアウトも、同じサイズの等間隔レイアウトまたはレンジ最大のレイアウトを上回り、区間はすべて 0 より左にあります。ランキングの 6 グループは 8 グループと同等で、4 グループはわずかに劣りますが 0.001 のマージン内です。" width="880">

- C4 のシャード 5、6、8 と PG-19 で、細かいグループが 8、6、4 個のいずれの場合もランキングが等間隔を上回り、パープレキシティの差は 0.38% から 0.43% でした。シャード 8 では実際の INT8 カーネルでも同様です（−0.38%）。
- キャリブレーション時のレンジが最も広いグループを選ぶという経験則にも、ランキングが勝ちます（PG-19、6 グループ、−0.10%）。
- ランキングの 6 グループは 8 グループと見分けがつきません。4 グループは 8 グループより劣ることが測定で確認できますが、トークンあたり 0.001 nats の非劣性マージン内に収まります。

### 実際の INT8 カーネル

RTX 4090 上の OPT-6.7B で、プロンプト 1,536 トークンに新規トークン 16 個、バッチサイズ 1、CUDA Graphs を使って 16 回計測した中央値です。8 個のテストプロンプトはすべて互いに 0.5 ms 以内に収まります。

| バックエンド | レイテンシ | ピーク GPU メモリ |
|---|---:|---:|
| PyTorch FP16 | 449.3 ms | 14.13 GB |
| PyTorch INT8 (`aten::_int_mm`) | 418.4 ms | 7.69 GB |
| Triton 融合 INT8 | **275.1 ms** | 7.69 GB |

Triton カーネル（プロンプト処理には符号付き Tensor Core GEMM、デコードには符号付き DP4A GEMV を使い、再スケーリングをカーネル内に融合したもの）は、FP16 より **1.63×** 速く、メモリ使用量は **45.6%** 少なくなります。パープレキシティは PyTorch INT8 と完全に一致し、スコア対象の 1,024 トークンで 12.215 です（FP16 は 12.084）。

## 仕組み

```mermaid
flowchart LR
    A[WikiText-2 学習データ<br>128 ウィンドウ] --> B[チャネルごとの<br>活性化レンジ]
    B --> C[SmoothQuant を<br>LayerNorm と線形層に畳み込む]
    A --> D[ブロックランキング<br>8 ウィンドウで実施]
    C --> D
    D --> E[レイアウト<br>QKV 4 個 + FC1 4 個を細かく]
    C --> F[ホールドアウトのテキストで評価]
    E --> F
    F --> G[文書単位の<br>対応ありブートストラップ]
```

### 粒度

OPT の各デコーダ層には、粒度を変えられるグループが 2 つあります。Q、K、V の射影をまとめたものと、FC1 です。出力射影と FC2 は常に粗いままです。

| | 重み | 活性化 |
|---|---|---|
| 粗い | テンソルごとに 1 スケール | 512 トークンのウィンドウごとに 1 スケール |
| 細かい | 出力チャネルごとに 1 スケール | トークンごとに 1 スケール |

Q、K、V の出力も量子化されるため、細かい QKV グループでは、入力とこれら 3 つの出力の分だけスケールが増えます。

### スムージング

各入力チャネル `j` について、SmoothQuant は `s = max|X_j|^α / max|W_j|^(1 − α)` を計算し、LayerNorm の重みとバイアスを `s` で割り、次の線形層の重みの行に `s` を掛けます。シフト付きの変種では、さらに各活性化チャネルの中点を LayerNorm のバイアスに移し、それに合わせて線形層のバイアスを補正します。これにより INT8 のレンジを正負の両側で均等に使えます。ここでのシフト付きの実行はすべて α = 0.7 です。

### ブロックランキング

ランキングではまず FP16 モデルを 1 回実行し、8 個のキャリブレーションウィンドウで各デコーダ層の入力を集めます。次にグループごとに、そのグループだけを細かくして 1 つの層を量子化し、FP16 に対するその層の出力誤差を、層が入力をどれだけ変えるかに対する相対値として測ります。目的関数は、平均誤差に、最も悪い 4 分の 1 のウィンドウでの平均の 4 分の 1 を足したものです。グループのスコアは、すべて粗い層と比べてその目的関数をどれだけ下げるかで決まります。QKV グループの上位 4 つと FC1 グループの上位 4 つでレイアウトを構成します。

### 予算の数え方

QKV グループを細かくすると、重みスケールが `3 × (hidden − 1)` 個、活性化スケールがウィンドウごとに `6 × 511` 個増えます。FC1 を細かくすると、それぞれ `ffn − 1` 個と `511` 個増えます。OPT-1.3B（hidden 2048、ffn 8192）では、8 グループの予算は重みスケール 57,328 個とウィンドウあたり活性化スケール 14,308 個で、48 グループすべてを細かくした場合の 16.7% です。

## クイックスタート

```bash
pip install "sqbudget @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget verify                                  # 記録されたすべての数値を確認する
sqbudget budget --layout uniform --per-role 4    # レイアウトの追加スケール数を数える
sqbudget --help
```

`verify` はチェックごとに 1 行を出力します：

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

### GPU での実行

`model` extra を入れると、PyTorch、Transformers、データセットのリーダーが追加されます。モデルとデータは Hugging Face の特定のリビジョンに固定しています。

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

`ranked_layout(scores, per_role=4)` はブロックランキングのスコアから同じことを行い、`sqbudget.compare` は実行記録に対して文書単位の対応ありブートストラップを実行します。

## エビデンス

`results/evidence/` には上記すべての数値の根拠となる実行記録が入っており、`results/findings.json` は README とデモページが読み込むサマリーです。`sqbudget verify` はエビデンスからサマリーを再構築し、予算、レイアウト、ブートストラップ区間をチェックします。

| パス | 内容 |
|---|---|
| `reproduction/` | WikiText-2 での FP16、単純な W8A8、SmoothQuant（シード 42） |
| `ranking/` | シード 42 と 43 のブロックランキングスコア |
| `c4-shard3/` | 両シードでの C4 シャード 3 上の 5 つのレイアウトと、ウィンドウごとの損失 |
| `c4-shard5/`、`c4-shard6/`、`c4-shard8/`、`pg19/` | 各確認実験の対応ありサマリー |
| `int8/` | RTX 4090 での OPT-6.7B のサービングベンチマーク |

データは固定しています。WikiText-2 raw は `Salesforce/wikitext` から、C4 英語 validation は `allenai/c4` から、どちらも固定リビジョンで取得しており、OPT-1.3B と OPT-6.7B も固定リビジョンです。キャリブレーションウィンドウは WikiText-2 の学習用分割だけから取り、ホールドアウトセットはキャリブレーション、ランキング、α の選択のいずれにも使いません。区間は、文書単位の対応ありブートストラップ 10,000 回（シード 24906）による 95% パーセンタイル区間です。

## デモページ

[デモ](https://jumincho.github.io/smoothquant-budget/)は `site/` にある静的ページで、ビルド手順も依存関係もありません。`results/findings.json` を読み込むので、記録された数値をそのまま表示します。ピクセル画は意図したものです。INT8 テンソルは整数のグリッドなので、ヒーロー画像は値 1 つにつき 1 ピクセル、予算マップはグループ 1 つにつき 1 ピクセルで描いています。α スライダーはシミュレーションの行列で動いており、ページ上でもそう明記しています。

```bash
bash scripts/build_site.sh _site
python -m http.server --directory _site 8000
```

## プロジェクト構成

```text
src/sqbudget/
  budget.py      グループ、レイアウト、追加スケール数の計算（標準ライブラリ）
  stats.py       文書単位の対応ありブートストラップ（標準ライブラリ）
  findings.py    results/findings.json の生成と検証（標準ライブラリ）
  cli.py         sqbudget コマンド
  quant.py       疑似量子化、スケールを折り込んだ LayerNorm と線形層（PyTorch）
  opt.py         OPT のキャリブレーション、スムージング、評価（PyTorch）
  ranking.py     ブロックランキング（PyTorch）
  data.py        固定された WikiText-2 と C4 のウィンドウ
  int8/          Triton の INT8 GEMM と GEMV カーネル
benchmarks/      INT8 サービングのベンチマーク
results/         エビデンスと結果のまとめ
site/            デモページとそのテスト
scripts/         ページのビルドと README の図
tests/           pytest のテストスイート
```

## 開発

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
node --test site/test/*.test.mjs
python scripts/make_figures.py --check
```

モデルのテストは小さなランダム OPT を CPU で動かすので、PyTorch は必要ですがダウンロードは不要です。CI では `SQBUDGET_REQUIRE_EXTRAS=1` を設定し、Hugging Face Hub をオフラインにした状態で実行します。この設定により、パッケージが足りない場合はスキップではなく失敗になります。Triton カーネルのテストには compute capability 8.0 以上の CUDA GPU が必要で、それ以外の環境ではスキップされます。

## 制限事項

- 主な検証は OPT-1.3B の 1 モデルとキャリブレーションシード 2 つに限られます。より大きな OPT モデルや他のモデルファミリーは試していません。
- 品質の数値の大半はシミュレーションの INT8 によるもので、FP16 上で量子化と逆量子化を行っています。実際の符号付き INT8 は C4 シャード 8 で確認し、結果は一致しました。
- ランキングには FP16 の活性化と、グループごとに 1 回の層の計算が必要なため、コストはグループ数に応じて増えます。
- レイテンシの数値は 1 台の GPU と 1 つのリクエスト形状で測ったものです。バッチ処理や他の GPU では変わります。

## ライセンス

MIT です。[LICENSE](LICENSE) を参照してください。SmoothQuant は Xiao らによる研究で、[ICML 2023](https://arxiv.org/abs/2211.10438) で発表されました。

## クレジット

2026 年 12 月のリメイク（デモページとこれらの README を含む）は Claude が Claude Duet で行い、[Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer) を利用しました。
