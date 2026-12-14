<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 **한국어** | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

<a href="https://jumincho.github.io/smoothquant-budget/"><img src="docs/banner.svg" alt="OPT-1.3B의 양자화 그룹 48개를 24 × 2 픽셀 격자로 놓고, 더 세밀한 INT8 스케일로 얼마나 좋아지는지에 따라 색을 입힌 그림. 균등 배치와 순위 배치가 번갈아 표시됩니다" width="880"></a>

# smoothquant-budget

**OPT용 SmoothQuant W8A8, 그리고 적은 양의 세밀한 INT8 스케일을 가장 효과가 큰 곳에
쓰는 방법.**

[![CI](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/smoothquant-budget/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-interactive-338ced.svg)](https://jumincho.github.io/smoothquant-budget/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**[데모 보기](https://jumincho.github.io/smoothquant-budget/)**: INT8에서 디테일이 사라졌다가 되살아나는
모습을 보고, α를 움직이고, 48개 그룹 중 어떤 8개에 세밀한 스케일을 줄지 직접 골라 보세요.

</div>

## 개요

[SmoothQuant](https://arxiv.org/abs/2211.10438)는 대형 언어 모델에서 8비트 가중치와 8비트 활성값(W8A8)을
쓸 수 있게 해 주는 방법입니다. 활성값의 각 채널을 어떤 배율로 나누고, 그 채널에 맞물리는 가중치 행에는
같은 배율을 곱합니다. 곱셈 결과는 그대로지만, 몇 안 되는 거대한 활성값 채널이 나머지 모든 값의
INT8 간격을 정해 버리는 일은 사라집니다.

이 프로젝트는 OPT-1.3B에서 SmoothQuant를 재현한 뒤 실용적인 질문을 하나 던집니다. 스케일을 더
세밀하게 두면(가중치는 출력 채널마다, 활성값은 토큰마다 스케일 하나) 품질은 더 돌아오지만 메모리와
대역폭이 듭니다. 예산이 48개 선형 그룹 중 8개에만 세밀한 스케일을 허락한다면, 어떤 8개를 골라야 할까요?

- **블록 순위 매기기**는 보정용 구간 8개에서 그룹 하나를 세밀하게 바꿨을 때 디코더 층의 출력 오차가
  얼마나 줄어드는지 재고, 종류별로 가장 좋은 4개 그룹을 남깁니다.
- 같은 예산에서 순위 배치는 시험한 모든 보류 데이터에서 균등 배치보다 좋았습니다. C4 샤드 4개와
  PG-19 책들에서, 시뮬레이션 INT8과 실제 INT8 모두 그랬습니다.
- 모든 결과는 기록으로 남아 있습니다. `sqbudget verify`는 이 README와 데모 페이지의 모든 숫자를 함께
  담긴 기록과 대조합니다. GPU는 필요 없습니다.

`sqbudget`은 작은 Python 패키지이자 명령줄 도구입니다. 예산 계산, 기록 검증, 통계는 표준 라이브러리만
씁니다. 모델 코드에는 PyTorch와 Transformers가, INT8 커널에는 Triton과 GPU가 필요합니다.

## 결과

### SmoothQuant 재현

WikiText-2 테스트 분할에서 OPT-1.3B, 512토큰 구간 548개(예측 토큰 280,028개):

| 방법 | 퍼플렉시티 |
|---|---:|
| FP16 | 17.386 |
| 단순 W8A8, 거친 스케일 | 19.258 |
| SmoothQuant W8A8, α = 0.5 | 17.880 |

SmoothQuant는 단순 W8A8이 벌려 놓은 차이의 **73.6%** 를 메웁니다.

### 세밀한 스케일을 위한 예산

C4 영어 검증 샤드 3은 보정과 순위 매기기에 쓰지 않은 보류 데이터입니다. 문서 962개, 512토큰 구간
2048개로, 보정 시드마다 예측 토큰 1,046,528개입니다. 아래 네 배치는 이동을 더한 SmoothQuant
(α = 0.7과 중점 이동)를 쓰고, 어떤 그룹을 세밀하게 두는지만 다릅니다.

| 배치 | 세밀한 그룹 | 추가 가중치 스케일 | PPL, 시드 42 | PPL, 시드 43 |
|---|---:|---:|---:|---:|
| SmoothQuant, α = 0.5 | 0 | 0 | 18.342 | 18.335 |
| 이동 적용, 세밀한 그룹 없음 | 0 | 0 | 18.146 | 18.148 |
| 균등 배치 | 8 | 57,328 | 18.136 | 18.143 |
| **순위 배치** | 8 | 57,328 | **18.063** | **18.072** |
| 전부 세밀하게 | 48 | 343,968 | 18.034 | 18.037 |

순위 배치와 균등 배치를 두 시드에 걸쳐 문서 단위 대응 부트스트랩으로 비교하면, 토큰당 손실 차이는
**−0.00398 nats**, 95% 구간 [−0.00427, −0.00368], 퍼플렉시티로는 **−0.40%** 입니다. 모든 그룹을
세밀하게 둘 때의 6분의 1인 추가 스케일로, 순위 배치는 그 이득의 **71.3%** 를 얻습니다. 균등 배치는
6.8%에 그칩니다.

### 보류 데이터에서의 확인

순위 매기기도 주 시험도 보지 않은 글에서, 더 적은 세밀한 그룹으로, 시뮬레이션 대신 실제 부호 있는
INT8로 같은 비교를 반복했습니다.

<img src="docs/figures/confirmations.svg" alt="비교 15개의 구간 그림. 순위 배치는 같은 크기의 균등 배치나 범위가 가장 넓은 그룹 배치를 모두 이기며, 구간이 0보다 왼쪽에 있습니다. 순위 그룹 6개는 8개와 같고, 4개는 조금 나쁘지만 0.001 한계 안에 있습니다." width="880">

- 순위 배치는 C4 샤드 5, 6, 8과 PG-19에서 세밀한 그룹 8개, 6개, 4개 모두 균등 배치를 퍼플렉시티
  0.38%에서 0.43% 이겼습니다. 샤드 8에서는 실제 INT8 커널로도 이겼습니다(−0.38%).
- 보정 범위가 가장 넓은 그룹을 고르는 경험칙도 이겼습니다(PG-19, 그룹 6개, −0.10%).
- 순위 그룹 6개는 8개와 구별되지 않습니다. 4개는 8개보다 측정 가능할 만큼 나쁘지만, 토큰당
  0.001 nats라는 비열등성 한계 안에 머뭅니다.

### 실제 INT8 커널

RTX 4090에서 OPT-6.7B, 1,536토큰 프롬프트와 새 토큰 16개, 배치 1, CUDA Graph로 16번 잰 중앙값입니다.
테스트 프롬프트 8개는 서로 0.5 ms 안에서 같았습니다.

| 백엔드 | 지연 시간 | 최대 GPU 메모리 |
|---|---:|---:|
| PyTorch FP16 | 449.3 ms | 14.13 GB |
| PyTorch INT8 (`aten::_int_mm`) | 418.4 ms | 7.69 GB |
| Triton 융합 INT8 | **275.1 ms** | 7.69 GB |

Triton 커널(프롬프트용 부호 있는 Tensor Core GEMM과 디코딩용 부호 있는 DP4A GEMV, 재스케일링은
커널 안에 융합)은 FP16보다 **1.63배** 빠르고 메모리는 **45.6%** 적게 씁니다. 퍼플렉시티는 PyTorch
INT8과 정확히 같으며, 채점한 토큰 1,024개에서 12.215입니다. FP16은 12.084입니다.

## 동작 방식

```mermaid
flowchart LR
    A[WikiText-2 학습 분할<br>구간 128개] --> B[채널별<br>활성값 범위]
    B --> C[SmoothQuant 배율을<br>LayerNorm과 선형층에 접어 넣기]
    A --> D[구간 8개로<br>블록 순위 매기기]
    C --> D
    D --> E[배치<br>QKV 4개 + FC1 4개 세밀]
    C --> F[보류 데이터에서 평가]
    E --> F
    F --> G[문서 단위<br>대응 부트스트랩]
```

### 세밀도

OPT 디코더 층마다 세밀도를 바꿀 수 있는 그룹이 두 개 있습니다. Q, K, V 프로젝션을 묶은 그룹과
FC1입니다. 출력 프로젝션과 FC2는 항상 거친 스케일로 둡니다.

| | 가중치 | 활성값 |
|---|---|---|
| 거친 스케일 | 텐서마다 스케일 하나 | 512토큰 구간마다 스케일 하나 |
| 세밀한 스케일 | 출력 채널마다 스케일 하나 | 토큰마다 스케일 하나 |

Q, K, V의 출력도 양자화하므로, QKV 그룹을 세밀하게 두면 입력과 그 세 출력의 스케일이 함께 늘어납니다.

### 평활화

SmoothQuant는 입력 채널 `j`마다 `s = max|X_j|^α / max|W_j|^(1 − α)`를 계산하고, LayerNorm의
가중치와 편향을 `s`로 나누며, 다음 선형층 가중치의 해당 행에 `s`를 곱합니다. 이동을 더한 변형은
활성값 채널마다 중점을 LayerNorm 편향 쪽으로 옮기고 선형층 편향을 그만큼 보정해서, INT8 범위를
양수와 음수에 고르게 씁니다. 이동을 적용한 실행은 모두 α = 0.7을 씁니다.

### 블록 순위 매기기

먼저 FP16 모델을 한 번 돌려 보정 구간 8개에서 각 디코더 층의 입력을 모읍니다. 그다음 그룹마다 그
그룹만 세밀하게 둔 채 층 하나를 양자화하고, 층 출력의 오차를 FP16과 비교해 재며, 층이 입력을 바꾸는
정도로 나눠 상대값으로 만듭니다. 목표값은 평균 오차에 가장 나쁜 4분의 1 구간 평균의 4분의 1을 더한
값이고, 그룹의 점수는 모두 거친 층보다 이 목표값을 얼마나 낮추는지입니다. 점수가 가장 높은 QKV
그룹 4개와 FC1 그룹 4개가 배치가 됩니다.

### 예산 세기

QKV 그룹을 세밀하게 바꾸면 가중치 스케일 `3 × (hidden − 1)`개와 구간마다 활성값 스케일 `6 × 511`개가
늘어납니다. FC1은 `ffn − 1`개와 `511`개입니다. OPT-1.3B(hidden 2048, ffn 8192)에서 그룹 8개의 예산은
가중치 스케일 57,328개와 구간마다 활성값 스케일 14,308개로, 48개 그룹을 모두 세밀하게 둘 때의 16.7%입니다.

## 빠른 시작

```bash
pip install "sqbudget @ git+https://github.com/jumincho/smoothquant-budget"

sqbudget verify                                  # 기록된 숫자를 모두 검증
sqbudget budget --layout uniform --per-role 4    # 배치의 추가 스케일 세기
sqbudget --help
```

`verify`는 검사마다 한 줄을 출력합니다.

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

### GPU에서

`model` 추가 패키지는 PyTorch, Transformers, 데이터셋 읽기 도구를 더합니다. 모델과 데이터는 Hugging
Face의 정확한 리비전으로 고정되어 있습니다.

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

`ranked_layout(scores, per_role=4)`는 블록 순위 점수로 같은 일을 하고, `sqbudget.compare`는 실행
기록으로 문서 단위 대응 부트스트랩을 돌립니다.

## 기록

`results/evidence/`에는 위 숫자 뒤에 있는 실행 기록이 모두 들어 있고, `results/findings.json`은
README와 데모 페이지가 읽는 요약입니다. `sqbudget verify`는 기록에서 요약을 다시 만들고 예산, 배치,
부트스트랩 구간을 검사합니다.

| 경로 | 내용 |
|---|---|
| `reproduction/` | WikiText-2에서 FP16, 단순 W8A8, SmoothQuant, 시드 42 |
| `ranking/` | 시드 42와 43의 블록 순위 점수 |
| `c4-shard3/` | 두 시드에서 C4 샤드 3의 다섯 배치, 구간별 손실 포함 |
| `c4-shard5/`, `c4-shard6/`, `c4-shard8/`, `pg19/` | 확인 실험의 대응 비교 요약 |
| `int8/` | RTX 4090에서 OPT-6.7B 서빙 벤치마크 |

데이터는 고정되어 있습니다. WikiText-2 원문은 `Salesforce/wikitext`에서, C4 영어 검증 분할은
`allenai/c4`에서 고정 리비전으로 받고, OPT-1.3B와 OPT-6.7B도 고정 리비전을 씁니다. 보정 구간은
WikiText-2 학습 분할에서만 뽑고, 보류 데이터는 보정에도, 순위 매기기에도, α를 고르는 데도 쓰지
않습니다. 구간은 문서 단위 대응 부트스트랩 10,000번에서 얻은 95% 백분위 구간이며 시드는 24906입니다.

## 데모 페이지

[데모](https://jumincho.github.io/smoothquant-budget/)는 `site/`에 있는 정적 페이지로, 빌드 단계도
의존성도 없습니다. `results/findings.json`을 읽으므로 기록된 숫자를 그대로 보여 줍니다. 픽셀
그림에는 이유가 있습니다. INT8 텐서는 정수의 격자라서 첫 화면은 값 하나를 픽셀 하나로 그리고,
예산 지도는 그룹 하나를 픽셀 하나로 그립니다. α 슬라이더는 시뮬레이션 행렬로 동작하며 화면에도
그렇게 적혀 있습니다.

```bash
bash scripts/build_site.sh _site
python -m http.server --directory _site 8000
```

## 프로젝트 구조

```text
src/sqbudget/
  budget.py      그룹, 배치, 추가 스케일 계산 (표준 라이브러리)
  stats.py       문서 단위 대응 부트스트랩 (표준 라이브러리)
  findings.py    results/findings.json 생성과 검증 (표준 라이브러리)
  cli.py         sqbudget 명령
  quant.py       가짜 양자화, 배율을 접어 넣은 LayerNorm과 선형층 (PyTorch)
  opt.py         OPT의 보정, 평활화, 평가 (PyTorch)
  ranking.py     블록 순위 매기기 (PyTorch)
  data.py        고정된 WikiText-2와 C4 구간
  int8/          Triton INT8 GEMM과 GEMV 커널
benchmarks/      INT8 서빙 벤치마크
results/         기록과 요약
site/            데모 페이지와 테스트
scripts/         페이지 빌드와 README 그림
tests/           pytest 테스트
```

## 개발

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
node --test site/test/*.test.mjs
python scripts/make_figures.py --check
```

모델 테스트는 CPU에서 작은 무작위 OPT로 돌기 때문에 PyTorch는 필요하지만 다운로드는 필요 없습니다.
CI는 `SQBUDGET_REQUIRE_EXTRAS=1`로 이 테스트를 돌려 패키지가 없으면 건너뛰지 않고 실패하게 하며,
Hugging Face Hub는 오프라인으로 둡니다. Triton 커널 테스트는 compute capability 8.0 이상인 CUDA GPU가
필요하고, 그 밖의 환경에서는 건너뜁니다.

## 한계

- 주 실험은 모델 하나(OPT-1.3B)와 보정 시드 두 개입니다. 더 큰 OPT 모델과 다른 모델 계열은 시험하지
  않았습니다.
- 품질 숫자 대부분은 FP16에서 양자화와 역양자화를 하는 시뮬레이션 INT8입니다. 실제 부호 있는 INT8은
  C4 샤드 8에서 확인했고 결과가 일치했습니다.
- 순위 매기기는 FP16 활성값과 그룹마다 층 한 번의 계산이 필요해서, 그룹이 많아질수록 비용이 늘어납니다.
- 지연 시간 숫자는 GPU 하나와 요청 형태 하나에서 나왔습니다. 배치 크기나 GPU가 달라지면 바뀝니다.

## 라이선스

MIT, [LICENSE](LICENSE)를 보세요. SmoothQuant는 Xiao 외의 연구입니다,
[ICML 2023](https://arxiv.org/abs/2211.10438).

## 크레딧

이 프로젝트의 2026년 12월 리메이크는 데모 페이지와 README까지 포함해 Claude가 Claude Duet에서
작업했으며, [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)를 사용했습니다.
