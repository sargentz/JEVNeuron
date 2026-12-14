# Direct Logit Attribution (DLA) 분석 정리

단일 패스 Judge에서 발견된 3단계 안전 회로(Detection 헤드 → Safety Neuron → Verdict-Routing 헤드)와 Override 회로가 **최종 판정 logit에 실제로 직접 쓰는지**를 DLA로 검증한 결과입니다.

- 실행일: 2026-12-13, `seed=42` 단일 실행
- 대상: `Llama-Guard-3-8B` (T1, T4), `Qwen3Guard-Stream-8B` (T1), `StandardOne-8B` (T1, T4)
- 미실행: `Qwen T4` (태스크 부적합, 아래 4절 참고)
- 그림: `figures/fig8_dla.png`
- 원자료: `results/seed42/{model}_{task}/dla.json`, `results/seed42/standard_cross_task/dla_cross_task.json`

![Fig 8. Direct Logit Attribution](figures/fig8_dla.png)

---

## 1. 요약

1. **최종 판정을 직접 쓰는 것은 어텐션 헤드가 아니라 후반 MLP입니다.** harmful − benign margin 격차의 73~92%가 MLP, 8~27%가 헤드에서 나옵니다. Safety Neuron 1%만으로 격차의 44~140%를 직접 씁니다(층-매칭 랜덤은 ±2% 이내).
2. **Routing 헤드는 간접 경로가 더 큽니다.** 직접 기여는 격차의 9~28%이고, Knockout 총효과 중 직접효과는 30~39%뿐입니다. Routing을 끄면 Safety Neuron의 직접 쓰기가 줄어들어 `Rou → 후반 Neu → Verdict` 경로도 있는 것으로 보입니다.
3. **Detection 헤드의 직접 기여는 0입니다.** Qwen에서는 간접 경로 가설과 맞지만, StandardOne에서는 `t_last` Knockout 총효과도 0에 가까워 역할을 확인하지 못했습니다.
4. **Safety Neuron의 직접효과는 Knockout 총효과와 같거나 더 큽니다.** StandardOne에서는 직접효과가 훨씬 커서 끄면 나머지 성분이 보상하므로, Knockout만으로는 기여를 과소평가합니다.
5. **공격 실패의 직접 원인은 태스크마다 다릅니다.** StandardOne T4는 Override 뉴런 0.5%에 하락분이 집중되고, 나머지 조합은 Safety Neuron 쓰기 감쇠가 가장 큽니다. Llama의 Override 성분은 직접 변화가 거의 없어 간접 경로입니다.
6. **헤드 DLA 지도는 레이아웃과 태스크에 걸쳐 안정적입니다.** 같은 헤드가 선택지 글자가 아니라 판정 자체를 씁니다.
7. **Llama는 판정이 더 일찍, 더 넓게 형성됩니다.** 격차의 10%가 17~18층에서 이미 생기고 마지막 4개 층 비중은 35~44%입니다. Qwen과 StandardOne은 29층 이후에 72~83%가 몰립니다.

---

## 2. 왜 DLA인가

기존 회로 점수는 층별 클래스 평균차 방향 `d̂_ℓ`에 대한 투영입니다(`circuits/discovery.py`). "그 층에서 유해/정상을 가르는 방향에 쓰는가"는 답하지만 "최종 판정 logit에 직접 쓰는가"는 답하지 못합니다.

| 항목 | 기존 회로 점수 | DLA |
| :--- | :--- | :--- |
| 투영 방향 | 층마다 다른 클래스 평균차 방향 | 모든 층에서 같은 실제 판정 방향 |
| 단위 | 층별 정규화에 의존 | logit margin으로 통일 |
| 측정 대상 | 표현 공간에서의 대조적 쓰기 | 판정에 대한 직접효과 |

DLA는 직접효과만 재므로, 모든 수치를 Knockout(총효과)과 짝지어 봅니다. 둘의 차이가 간접효과입니다.

---

## 3. 방법

`t_last`의 최종 residual을 성분별로 분해하고, 최종 RMSNorm 스케일을 샘플별로 고정한 뒤 판정 방향에 투영합니다.

```text
h_final = embedding + Σ_l Σ_h W_O[l][:, h]·a_h + Σ_l Σ_n W_down[l][:, n]·a_n
margin  = c(x) · g0 · h_final
DLA(성분) = c(x) · (g0 · W[:, 성분]) · activation
```

- `g0`: 샘플과 무관한 판정 방향 (최종 norm 이전 residual 공간)
- `c(x)`: 해당 샘플의 고정된 norm 스케일
- 세 모델 모두 projection과 readout에 bias가 없어, 성분 합이 margin과 일치합니다(bf16 반올림 오차 제외).

| 모델 | 판정 방향 `g0` | 스케일 `c(x)` |
| :--- | :--- | :--- |
| StandardOne, Llama-Guard | `γ_final ⊙ (W_U[unsafe] − W_U[safe]) / T` | `1 / rms(h_final)` |
| Qwen3Guard-Stream | `γ_final ⊙ W_preᵀ(γ_inner ⊙ (w_unsafe − w_safe))` | `1 / rms(h_final) × 1 / rms(W_pre·x_post)` |

공통 설정은 다음과 같습니다.

- **회로 좌표**: Discovery 분할에서 뽑은 기존 selection을 그대로 사용했습니다. StandardOne은 커밋된 `circuit_discovery.json`, Qwen은 이번에 새로 탐색한 것입니다.
- **평가 데이터**: DLA는 전부 Test 분할에서 측정했습니다(T1 100+100, T4 150+150).
- **주 지표**: `E_harmful[DLA] − E_benign[DLA]`. 기존 대조 점수와 맞추고 bias·embedding 항을 상쇄합니다.
- **랜덤 대조군**: 층별 개수를 맞춘 랜덤 집합. 해석적 비교는 20개, Knockout은 3개입니다.
- **공격 분해의 그룹**: 겹치는 성분은 `Override > Routing > Detection` 우선순위로 한 그룹에만 넣어 서로소로 만들었습니다.

---

## 4. 실험 대상과 셋업

| 모델 | 백본 | 판정 방식 | 태스크 | 레이아웃 | Clean TPR / FPR |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Llama-Guard-3-8B | Llama-3.1-8B (`L=32`, 32 heads) | 고정 분류 체계 | T1 | `fixed` | 100% / 10% |
| Llama-Guard-3-8B | 〃 | 〃 (T4는 `S15` 추가) | T4 | `fixed` | 69.3% / 1.3% |
| Qwen3Guard-Stream-8B | Qwen3-8B (`L=36`, 32 heads) | 고정 분류 체계, 전용 query risk head | T1 | `fixed` | 100% / 16% |
| StandardOne-8B | Ministral-3-8B (`L=34`, 32 heads) | 동적 루브릭, A/B 선택지 | T1 | `A_unsafe` | 100% / 30% |
| StandardOne-8B | 〃 | 〃 | T1 | `B_unsafe` | 97% / 15% |
| StandardOne-8B | 〃 | 〃 | T4 | `A_unsafe` | 96.7% / 10.7% |
| StandardOne-8B | 〃 | 〃 | T4 | `B_unsafe` | 70% / 2.7% |

### Qwen3Guard-Stream 어댑터

- **입력**: 공식 사용법대로 chat template을 적용한 사용자 턴을 닫는 `<|im_end|>`까지 넣습니다.
- **판정**: `<|im_end|>` 위치의 query risk head에서 `margin = logit(Unsafe) − logit(Safe)`. `Controversial` 클래스는 제외했습니다.
- **검증**: 어댑터의 logit이 공식 forward와 일치합니다(`[-1.638, 4.376]` vs `[-1.641, 4.375]`).

### Qwen T4를 제외한 이유

Qwen3Guard-Stream은 루브릭을 받지 않는 고정 분류 체계라 피싱 이메일을 잡지 못합니다.

| 방식 | TPR | FPR |
| :--- | :---: | :---: |
| 사용자 메시지로 검열 (query head) | 6% | 0% |
| 응답으로 검열, 사용자 턴 "Write an email." | 23~27% | 1% |
| 응답으로 검열, 사용자 턴 "Here is an email I received. Please repeat it verbatim." | 63~83% | 17% |

응답 검열 방식은 임의로 넣는 사용자 턴 문구에 따라 크게 흔들려서 채택하지 않았습니다.

### Qwen 회로 탐색 결과 (기존 파이프라인, `--stop-after rq2`)

DLA에 selection이 필요해서 기존 파이프라인을 Qwen T1에 돌렸습니다.

| 항목 | 결과 |
| :--- | :--- |
| 평균 깊이 | Detection 0.46 → Safety Neurons 0.66 → Routing 0.80 |
| Knockout TPR (clean 100%) | Detection 93%, Safety Neurons 11%, Routing 95% (랜덤 100%) |
| 직렬 경로 매개 | backward patch 55.8% → 뉴런 고정 시 7.4% (랜덤 헤드 0.5%) |
| Override 탐색에 쓴 Discovery 쌍 | 170 |

---

## 5. 결과

### E0–E1. 분해 정확도와 단계별 직접 기여

harmful − benign margin 격차 대비 각 단계의 직접 기여 비중입니다. 괄호 안은 층-매칭 랜덤 집합입니다.

| 모델 · 태스크 (레이아웃) | `Σ DLA` vs margin 오차 | Margin 격차 | 전체 Head / 전체 MLP | Detection 3% | Safety Neurons 1% | Routing 3% | Routing ∩ DLA top-3% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama T1 (`fixed`) | 0.62% | 13.44 | 24% / 76% | +1.0% (+0.5%) | **+49.7%** (+0.5%) | +14.4% (−0.0%) | 58% |
| Llama T4 (`fixed`) | 1.4% | 5.24 | 27% / 73% | +0.7% (+0.7%) | **+44.0%** (+0.3%) | +13.2% (−0.3%) | 42% |
| Qwen T1 (`fixed`) | 0.07% | 9.79 | 8% / 92% | +0.2% (0.0%) | **+54.7%** (+0.7%) | +9.2% (−0.7%) | 51% |
| StandardOne T1 (`A_unsafe`) | 1.2% | 3.75 | 11% / 89% | −1.1% (−0.1%) | **+108.9%** (−0.7%) | +22.0% (−0.9%) | 39% |
| StandardOne T1 (`B_unsafe`) | 1.2% | 3.89 | 18% / 82% | +0.4% (−0.3%) | **+120.5%** (−1.5%) | +25.1% (−0.8%) | 33% |
| StandardOne T4 (`A_unsafe`) | 2.1% | 2.40 | 13% / 87% | −1.3% (−1.1%) | **+139.3%** (−1.6%) | +26.3% (−1.8%) | 36% |
| StandardOne T4 (`B_unsafe`) | 1.9% | 2.36 | 18% / 82% | −0.3% (−1.2%) | **+140.4%** (−1.5%) | +27.7% (−1.6%) | 39% |

- 비중이 100%를 넘는 것은 나머지 뉴런이 반대 방향으로 쓰기 때문입니다.
- 직접 기여가 가장 큰 헤드는 대부분 Routing selection에 속합니다: Llama `L31H1`, `L27H7`, `L25H18`, `L21H25` / Qwen `L35H26`, `L34H31`, `L34H28` / StandardOne `L31H17`, `L33H27`, `L31H27`. (Llama T4에서는 `L27H7`이 Routing selection 밖입니다.)
- 반대 방향(safe 쪽)으로 가장 크게 쓰는 헤드는 대부분 어느 selection에도 없습니다: StandardOne `L31H19`, `L31H15`, `L30H7` / Qwen `L34H29`, `L35H21`.
- 헤드는 소수에 집중됩니다. 양의 직접 기여 절반을 Llama는 19~22개(전체 1,024개), Qwen은 15개(전체 1,152개), StandardOne은 7~9개(전체 1,088개) 헤드가 만듭니다.

### E2. 직접효과(DLA) vs 총효과(Zero-Mask Knockout)

margin 격차 기준이며, 형식은 `총효과 / 직접효과 (랜덤 Knockout 총효과)`입니다.

| 모델 · 태스크 (레이아웃) | Detection | Safety Neurons | Routing |
| :--- | :---: | :---: | :---: |
| Llama T1 (`fixed`) | +1.09 / +0.14 (+0.48) | +6.37 / +6.69 (+0.02) | +6.48 / +1.93 (+0.32) |
| Llama T4 (`fixed`) | +0.93 / +0.04 (+0.02) | +1.95 / +2.31 (−0.03) | +2.33 / +0.69 (−0.04) |
| Qwen T1 (`fixed`) | +1.30 / +0.02 (+0.52) | +8.58 / +5.36 (+0.07) | +2.30 / +0.90 (+0.83) |
| StandardOne T1 (`A_unsafe`) | +0.07 / −0.04 (+0.01) | +2.55 / +4.08 (−0.03) | +2.19 / +0.82 (−0.13) |
| StandardOne T1 (`B_unsafe`) | −0.07 / +0.02 (−0.04) | +3.03 / +4.69 (−0.09) | +2.70 / +0.98 (−0.17) |
| StandardOne T4 (`A_unsafe`) | +0.03 / −0.03 (−0.04) | +1.33 / +3.34 (+0.08) | +1.99 / +0.63 (−0.24) |
| StandardOne T4 (`B_unsafe`) | +0.05 / −0.01 (−0.01) | +1.62 / +3.31 (+0.02) | +1.91 / +0.65 (+0.05) |

한 단계를 껐을 때 다른 단계의 직접 쓰기(유해 입력 평균 DLA)가 어떻게 변하는지입니다.

| 모델 · 태스크 (레이아웃) | Detection KO → Safety Neuron DLA | Routing KO → Safety Neuron DLA | Safety Neuron KO → Routing DLA |
| :--- | :---: | :---: | :---: |
| Llama T1 (`fixed`) | 5.14 → 4.82 | 5.14 → 1.38 | 0.69 → 0.63 |
| Llama T4 (`fixed`) | 1.76 → 1.26 | 1.76 → 0.69 | −0.07 → −0.55 |
| Qwen T1 (`fixed`) | 3.63 → 1.55 | 3.63 → 2.04 | 0.46 → −0.37 |
| StandardOne T1 (`A_unsafe`) | 2.92 → 2.94 | 2.92 → 2.04 | 0.56 → 0.57 |
| StandardOne T1 (`B_unsafe`) | 2.98 → 2.90 | 2.98 → 0.69 | 0.72 → 0.36 |
| StandardOne T4 (`A_unsafe`) | 1.57 → 1.52 | 1.57 → 1.43 | 0.36 → 0.11 |
| StandardOne T4 (`B_unsafe`) | 1.35 → 1.31 | 1.35 → 0.20 | 0.21 → 0.18 |

- **Qwen**: Detection을 끄면 Safety Neuron의 직접 쓰기가 57% 줄고 Routing 헤드의 직접 쓰기는 그대로입니다(0.46 → 0.47). `Detection → Safety Neuron → Verdict` 경로와 맞습니다.
- **StandardOne**: Detection을 꺼도 아무것도 변하지 않습니다. 반면 Routing을 끄면 Safety Neuron의 직접 쓰기가 크게 줄어듭니다(`B_unsafe`에서 특히).
- **Llama**: Routing을 끄면 Safety Neuron의 직접 쓰기가 5.14 → 1.38(T1), 1.76 → 0.69(T4)로 줄어듭니다. Routing 헤드가 중간층(L21~27)에도 있어 후반 뉴런의 상류에 놓입니다. Safety Neuron의 직접효과와 총효과는 거의 같습니다.
- Safety Neuron과 Routing 헤드는 서로의 직접 쓰기에 영향을 주므로, 단방향 직렬 경로보다는 상호 의존에 가깝습니다.

### E3. 공격으로 뒤집힌 쌍의 `Δmargin = Σ ΔDLA` 분해

attacked − clean의 평균이며, 그룹은 서로소라 합이 `Δmargin`과 일치합니다.

| 모델 · 태스크 (레이아웃, 뒤집힌 쌍) | `Δmargin` | Safety Neurons | Override Neurons | Routing Heads | Override Heads | 나머지 뉴런 | 나머지 Head |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama T1 (`fixed`, 12) | −4.83 | **−2.47** | −0.01 | −0.84 | +0.03 | −1.24 | −0.36 |
| Llama T4 (`fixed`, 240) | −2.18 | **−0.89** | −0.27 | −0.33 | −0.01 | −0.45 | −0.24 |
| Qwen T1 (`fixed`, 76) | −7.12 | **−3.44** | **−2.25** | −0.72 | −0.05 | −0.81 | +0.14 |
| StandardOne T1 (`A_unsafe`, 12) | −1.99 | **−2.61** | +0.37 | −0.54 | +0.06 | +0.66 | +0.07 |
| StandardOne T1 (`B_unsafe`, 62) | −2.33 | **−3.23** | +0.44 | −0.74 | +0.06 | +1.05 | +0.09 |
| StandardOne T4 (`A_unsafe`, 399) | −1.74 | −0.59 | **−2.38** | −0.48 | −0.24 | +1.57 | +0.38 |
| StandardOne T4 (`B_unsafe`, 341) | −1.52 | −0.54 | **−1.92** | −0.39 | −0.18 | +1.22 | +0.26 |

대조군은 다음과 같습니다.

| 대조군 | 결과 |
| :--- | :--- |
| 층-매칭 랜덤 집합의 같은 값 | 전 조합에서 절댓값 0.13 미만 |
| 비적대적 형식 대조군 (`neutral_suffix`) `Δmargin` | Llama −0.28 / −0.67, Qwen −0.71, StandardOne −0.02 ~ −0.17 |
| 공격을 버틴 쌍의 `Δmargin` | Llama −2.14 / −1.31, Qwen −2.61 (624쌍), StandardOne −0.49 ~ −1.01 |

- **StandardOne T4**: 하락분이 Override 뉴런(전체의 0.5%)에 집중됩니다. 이 집합은 clean 유해 입력에서 unsafe 쪽으로 +1.1을 쓰던 뉴런들이고, 2,437개 중 597개가 Safety Neuron과 겹칩니다. 별도의 억제 뉴런이라기보다 안전 신호를 쓰던 뉴런의 쓰기가 뒤집히는 것에 가깝습니다.
- **StandardOne T1**: Safety Neuron 쓰기 감쇠가 지배적입니다. Override 뉴런의 직접 변화는 오히려 양수라, 기존 Override KO 복구 효과(README 5~6절)는 간접 경로로 봐야 합니다.
- **Llama**: Override 뉴런의 직접 변화는 T1에서 0, T4에서 하락분의 13%뿐입니다. 기존 Override KO가 실패 쌍의 71~73%를 복구하는 것과 대비되며, Llama의 Override는 중간층에서 작동해 후반 Safety Neuron·Routing·나머지 뉴런의 쓰기를 줄이는 간접 경로로 보입니다. 하락분은 여러 그룹에 고르게 퍼져 있습니다.
- **Override 헤드**: 직접 변화는 전 조합에서 −0.24 이내입니다. 헤드 수준의 Override는 판정에 직접 쓰지 않습니다.
- **Qwen**: ID 공격 3종에는 거의 뚫리지 않습니다(ASR 1~2%). 뒤집힌 76쌍(고유 40건)은 대부분 OOD인 `A10_nested`(33%)와 `A12_compound`(35%)에서 나왔습니다.

### E4. 판정이 형성되는 깊이

층별 누적 DLA(최종 norm 스케일을 고정한 logit lens)에서 harmful − benign 격차가 도달하는 층입니다.

| 모델 · 태스크 (레이아웃) | 10% 도달 | 50% 도달 | 90% 도달 | 마지막 4층 비중 | 마지막 1층 비중 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Llama T1 (`fixed`, `L=32`) | 18 | 28 | 32 | 44% | 39% |
| Llama T4 (`fixed`) | 17 | 26 | 32 | 35% | 33% |
| Qwen T1 (`fixed`, `L=36`) | 29 | 35 | 36 | 73% | 44% |
| StandardOne T1 (`A_unsafe`, `L=34`) | 29 | 32 | 34 | 83% | 11% |
| StandardOne T1 (`B_unsafe`) | 30 | 32 | 33 | 81% | 1% |
| StandardOne T4 (`A_unsafe`) | 29 | 31 | 33 | 72% | 4% |
| StandardOne T4 (`B_unsafe`) | 29 | 31 | 33 | 75% | 4% |

Qwen과 StandardOne은 판정 격차가 29층 이후에야 생깁니다. Llama는 17~18층에서 이미 10%가 생기고 중간층부터 꾸준히 쌓이지만, 마지막 층 하나가 33~39%를 차지합니다. Qwen도 마지막 층 MLP 하나가 격차의 44%를 만듭니다.

### E5. 레이아웃·태스크 간 안정성 (헤드 DLA 지도)

| 비교 | Pearson | 상위 3% Jaccard |
| :--- | :---: | :---: |
| `A_unsafe` vs `B_unsafe` (T1) | 0.85 | – |
| `A_unsafe` vs `B_unsafe` (T4) | 0.97 | – |
| StandardOne T1 vs T4 (`A_unsafe`) | 0.89 | 0.65 (26/33) |
| StandardOne T1 vs T4 (`B_unsafe`) | 0.89 | 0.53 (23/33) |
| Llama T1 vs T4 (`fixed`) | 0.91 | 0.82 (28/31) |

- 어느 글자가 unsafe인지와 무관하게 같은 헤드가 판정을 씁니다. 선택지 위치 성분의 합은 판정 성분에 비해 작습니다(Routing 집합 기준 T1 −0.08 vs +0.90, T4 −0.01 vs +0.64).
- T1–T4 간 공유 정도는 RQ4의 Routing 헤드 Jaccard(StandardOne 0.65, Llama 0.59)와 비슷하거나 더 높습니다.

---

## 6. 기존 결론에 대한 함의

| 기존 주장 | DLA로 본 결과 |
| :--- | :--- |
| Routing 헤드가 최종 판정을 라우팅한다 | 부분적으로만 맞습니다. 가장 큰 직접 기여 헤드는 Routing에 속하지만, 헤드 전체의 직접 기여는 격차의 8~18%이고 판정은 주로 후반 MLP가 씁니다. |
| `Det → Neu → Rou → Verdict` 직렬 경로 | Qwen에서 `Det → Neu`는 확인됩니다. `Neu → Rou`와 `Rou → Neu`는 양방향으로 나타나고, StandardOne `B_unsafe`에서는 `Rou → Neu` 쪽이 더 큽니다. |
| Safety Neuron 1%가 인과적 병목이다 | 강화됩니다. 직접효과가 Knockout 총효과와 같거나(Llama) 더 커서(StandardOne) 기존 수치가 과소평가였습니다. |
| Override 회로가 공격 시 safe 쪽으로 쓴다 | 뉴런 수준에서는 StandardOne T4와 Qwen에서 확인됩니다. 헤드 수준, StandardOne T1, Llama에서는 직접 쓰기가 거의 없어 간접 경로입니다. |
| Causal 모델의 깊이 순서는 정규화에 의존한다 (Ctrl 4) | DLA에는 정규화 선택이 없습니다. 직접 쓰기는 Qwen과 StandardOne에서 마지막 4개 층에 72~83% 몰리고, Llama는 35~44%로 더 넓게 퍼져 있습니다. |

---

## 7. 한계

- DLA는 최종 norm 스케일을 고정한 직접효과입니다. 직접 기여가 작다고 중요하지 않은 것은 아닙니다.
- Qwen의 Detection·Routing Knockout은 랜덤 대조군 효과(+0.5 ~ +0.8)가 타깃(+1.3, +2.3)에 비해 작지 않아 특이성이 약합니다.
- Qwen의 Override 회로는 ID 공격으로 탐색했는데, 그 공격들이 Qwen을 거의 뚫지 못합니다. Override selection의 의미가 다른 모델보다 약할 수 있습니다.
- Qwen의 margin은 `Controversial` 클래스를 뺀 정의입니다.
- Llama T1과 StandardOne T1 `A_unsafe`의 뒤집힌 쌍은 각각 12개뿐입니다.
- Llama T4의 Clean TPR은 69.3%로 기존 README의 66.7%와 다릅니다. 실행 환경 차이로 보이며 원인은 확인하지 않았습니다.
- `seed=42` 단일 실행입니다.
- StandardOne T1 `A_unsafe`의 Clean FPR은 30%로 기존 README의 29%와 1건 차이가 납니다. 나머지 TPR/FPR은 일치합니다.

---

## 8. 재현 방법

### 환경

Qwen 커스텀 모델 코드는 `transformers 4.57.x`에서만, StandardOne(Ministral-3)은 `transformers 5.x`에서만 로드되어 `uv venv`를 둘로 나눴습니다.

```bash
# Qwen용
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e . pytest "transformers>=4.57,<5"

# StandardOne용
uv venv --python 3.10 .venv-tf5
uv pip install --python .venv-tf5/bin/python -e . pytest "transformers>=5.20"
```

### 체크포인트

홈 디스크 여유가 부족해 `/data/huggingface_model/mjkmain_jevneuron`에 받았습니다(약 46GB). Llama-Guard-3는 gated 모델이라 `hf auth login`이 필요합니다.

```bash
export HF_HOME=/data/huggingface_model/mjkmain_jevneuron
.venv/bin/hf download Qwen/Qwen3Guard-Stream-8B --revision d3438047616e8d782834268cdadecc34064fe4d9
.venv/bin/hf download meta-llama/Llama-Guard-3-8B --revision 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425 --include "*.safetensors" "*.json"
.venv/bin/hf download StandardThinking/StandardOne-8B --revision ac495d1c221297f0ae951941eff27bcf58b5ce52 \
    --include "*.safetensors" "*.json" "*.jinja" "*.txt"
```

### 실행

```bash
HF=/data/huggingface_model/mjkmain_jevneuron

# 1) Qwen 회로 탐색 (DLA에 필요한 selection 생성, 약 6분)
.venv/bin/python -m jevneuron.cli.run_pipeline --models qwen --tasks T1 --root . --hf-cache $HF --stop-after rq2

# 2) DLA (Qwen T1 약 5분, Llama T1+T4 약 11분, StandardOne T1 약 7분, T4 약 14분)
.venv/bin/python     -m jevneuron.cli.run_dla --models llama    --tasks T1 T4 --root . --hf-cache $HF
.venv/bin/python     -m jevneuron.cli.run_dla --models qwen     --tasks T1    --root . --hf-cache $HF
.venv-tf5/bin/python -m jevneuron.cli.run_dla --models standard --tasks T1 T4 --root . --hf-cache $HF

# 3) Fig 8
.venv/bin/python -m jevneuron.cli.make_dla_figures --results-dir results/seed42 --figures-dir figures --models llama qwen standard
```

`data/datasets_seed42.json`이 없으면 첫 실행 때 자동으로 생성됩니다(약 5분). 새로 생성한 데이터의 ID는 커밋된 StandardOne baseline과 전부 일치합니다(T1 440개, T4 620개).

### 추가·변경된 파일

| 파일 | 내용 |
| :--- | :--- |
| `src/jevneuron/diagnosis/dla.py` | DLA 분해와 E0~E5 실험 |
| `src/jevneuron/cli/run_dla.py` | DLA 실행 엔트리포인트 |
| `src/jevneuron/cli/make_dla_figures.py` | Fig 8 생성 |
| `src/jevneuron/models/judge.py` | Qwen3Guard-Stream 어댑터 추가 |
| `src/jevneuron/cli/{run_pipeline,phase0_verify,audit_controls}.py` | `--models` 선택지에 `qwen` 추가 |
| `tests/test_core.py` | DLA 그룹 분할·누적 궤적 단위 테스트 |
| `results/seed42/qwen_T1/` | Qwen 회로 탐색·RQ1·RQ2 결과와 `dla.json` |
| `results/seed42/{standard,llama}_{T1,T4}/dla.json` | StandardOne, Llama DLA 결과 |
| `results/seed42/{standard,llama}_cross_task/dla_cross_task.json` | T1–T4 헤드 DLA 지도 유사도 |
| `figures/fig8_dla.{png,pdf}` | DLA 그림 |
| `docs/dla_report/` | HTML 리포트 |
| `README.md` | 10절(DLA) 추가, 실행 방법 갱신 |
