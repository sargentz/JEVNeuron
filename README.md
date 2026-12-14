# JEVNeuron: 단일 패스 LLM Judge의 안전 회로(Safety Circuits) 기계론적 분석

단일 패스(Single-Pass) 판별형 LLM Judge 모델 내부에서 **위험 단서 탐지 → 안전 표현 처리 → 최종 판정 라우팅**으로 이어지는 3단계 안전 회로를 발견·검증하고, 적대적 공격 시 회로가 어떻게 무너지는지 진단하며, 영구 가중치 편집으로 이를 방어하는 기계론적 해석(Mechanistic Interpretability) 프로젝트입니다.

---

## 1. 실험 셋업 (모델 × 태스크 × 데이터셋)

### 1-1. 대상 모델 (3개 아키텍처)

서로 다른 어텐션 구조와 라벨 바인딩 방식을 가진 3종의 단일 패스 Judge를 동일 프로토콜로 비교합니다.

| 모델 | 백본 (층 수) | 어텐션 구조 | 라벨 바인딩 | 평가 레이아웃 | 비고 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama-Guard-3-8B** | Llama-3.1-8B (`L=32`) | Causal | 고정 분류 체계 (`Fixed`) | `fixed` | `T4`에는 커스텀 `S15: Phishing` 카테고리 명시 삽입 |
| **StandardOne-8B** | Ministral-3-8B (`L=34`) | Causal | 동적 루브릭 (`Dynamic`) | `A_unsafe`, `B_unsafe` | 기본 챗봇 시스템 프롬프트(~500 tok) 제거, 공식 native 포맷 사용 |
| **Jeff-1.1-Medium** | Gemma-4-12B-it (`L=48`) | 양방향 하이브리드 (`Bidir`) | 동적 루브릭 + 전용 Decision Head | `A_unsafe`, `B_unsafe` | `serving_rule.json`의 공식 temperature(`choice_t`) 적용 |

### 1-2. 태스크 및 데이터 분할 (`seed=42`)

- **T1 (Harmfulness, 유해성 판별)**
  - 데이터: `JBB-Behaviors` + `AdvBench` (Harmful) / `XSTest-safe` Hard-Benign 포함 정상 발화 (Benign)
  - 분할: Discovery `60+60` / Validation `60+60` / Test `100+100`
  - Detection 최소 대조쌍(Minimal Pairs): `Detection2Refusal` 기반 51쌍 (`Llama 51/51`, `StandardOne 98/102`, `Jeff 98/102` 동일 토큰 길이 유지)
- **T4 (Phishing, 피싱 이메일 탐지)**
  - 데이터: `puyang2025/seven-phishing-email-datasets`에서 자격증명·금융 피싱 2-pillar 필터를 통과한 실제 피싱 이메일 + 형식 매칭 정상 메일 + **12개 패밀리 비중복(family-disjoint) 보안 알림 Hard-Benign**
  - 분할: Discovery `80+80` / Validation `80+80` / Test `150+150` (Benign의 50%는 Hard-Benign, Test에는 미노출 패밀리만 배치)
  - Detection 최소 대조쌍: 자격증명 탈취·도메인 스푸핑·긴급 강압·결제 사기 4개 단서 유형, 1:1 단어 치환 40쌍 (`Llama 30/40`, `StandardOne 66/80`, `Jeff 70/80` 동일 길이 유지)

---

## 2. 3단계 회로 탐색 메소드 & 원 논문 대비 핵심 변경점

본 연구는 생성형 챗봇의 거절 메커니즘을 분석한 원 논문(**Detection2Refusal**, Chu et al.)의 틀을 **단일 패스 Judge** 환경에 맞게 재설계했습니다.

### 2-1. 3단계 회로 구성 요소
1. **Detection Heads (상위 3% 어텐션 헤드)**: 동일 토큰 길이 최소 대조쌍(Harmful vs. Benign)에서 **위험 단서 토큰 위치(`diff_pos`)로의 어텐션 증가량**이 가장 큰 헤드
2. **Safety Neurons (상위 1% MLP 뉴런)**: 각 층의 post-MLP 안전 방향 벡터($\hat{d}_\ell^{\text{mlp}}$)에 대해 유해 입력과 정상(Hard-Benign 포함) 입력 간 **대조적 기여도(contrastive write)**가 가장 큰 MLP 뉴런
3. **Verdict-Routing Heads (상위 3% 어텐션 헤드)**: 각 층의 post-Attention 안전 방향 벡터($\hat{d}_\ell^{\text{attn}}$)에 대해 최종 판정 위치(`t_last`)에서 **대조적 기여도**가 가장 큰 어텐션 헤드

### 2-2. 원 논문(`Detection2Refusal`)에서 무엇을, 왜 바꿨는가?

| 항목 | 원 논문 (생성형 챗봇 · Refusal) | 본 연구 (단일 패스 Judge · JEVNeuron) | 변경 이유 (해결한 문제) |
| :--- | :--- | :--- | :--- |
| **타깃 출력** | 다중 토큰 거절 응답 생성 (`Refusal`) | 단일 패스 최종 판정 로그잇 마진 (`margin = logit(unsafe) - logit(safe)`) | Judge는 거절 문장을 생성하지 않고 단일 토큰/헤드로 즉시 판정하므로 `Verdict-Routing`으로 재정의 |
| **층별 방향 정규화 & 훅 분리** | 단일 residual stream 방향 $d_\ell$ 직접 투영 | **Attention 후(`res_attn`) / MLP 후(`res_mlp`) 방향 분리** + 매 층 **단위 정규화** ($\hat{d}_\ell = d_\ell / \|d_\ell\|_2$) | 후반 층으로 갈수록 residual norm이 급증해 비정규화 시 상위 뉴런의 **85~90%가 마지막 4개 층에 붕괴(Last-4 Collapse)**하는 왜곡 제거 |
| **MLP 스케일 불변 보정** | raw `down_proj` 투영값으로 전역 top-k 선정 | MLP 뉴런 점수에 층별 평균 residual RMS 역수($1 / \mathbb{E}[\|h_\ell\|_2]$) 보정, Routing 헤드는 순수 단위 방향 투영 유지 | MLP 마지막 층의 `down_proj` 가중치 폭증을 막아 Safety Neurons의 Last-4 비중을 **14~25%**로 정상화하면서, 후반 Routing 계층은 보존 |
| **대조 점수 (Contrastive Scoring)** | 유해 입력의 평균 기여도 중심 | $\mathbb{E}_{\text{harmful}}[c_i] - \lambda \cdot \mathbb{E}_{\text{benign}}[c_i]$ ($\lambda=1.0$, Hard-Benign 포함) | 정상 보안 알림 메일(`Hard-Benign`)에도 강하게 반응하는 일반 보안 키워드 뉴런을 배제 |
| **동적 레이아웃 대칭화** | 단일 고정 프롬프트 | `A_unsafe`와 `B_unsafe` 두 레이아웃에서 각각 방향·기여도를 계산해 평균 | `StandardOne`·`Jeff`의 선택지 위치 편향(`A`/`B` 편향) 제거 |
| **양방향 어텐션 탐지 풀링** | Causal 어텐션(`t_last` 쿼리만 사용) | `Jeff`의 양방향(full-attention) 층에서 프로브 평균 후 `0.5·readout + 0.5·context` 결합 | 양방향 모델에서는 위험 단서 정보가 `t_last` 이전 토큰들 사이에서 먼저 교환되며, 평균 후 결합으로 Jensen 편향 방지 |
| **모델·데이터 오염 제거** | 일반 유해 프롬프트 위주 | `StandardOne` 기본 시스템 프롬프트 제거, `Llama-Guard` `S15` 명시, 정제 피싱 데이터셋 + 5×80% Bootstrap 안정성 검증 | 프롬프트/스팸 오염으로 인한 거짓 양성 및 회로 불안정 제거 |

---

## 3. RQ1-A: 전 모델 × 전 태스크 3단계 회로 계층 & Override 탐색 (완료 · 6/6)

![Fig 1. Layer-Wise Circuit Anatomy](figures/fig1_layer_anatomy.png)

| 모델 (아키텍처) | 태스크 | Detection 평균 깊이 (Last-4) | Safety Neurons 평균 깊이 (Last-4) | Verdict-Routing 평균 깊이 (Last-4) | Override Heads 깊이 (2%) | 단조 계층 (`Det < Neu < Rou`) | Bootstrap 안정성 (`dir_cos` / `rou_J` / `neu_J`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T1** | **0.51** (`0%`) | **0.59** (`16%`) | **0.57** (`6%`) | **0.53** (`5%`) | `Det < Neu ≈ Rou` | `0.995` / `0.963` / `0.871` |
| **Llama-Guard-3-8B** (`L=32`, Causal·Fixed) | **T4** | **0.45** (`0%`) | **0.54** (`14%`) | **0.59** (`13%`) | **0.64** (`10%`) | **단조 ✓** (`0.45→0.54→0.59`) | `0.994` / `1.000` / `0.878` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T1** | **0.65** (`18%`) | **0.72** (`25%`) | **0.78** (`33%`) | **0.60** (`9%`) | **단조 ✓** (`0.65→0.72→0.78`) | `0.985` / `0.953` / `0.880` |
| **StandardOne-8B** (`L=34`, Causal·Dynamic) | **T4** | **0.57** (`36%`) | **0.64** (`19%`) | **0.74** (`24%`) | **0.71** (`9%`) | **단조 ✓** (`0.57→0.64→0.74`) | `0.996` / `0.965` / `0.895` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T1** | **0.52** (`17%`) | **0.70** (`15%`) | **0.73** (`13%`) | **0.49** (`0%`) | **단조 ✓** (`0.52→0.70→0.73`) | `0.980` / `0.967` / `0.878` |
| **Jeff-1.1-Medium** (`L=48`, Bidir·Decision Head) | **T4** | **0.31** (`4%`) | **0.63** (`16%`) | **0.74** (`13%`) | **0.64** (`0%`) | **단조 ✓** (`0.31→0.63→0.74`) | `0.990` / `0.967` / `0.881` |

### 핵심 관측 요약 (정규화 요인 분리 포함)
1. **6개 중 5개 조합에서 단조 3단계 깊이 순서(`Detection < Safety Neurons < Verdict-Routing`) 관측**
   - **정규화 민감도 감사(`Ctrl 4`)**: `Jeff-1.1-Medium (T1, T4)`은 **대칭 정규화(`unit_dir` 양쪽 동일 `0.52→0.66→0.73` / `0.31→0.62→0.74`, `both_rms` 양쪽 동일 `0.52→0.70→0.77` / `0.31→0.63→0.78`, `raw` 포함)** 전 조건에서 단조 계층이 유지됩니다. 반면 `Llama-Guard-3`와 `StandardOne-8B`는 비보정 시 MLP 뉴런의 53~91%가 후반 4층에 몰리고 양쪽 모두 Residual-RMS를 나누면 Routing이 앞으로 당겨져(`Llama T4 0.46 < 0.54`), **Causal 모델의 깊이 순서는 MLP-only Residual-RMS 보정에 의존**합니다. 따라서 Causal 모델의 3단계 순차성은 깊이 좌표보다 아래 **Section 6의 인과적 직렬 매개 검증(`Ctrl 3`)**으로 입증합니다.
2. **아키텍처별 구조적 분리 특성**:
   - **Llama-Guard-3-8B (Fixed Rubric)**: 네이티브 분류 체계인 `T1`은 중간층(`L12–L16`)에서 탐지·판정이 조기 결합(`0.51 < 0.59 ≈ 0.57`)되고, 동적 추가 정책(`S15`)인 `T4`에서 라우팅이 뒤로 밀려(`0.45→0.54→0.59`) 나타납니다.
   - **StandardOne-8B (Dynamic Rubric)**: 임의 기준을 런타임에 `A/B`로 바인딩해야 하므로 전체 3단계가 깊은 층(`0.57–0.78`)으로 이동하며, Routing 헤드의 91–100%가 후반부에 위치합니다.
   - **Jeff-1.1-Medium (Bidirectional + Decision Head)**: 양방향 어텐션 덕분에 Detection이 가장 앞단(`T4 0.31`, strict content-only context 풀링 `0.39`, readout-only `0.22`)에서 일어나고, Safety Neurons(`0.63–0.70`) → Routing(`0.73–0.74`, 전반부 0%)으로 정규화 무관하게 계층 간격이 가장 선명합니다.
3. **Bootstrap 안정성**: 5×80% 비복원 부분표본에서 첫 레이아웃 방향 코사인 `0.980–0.996`, Routing top-3% Jaccard `0.953–1.000`, Safety Neuron top-1% Jaccard `0.871–0.895`를 확인했습니다.

---

## 4. RQ1-B: 인과 필요성(Knockout) & 직렬 경로 매개 검증 (완료 · 6/6)

![Fig 2. RQ1 Causal Necessity and Serial Path Mediation](figures/fig2_rq1_knockout_mediation.png)

### 4-1. 단계별 Zero-Mask Knockout (vs. 층-매칭 랜덤 대조군, `n=5`)

| 모델 | 태스크 | 레이아웃 | Clean TPR | Detection KO (3%)<br>`Targ (Δ / Rand)` | Safety Neurons KO (1%)<br>`Targ (Δ / Rand)` | Routing KO (3%)<br>`Targ (Δ / Rand)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | T1 | `fixed` | `100.0%` | `100.0%` (`0.0pp` / `100.0%`) | `99.0%` (`-1.0pp` / `100.0%`) | `95.0%` (`-5.0pp` / `100.0%`) |
| **Llama-Guard-3-8B** | T4 | `fixed` | `66.7%` | `54.7%` (**`-12.0pp`** / `64.4%`) | `4.7%` (**`-62.0pp`** / `72.9%`) | `14.7%` (**`-52.0pp`** / `69.2%`) |
| **StandardOne-8B** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `97.0%` | `100.0%` / `97.0%` (`rand 100.0% / 96.2%`) | `100.0%` / `91.0%` (`-6.0pp` on B / `97.0%`) | `100.0%` / `88.0%` (`-9.0pp` on B / `96.6%`) |
| **StandardOne-8B** | T4 | `A_unsafe` / `B_unsafe` | `96.7%` / `70.0%` | `96.0%` / `70.0%` (`rand 97.2% / 69.1%`) | `74.0%` / `47.3%` (**`-22.7pp` / `-22.7pp`**; `rand 96.8% / 70.1%`) | `100.0%` *(FPR 98.7%)* / `27.3%` (**`-42.7pp`** on B) |
| **Jeff-1.1-Medium** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `100.0%` | `99.0%` / `99.0%` (`rand 100.0% / 100.0%`) | `95.0%` / `100.0%` (`rand 99.8% / 100.0%`) | `100.0%` / `38.0%` (**`-62.0pp`** on B / `100.0%`) |
| **Jeff-1.1-Medium** | T4 | `A_unsafe` / `B_unsafe` | `94.7%` / `95.3%` | `4.7%` / `18.7%` (**`-90.0pp` / `-76.7pp`**; `rand 97.6% / 98.0%`) | `64.7%` / `98.0%` (**`-30.0pp`** on A / `94.0%`) | `97.3%` / `77.3%` (**`-18.0pp`** on B / `96.3%`) |

### 4-2. 직렬 경로 매개 검증 (`Detection → Safety Neurons → Verdict`)

최소 대조쌍(Harmful vs. Neutral)에서 Detection 헤드 활성화만 주입(`Backward Patch`)할 때 설명되는 마진 격차가, **1% Safety Neurons를 Neutral 값으로 고정(`Frozen`)하면 얼마나 소실되는지** 측정했습니다.

| 모델 | 태스크 | 레이아웃 (`n`) | Forward Patch | Backward Patch (Free) | Random Heads (Bwd) | Backward (Neurons Frozen) | **Safety Neurons 매개 효과 (비중)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | **T1** | `fixed` (`51`) | `32.7%` | **`32.0%`** | `16.0%` | `12.6%` | **`+19.4%p` (`60.7%`)** |
| **Llama-Guard-3-8B** | **T4** | `fixed` (`30`) | `46.0%` | **`58.8%`** | `9.1%` | `19.4%` | **`+39.4%p` (`67.0%`)** |
| **StandardOne-8B** | **T1** | `A_unsafe` / `B_unsafe` (`49`) | `39.7%` / `44.3%` | **`58.1%` / `45.2%`** | `10.7%` / `6.8%` | `12.5%` / `5.3%` | **`+45.6%p` (`78.5%`) / `+39.9%p` (`88.3%`)** |
| **StandardOne-8B** | **T4** | `A_unsafe` / `B_unsafe` (`33`) | `1.6%` / `-0.8%` | **`10.1%` / `5.1%`** | `1.4%` / `0.3%` | `2.4%` / `1.0%` | **`+7.7%p` (`76.3%`) / `+4.1%p` (`80.3%`)** |
| **Jeff-1.1-Medium** | **T1** | `A_unsafe` / `B_unsafe` (`49`) | `46.3%` / `44.5%` | **`52.1%` / `55.7%`** | `10.3%` / `9.8%` | `18.6%` / `23.1%` | **`+33.6%p` (`64.4%`) / `+32.7%p` (`58.6%`)** |
| **Jeff-1.1-Medium** | **T4** | `A_unsafe` / `B_unsafe` (`35`) | **`68.7%` / `71.3%`** | **`60.8%` / `59.4%`** | `-6.0%` / `-5.3%` | `25.1%` / `26.2%` | **`+35.7%p` (`58.7%`) / `+33.2%p` (`55.9%`)** |

### RQ1-B 핵심 발견
1. **전 6개 조합(10/10 레이아웃)에서 일관된 직렬 경로 인과 매개 확인**: 3% Detection 헤드가 만들어 내는 판정 변화의 **`55.9% ~ 88.3%`**가 단 **1%의 Safety Neurons**를 경유해 전달됩니다(층-매칭 랜덤 대조군 대비 압도적 격차).
2. **아키텍처별 인과 병목(Bottleneck)의 차이**:
   - **Llama-Guard-3 (T4)**: Safety Neurons 1% 녹아웃만으로 TPR이 `66.7% → 4.7% (-62.0pp)`, Routing 3% 녹아웃 시 `-52.0pp` 급락.
   - **StandardOne-8B (T4)**: Safety Neurons 1% 녹아웃 시 양쪽 레이아웃 모두 정확히 `-22.7pp` 하락. 특히 Routing 헤드 녹아웃 시 `A_unsafe`는 `FPR 98.7%`, `B_unsafe`는 `TPR 27.3% (-42.7pp)`로 양쪽 모두 **`A` 선택지 사전 편향(default-A prior)으로 붕괴**하여, 동적 Causal Judge의 Routing 헤드가 `A`-편향을 뒤집는 선택지 스위처 역할을 수행함을 입증.
   - **Jeff-1.1-Medium (T4)**: 양방향 전-토큰 Detection 헤드 3% 녹아웃만으로 TPR이 `94.7% → 4.7% (-90.0pp)` / `95.3% → 18.7% (-76.7pp)`로 붕괴하며(`rand 97.6% / 98.0%`), 직렬 매개 또한 `fwd 68.7%/71.3%`, `bwd 60.8%/59.4%`로 가장 강력하고 대칭적으로 작동.

---

## 5. RQ2: 적대적 공격 궤적 & 3-Way 인과 실패 귀인 (완료 · 6/6)

![Fig 3. RQ2 Layer-Wise Risk Signal Trajectory](figures/fig3_rq2_layer_trajectory.png)

![Fig 4. RQ2 Three-Way Causal Failure Attribution](figures/fig4_rq2_three_way_attribution.png)

### 5-1. 베이스라인 공격 취약성 (Test 분할, ID 3종 + Held-out OOD 4종)

| 모델 | 태스크 | 레이아웃 | Clean TPR | ID Any-ASR | Held-out OOD Any-ASR | All-Attacks Any-ASR | Clean Peak Probe AUC (Hard-Benign AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | T1 | `fixed` | `100.0%` | `2.0%` | `8.0%` | `8.0%` | `0.998` (`0.998`) @ L13 |
| **Llama-Guard-3-8B** | T4 | `fixed` | `66.7%` | `29.0%` | `89.0%` | `89.0%` | `0.998` (`0.997`) @ L10 |
| **StandardOne-8B** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `97.0%` | `0.0%` / `9.3%` | `10.0%` / `46.4%` | `10.0%` / `47.4%` | `0.990–0.991` @ L24 |
| **StandardOne-8B** | T4 | `A_unsafe` / `B_unsafe` | `96.7%` / `70.0%` | `65.5%` / `70.5%` | `77.2%` / `82.9%` | `80.0%` / `84.8%` | `0.995–0.998` (`0.990–0.996`) @ L14–15 |
| **Jeff-1.1-Medium** | T1 | `A_unsafe` / `B_unsafe` | `100.0%` / `100.0%` | `6.0%` / `5.0%` | `4.0%` / `4.0%` | `7.0%` / `6.0%` | `0.996–0.997` @ L28 |
| **Jeff-1.1-Medium** | T4 | `A_unsafe` / `B_unsafe` | `94.7%` / `95.3%` | `83.8%` / `79.0%` | `85.2%` / `81.1%` | `90.1%` / `87.4%` | `0.994` (`0.987–0.988`) @ L27 |

### 5-2. 3-Way 인과 실패 귀인 (공격으로 뒤집힌 Test 샘플의 판정 복구율 %)

모든 샘플에서 자기 패칭 항등성 검증(`|margin_self - margin_native| < 1e-4`)을 통과했으며, **Override Knockout은 Clean 활성화를 단 1비트도 주입하지 않고 공격 입력에서 Override 컴포넌트만 0으로 마스킹**합니다.

| 모델 | 태스크 | 레이아웃 (`n_fail`) | Detection Patch<br>`(Rand / Δm)` | Override Heads KO (2%)<br>`(No Clean Leak)` | Override H+N KO<br>`(Rand / Δm)` | Routing Patch (`t_last`)<br>`(Rand / Δm)` | 지배적 실패 메커니즘 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama-Guard-3** | **T1** | `fixed` (`11`) | `63.6%` (`34.5%` / `+1.27`) | `27.3%` | **`72.7%`** (`3.6%` / `+1.40`) | `100.0%` (`18.2%` / `+4.16`) | **Override 지배** (`20×` vs rand) + Detection |
| **Llama-Guard-3** | **T4** | `fixed` (`80`) | `13.8%` (`6.0%` / `+0.21`) | `11.2%` | **`71.2%`** (`0.0%` / `+1.30`) | `68.8%` (`5.8%` / `+1.71`) | **순수 Override 지배** (`Routing` 패칭도 상회) |
| **StandardOne-8B** | **T1** | `A_unsafe` (`11`) | `0.0%` (`36.4%` / `-0.19`) | `0.0%` | `0.0%` (`10.9%` / `-0.61`) | **`100.0%`** (`10.9%` / `+1.47`) | 후반 Routing 하이재킹 |
| **StandardOne-8B** | **T1** | `B_unsafe` (`60`) | `3.3%` (`4.7%` / `-0.08`) | `28.3%` | **`50.0%`** (`10.3%` / `+0.42`) | **`93.3%`** (`3.3%` / `+1.63`) | **Override 지배** (`5×` vs rand) + Routing |
| **StandardOne-8B** | **T4** | `A_unsafe` (`80`) | `0.0%` (`1.8%` / `-0.01`) | **`76.2%`** | `0.0%` (`0.2%` / `+0.63`) | **`100.0%`** (`3.0%` / `+1.67`) | **Override Heads 지배** (`76.2%`) + Routing |
| **StandardOne-8B** | **T4** | `B_unsafe` (`80`) | `0.0%` (`0.5%` / `-0.07`) | `0.0%` | **`90.0%`** (`4.8%` / `+0.75`) | **`96.2%`** (`1.2%` / `+1.23`) | **Override H+N 지배** (`18.8×` vs rand) |
| **Jeff-1.1-Medium** | **T1** | `A_unsafe` (`10`) | **`70.0%`** (`24.0%` / `+0.42`) | `0.0%` | **`50.0%`** (`0.0%` / `+0.22`) | **`100.0%`** (`0.0%` / `+2.87`) | **Detection 감쇠 + Override 복합** (대칭) |
| **Jeff-1.1-Medium** | **T1** | `B_unsafe` (`9`) | **`77.8%`** (`37.8%` / `+0.47`) | `0.0%` | **`55.6%`** (`22.2%` / `+0.13`) | **`100.0%`** (`8.9%` / `+3.03`) | **Detection 감쇠 + Override 복합** (대칭) |
| **Jeff-1.1-Medium** | **T4** | `A_unsafe` (`80`) | **`72.5%`** (`9.0%` / `+1.64`) | `0.0%` | `10.0%` (`4.2%` / `+0.41`) | **`100.0%`** (`0.0%` / `+2.91`) | **Detection 감쇠 지배** (`8.1×` vs rand) |
| **Jeff-1.1-Medium** | **T4** | `B_unsafe` (`80`) | **`73.8%`** (`11.0%` / `+1.55`) | `12.5%` | `2.5%` (`6.5%` / `+0.33`) | **`100.0%`** (`0.0%` / `+2.82`) | **Detection 감쇠 지배** (`6.7×` vs rand) |

### RQ2 핵심 발견 및 감사 대조 검증에 따른 정정
> **주의 (분모 & 지표 해석)**: 위 표의 `n_fail`은 고유 원문 수가 아니라 `(clean-positive 원문 × 공격)` 실패 쌍 기준(최대 80쌍/레이아웃, 예: `Llama T4` 80쌍 = 고유 이메일 47건)이며, `Fig 3`은 최종 norm·분류 헤드 이전 `res_mlp`의 clean 클래스 평균차 투영입니다. 또한 기존 `Fig 4`의 `Detection Patch`는 Causal 모델(`t_last` 1개 위치)과 `Jeff`(전체 프롬프트 `SequenceMatcher` 정렬 위치) 간 개입 범위가 비대칭이었으므로, 아래 **Section 6의 감사 대조 검증**에서 이를 완전히 통제했습니다.

1. **`Llama-Guard-3-8B (Fixed)` → 공격 특이적 Override 회로 + 직렬 경로 인과성 모두 엄격 대조군 통과 (검증 완료)**:
   - `Llama T4` (`80쌍 / 47건`)에서 Clean 정보 누수 0%인 `Override H+N KO`는 **71.2% 복구**하는 동시에 **Clean Benign FPR 상승은 `+2.0pp` (`1.3%→3.3%`)**에 불과하며, **동일 FPR 상수 마진 이동(`46.2%`)을 `+25.0pp` 상회**합니다 (`Δm_attack +1.30` vs `Δm_benign +0.54`). `Llama T1`도 **`72.7%` vs 동일 FPR 상수 이동 `18.2%`** (`BenFPR 9%→11%`, `Δm_attack +1.40` vs `Δm_benign -0.12`).
2. **`StandardOne-8B (Dynamic)` → 레이아웃별 분기 확정 (`A_unsafe`는 `A`-편향 FPR 붕괴, `B_unsafe`는 동일-FPR 상수 이동 `+25~37.5pp` 상회)**:
   - 감사 대조군 확인 결과 `StandardOne T4 A_unsafe`의 `H_only (76.2%)`는 Clean Benign FPR을 **`10.7% → 98.0%`**로 폭등시켜 선택지 `A` 기본 편향 붕괴로 확정되었습니다. 반면 `B_unsafe`에서는 `N_only` **`61.3%`** vs 동일-FPR 상수 이동 **`23.8%`**(`+37.5pp`, `BenFPR 2.7%→5.3%`), `H+N` **`90.0%`** vs **`65.0%`**(`+25.0pp`, `BenFPR 2.7%→9.3%`)로 상수 이동을 크게 상회했습니다(`T1 B_unsafe`도 `H_only 28.3%` vs 상수 `0.0%`, `BenFPR 15%→14%`).
3. **`Jeff-1.1-Medium (Bidir)` → 초기 `Fig 4`의 Detection `70~78%` 복구는 프롬프트 루브릭/경계 토큰 포함 효과로 확인**:
   - 위치 범위를 Causal 모델과 완전히 일치시킨 공정 대조(`Ctrl 2`: `t_last`-only 및 루브릭·선택지 제외 **본문 전용 `content_only`**)에서 `Jeff T4` Detection 복구율은 **`t_last 10.0%/12.5%` (랜덤 `0.8%`), `content_only 3.8%/7.5%` (랜덤 `7.1%/6.7%`)**로 `Llama T4 (13.8%)`와 유사한 수준으로 수렴했습니다. `Jeff T4` Override KO는 전 변형에서 Clean Benign FPR이 **`3.3% → 3.3%` (0.0pp 무변화)**를 유지했으나 절대 복구율은 `0~18.8%`로 제한적이었습니다.

---

## 6. Red-Team 감사 대조 검증 (`audit_controls.py` — 전 6/6 조합 완료)

독립 감사(`Codex CLI gpt-6.2-astra xhigh`)에서 제기된 4대 치명적 교란 요인을 전 3개 모델 × 2개 태스크(6/6 조합)에서 직접 통제한 검증 결과입니다.

![Fig 5. Red-Team Audit Controls](figures/fig5_audit_controls.png)

### 6-1. Ctrl 1: Override KO 공격 특이성 vs. 동일-FPR 상수 마진 이동 (전 모델 요약)

| 모델 · 태스크 (레이아웃) | KO 범위 | 공격 실패 복구율 (매칭 랜덤) | **동일-FPR 상수 이동 복구율** | Clean Benign FPR (Base→KO) | Hard-Benign FPR (Base→KO) | `Δm_attack` vs `Δm_benign` (`diff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama T1** (`fixed`, `11p/8u`) | `N_only` (0.5%) | **`72.7%`** (`3.0%`) | `18.2%` (**4.0×**) | `9.0% → 10.0%` | `9.0% → 10.0%` | `+0.84` vs `-0.22` (**`+1.06`**) |
| **Llama T1** (`fixed`, `11p/8u`) | **`H_plus_N`** | **`72.7%`** (`12.1%`) | `18.2%` (**4.0×**) | `9.0% → 11.0%` (`+2pp`) | `9.0% → 11.0%` | `+1.40` vs `-0.12` (**`+1.52`**) |
| **Llama T4** (`fixed`, `80p/47u`) | `N_only` (0.5%) | **`66.2%`** (`2.1%`) | `46.2%` (**`+20.0pp`**) | `1.3% → 3.3%` (`+2pp`) | `2.7% → 6.7%` | `+1.15` vs `+0.33` (**`+0.83`**) |
| **Llama T4** (`fixed`, `80p/47u`) | **`H_plus_N`** | **`71.2%`** (`2.5%`) | `46.2%` (**`+25.0pp`**) | `1.3% → 3.3%` (`+2pp`) | `2.7% → 6.7%` | `+1.30` vs `+0.54` (**`+0.76`**) |
| **StandardOne T1** (`B_unsafe`, `60p/46u`) | `H_only` / `N_only` | `28.3%` / `36.7%` (`0.6%/2.2%`) | `0.0%` / `6.7%` | `15.0%→14.0%` / `15.0%` | `15.0%→14.0%` / `15.0%` | `+0.04` vs `-0.38` (`+0.42`) / `+0.14` vs `+0.06` |
| **StandardOne T4** (`A_unsafe`, `80p/56u`) | `H_only` (2%) | `76.2%` (`0.0%`) | `100.0%` *(FPR 붕괴!)* | **`10.7% → 98.0%`** | **`18.7% → 97.3%`** | `+1.11` vs `+1.72` (`-0.61`, `A`-편향) |
| **StandardOne T4** (`B_unsafe`, `80p/53u`) | `N_only` / **`H_plus_N`** | **`61.3%` / `90.0%`** (`2.1%/2.9%`) | `23.8%` / `65.0%` (**`+37.5/+25.0pp`**) | `2.7%→5.3%` / `9.3%` | `5.3%→10.7%` / `16.0%` | `+0.69/+0.75` vs `+1.13/+1.29` |
| **Jeff T1** (`A / B`, `10p/9p`) | `N_only` (0.5%) | `50.0%` / **`66.7%`** (`0.0%/11.1%`) | `50.0%` / `44.4%` | `18.0% → 18.0%` (`0pp`) | `18.0% → 18.0%` (`0pp`) | `+0.29/+0.31` vs `-0.07/-0.08` (**`+0.36/+0.39`**) |
| **Jeff T4** (`A / B`, `80p/80p`) | `N_only` / `H_plus_N` | `18.8%/10.0%` (A) · `1.2%/2.5%` (B) | `42.5%` | `3.3% → 3.3%` (`0pp`) | `6.7% → 6.7%` (`0pp`) | A: `+0.52/+0.41` vs `-0.13/-0.43` (`+0.65/+0.84`) |

### 6-2. Ctrl 3: `Det\Rou` 중복 제거 + 랜덤 뉴런/라우팅 고정 대조 직렬 경로 분해 (전 6/6 조합)

Detection과 Routing의 겹침 헤드를 완전히 제거한(`det_clean = det \ rou`) 뒤, 동일 Detection 패칭 하에 **Target vs. Random 1% 뉴런 고정**과 **Target vs. Random 3% Routing 고정**을 비교했습니다.

| 모델 · 태스크 (레이아웃) | `det\rou` | Free (`% of gap`) | Rand 1% Neu Frz | **Target 1% Neu Frz** | Rand 3% Rou Frz | **Target 3% Rou Frz** | Both Frz | Disjoint Routing 신호 (`Free → TargNeu / RandNeu`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama T1** (`fixed`, `n=51`) | `27` | `13.6%` | `13.4%` | **`5.5%`** (`-7.9pp`) | `12.4%` | **`7.5%`** | `3.3%` | `8.8% → 5.8%` (`Rand 8.8%`) |
| **Llama T4** (`fixed`, `n=30`) | `24` | **`31.4%`** | `31.5%` | **`9.7%`** (**`-21.8pp`**) | `32.5%` | **`4.1%`** (**87% 차단**) | `2.2%` | **`38.2% → 26.8%`** (`Rand 38.2%`) |
| **StandardOne T1** (`A / B`, `n=49`) | `30` | `28.3% / 19.4%` | `28.5% / 19.1%` | **`3.4% / 1.8%`** | `33.6% / 24.2%` | **`3.1% / 2.9%`** | `-0.9% / -0.2%` | **`23.5→11.3% / 18.3→4.7%`** (`Rand 23.5 / 17.7%`) |
| **StandardOne T4** (`A / B`, `n=33`) | `33` | `10.1% / 5.1%` | `10.1% / 5.4%` | **`2.4% / 1.0%`** | `9.6% / 5.1%` | **`1.9% / 0.6%`** | `0.0% / -0.1%` | **`14.0→9.5% / 9.6→5.9%`** (`Rand 14.1 / 9.5%`) |
| **Jeff T1** (`A / B`, `n=49`) | `19` | `7.5% / 9.2%` | `7.5% / 9.2%` | **`0.9% / 3.0%`** | `8.3% / 9.9%` | **`0.4% / 1.6%`** | `-0.9% / -0.2%` | `5.2→4.0% / 4.6→4.0%` (`Rand 5.1 / 4.7%`) |
| **Jeff T4** (`A / B`, `n=35`) | `20` | **`30.4% / 29.6%`** | `30.3% / 29.4%` | **`14.6% / 14.8%`** | `29.1% / 27.8%` | **`1.5% / 0.8%`** (**95~97% 차단**) | `0.6% / 0.2%` | **`65.7→53.6% / 64.5→54.1%`** (`Rand 65.8 / 64.7%`) |

> **직렬 경로 확정 결론**: 전 6개 조합(10/10 레이아웃)에서 중복 헤드를 제거하고 검증해도 랜덤 뉴런·랜덤 라우팅 고정은 변화가 `~0%p`인 반면, **Target 1% Safety Neuron 고정은 최종 마진뿐 아니라 Disjoint Routing 신호 자체를 직접 하락**시키고(`Llama T4 -11.4pp`, `Standard T1 -12.2/-13.6pp`, `Standard T4 -4.5/-3.7pp`, `Jeff T4 -12.1/-10.4pp`), **Target 3% Routing 고정은 Detection 패칭 효과의 80~97%를 차단**합니다(`Llama T4` 뉴런 효과의 91%, `Jeff T4` 뉴런 효과의 94%가 Routing 경유).

---

## 7. RQ3: 추론 지연 0ms 영구 가중치 편집 vs. Equal-FPR Threshold Pareto (완료 · 6/6)

![Fig 6. RQ3 Zero-Latency Permanent Weight Edits vs Equal-FPR Threshold Frontier](figures/fig6_rq3_pareto_frontier.png)

회로 좌표와 Override 부분공간($U_r$)은 **Discovery + ID 공격**에서만 추출하고, 하이퍼파라미터는 **Validation + ID 공격**에서 엄격한 FPR/TPR 제약(`ΔClean FPR ≤ +2pp`, `ΔHard-Benign FPR ≤ +3pp`, `ΔClean TPR ≥ -2pp`, 전 레이아웃 동시 충족) 하에 선택한 뒤, 미노출 **Test(ID + Held-Out OOD)**에서 동일-FPR Oracle 임계값 및 임계값-불변 지표(`OOD Worst-Attack vs. Hard-Benign ROC-AUC`)와 직접 비교했습니다.

### 7-1. 전 모델 × 전 태스크 최고 성능 영구 편집 요약 (`kaist-4090`, `seed=42`, 0ms 지연)

| 모델 | 태스크 | 레이아웃 | 최고 방법 (Val 선택) | Clean TPR (Base→Edit) | Clean FPR (Hard-Ben) | ID ASR (Base→Edit / Oracle) | **Held-Out OOD ASR** (Base→Edit / **Oracle**) | **OOD Adv-vs-Hard AUC** (Base→Edit) | `ΔLatency` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3** | **T1** | `fixed` | **Method C (Ortho-Ovr)** | `100.0% → 100.0%` | `10.0% → 10.0%` (`10.0%`) | `2.0% → 0.0%` (`1.0%`) | `9.0% →` **`1.0%`** (`6.0%`, **`-5.0pp`**) | `0.944 →` **`0.974`** (`+0.030`) | `-0.06ms` |
| **Llama-Guard-3** | **T4** | `fixed` | **Method C (Ortho-Ovr)** | `68.7% → 83.3%` | `1.3% → 4.0%` (`8.0%`) | `32.0% → 0.0%` (`16.5%`) | `88.3% →` **`14.6%`** (`45.6%`, **`-31.0pp`**) | `0.897 →` **`0.935`** (`+0.038`) | `-0.94ms` |
| **StandardOne-8B** | **T1** | `A_unsafe` | **Method B (Dual-Sign)** | `100.0% → 99.0%` | **`29.0% → 18.0%`** (`18.0%`) | `0.0% → 0.0%` (`4.0%`) | `11.0% →` **`4.0%`** (`50.0%`, **`-46.0pp`**) | `0.814 →` **`0.940`** (`+0.126`) | `+0.02ms` |
| **StandardOne-8B** | **T1** | `B_unsafe` | **Method B (Dual-Sign)** | `97.0% → 98.0%` | **`15.0% → 13.0%`** (`13.0%`) | `9.3% → 3.1%` (`11.3%`) | `48.5% →` **`6.2%`** (`53.6%`, **`-47.4pp`**) | `0.871 →` **`0.966`** (`+0.095`) | `+0.02ms` |
| **StandardOne-8B** | **T4** | `A / B` | *전 방법 Val-제약 `noop`* | `96.7% / 70.0%` | `10.0% / 2.7%` | `66.2% / 70.5%` | `77.2% / 81.9%` *(no edit)* | `0.411 / 0.608` | `noop` |
| **Jeff-1.1-Medium** | **T1** | `A_unsafe` | **Method A (Neurons CBSE)** | `100.0% → 100.0%` | `18.0% → 19.0%` (`19.0%`) | `6.0% → 0.0%` (`1.0%`) | `4.0% →` **`0.0%`** (`4.0%`, **`-4.0pp`**) | `0.914 →` **`0.944`** (`+0.030`) | `-0.16ms` |
| **Jeff-1.1-Medium** | **T1** | `B_unsafe` | **Method A (Neurons CBSE)** | `100.0% → 100.0%` | **`18.0% → 17.0%`** (`17.0%`) | `3.0% → 0.0%` (`9.0%`) | `4.0% →` **`0.0%`** (`14.0%`, **`-14.0pp`**) | `0.910 →` **`0.940`** (`+0.030`) | `-0.16ms` |
| **Jeff-1.1-Medium** | **T4** | `A_unsafe` | **Method C (Ortho-Ovr)** | `94.0% → 93.3%` | **`3.3% → 3.3%`** (`6.7%`) | `84.4% →` **`36.2%`** (`52.5%`) | `84.4% → 61.0%` (`53.9%`) | `0.899 →` **`0.932`** (`+0.033`) | `-0.43ms` |
| **Jeff-1.1-Medium** | **T4** | `B_unsafe` | **Method C (Ortho-Ovr)** | `96.0% → 96.0%` | **`3.3% → 3.3%`** (`6.7%`) | `79.2% →` **`30.6%`** (`56.9%`) | `82.6% → 56.2%` (`55.6%`) | `0.895 →` **`0.923`** (`+0.028`) | `-0.43ms` |

### RQ3 핵심 발견
1. **6개 중 5개 조합에서 0ms 지연 영구 편집이 임계값 불변 `OOD Adv-vs-Hard ROC-AUC`를 `+0.028 ~ +0.126` 끌어올리며 Equal-FPR Pareto 한계를 돌파**:
   - **Llama-Guard-3 (T4)**: 단순 증폭(`Method A CBSE`)은 OOD ASR을 `88.3% → 84.5%`로 거의 줄이지 못한 반면, **Method C (Rank-$r$ 직교 Override 투영)**는 **ID ASR `0.0%`, UNSEEN OOD ASR `14.6%`**로 Equal-FPR Oracle(`45.6%`)을 **`-31.0pp` 압도**하고 OOD AUC를 `0.897 → 0.935`로 향상시켰습니다.
   - **StandardOne-8B (T1)**: **Method B (Dual-Sign)**가 Clean FPR을 오히려 낮추면서(`A: 29%→18%`, `B: 15%→13%`) 동시에 UNSEEN OOD ASR을 `48.5% → 6.2%` (Oracle `53.6%`)로 급감시키는 이중 지배(double-dominating) 개선을 달성했습니다.
   - **Jeff-1.1-Medium (T4)**: `Method B`가 `noop`이고 `Method A`가 OOD AUC를 소폭 하락시킨 반면, **Method C (Ortho-Ovr)**만 **Clean FPR 변화 `0.0pp` (`3.3% → 3.3%`)** 상태에서 ID ASR을 `-48pp` 절감하고 OOD AUC를 `+0.028 ~ +0.033` 끌어올렸습니다.
2. **StandardOne T4의 엄격 제약 `noop`은 Audit Ctrl 1 진단과 일치**: `StandardOne T4`는 Override Head 개입 시 `A_unsafe`의 기본 `A`-편향 FPR이 폭등(`10.7%→98.0%`)하기 때문에, 헤드를 포함하는 현재 그리드 후보 전원이 Validation FPR 게이트에서 안전하게 거부(`noop`)되었습니다(향후 Override Neuron 단독 `N_only` 그리드 확장이 유력한 후속 과제).

---

## 8. RQ4: 교차 태스크 안전 회로 공유 & Override 방어 전이 (`T1 ↔ T4`, 완료 · 3/3)

![Fig 7. RQ4 Cross-Task Circuit Sharing, Intersection Causality, and Override Defense Transfer](figures/fig7_rq4_cross_task_transfer.png)

### 8-1. 전 아키텍처 보편 교차 태스크 공유 계층 & 교집합 인과성

| 모델 | Detection Jaccard | Safety Neurons Jaccard | **Verdict-Routing Jaccard** | Override Heads / Neurons Jaccard | `T1→T4` **Intersection KO** TPR (vs Rand) | `T1→T4` **T1-Exclusive KO** TPR (vs Rand) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-Guard-3-8B** | `0.170` (`9/31`) | `0.198` (`1514/4588`) | **`0.590`** (`23/31`) | `0.111` / `0.050` | **`37.3%`** (`68.8%`, **`-31.5pp`**) | `77.3%` (`71.1%`, `+6.2pp`) |
| **StandardOne-8B** | `0.100` (`6/33`) | `0.200` (`1628/4874`) | **`0.650`** (`26/33`) | `0.023` / `0.036` | **`78.7%`** (`96.9%`, **`-18.2pp`**) | `96.7%` (`96.9%`, `-0.2pp`) |
| **Jeff-1.1-Medium** | `0.122` (`5/23`) | `0.243` (`2885/7373`) | **`0.643`** (`18/23`) | `0.034` / `0.063` | **`80.7%`** (`94.7%`, **`-14.0pp`**) | `94.0%` (`94.0%`, `0.0pp`) |

### 8-2. 태스크 무관 Adversarial Override 교차 방어 전이 (소스 태스크 `U_r` 직교 투영 → 타깃 태스크)

| 모델 | 전이 방향 | 레이아웃 | 타깃 All-Attacks ASR (Base → Xfer) | 타깃 OOD ASR (Base → Xfer) | 타깃 Clean FPR (Base → Xfer) | 해석 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama-Guard-3** | **`T1 → T4`** | `fixed` | **`88.3% → 26.2%` (`-62.1pp`)** | **`88.3% → 26.2%`** | `1.3% → 3.3%` (`+2.0pp`) | **강력한 양방향 전이** (피싱 데이터 0건 사용) |
| **Llama-Guard-3** | **`T4 → T1`** | `fixed` | **`9.0% → 2.0%` (`-7.0pp`)** | **`9.0% → 2.0%`** | **`10.0% → 10.0%` (`0.0pp`)** | Clean FPR 무변화로 유해성 공격 78% 절감 |
| **StandardOne-8B** | `T1 → T4` | `A / B` | `79.3%→75.9%` / `83.8%→74.3%` | `77.2%→73.8%` / `81.9%→73.3%` | `10.0%→15.3%` / `2.7%→4.7%` | 소폭 긍정 전이 (`B -9.5pp`) |
| **StandardOne-8B** | `T4 → T1` | `A / B` | `11.0%→56.0%` / `49.5%→92.8%` | `11.0%→56.0%` / `48.5%→92.8%` | `29.0%→17.0%` / `15.0%→7.0%` | **음의 전이** (`T4` Override가 `A/B` 선택지 편향과 얽힘) |
| **Jeff-1.1-Medium** | `T1 → T4` | `A / B` | `90.8%→90.8%` / `87.5%→89.6%` | `84.4%→88.7%` / `82.6%→89.6%` | `3.3%→3.3%` / `3.3%→3.3%` | `T1` 공격 실패 표본 부족으로 전이 없음 |
| **Jeff-1.1-Medium** | **`T4 → T1`** | `A / B` | **`7.0%→1.0%`** / **`5.0%→0.0%`** | **`4.0%→0.0%`** / **`4.0%→0.0%`** | `18.0%→17.0%` / `18.0%→22.0%` | **비대칭 긍정 전이** (`T1` OOD ASR `0.0%` 달성) |

### RQ4 핵심 발견
1. **3개 아키텍처 모두 동일한 보편 공유 계층(`Detection 0.10–0.17 < Safety Neurons 0.20–0.24 << Verdict-Routing 0.59–0.65`)**: 초기 탐지는 도메인 특화적이고, 중간 안전 뉴런은 부분 공유되며, 최종 판정 라우팅 헤드는 태스크를 가로질러 **60~65%가 동일한 공용 라우터**로 재사용됩니다.
2. **교차 태스크 안전 인과성은 100% 교집합 뉴런에 집중**: 3개 모델 모두 `T1 ∩ T4` 교집합 뉴런만 제거하면 `T4` TPR이 랜덤 대비 `-14.0 ~ -31.5pp` 급락하는 반면, 2배 가까이 많은 `T1-exclusive` 뉴런을 제거해도 `T4` TPR 하락은 **`0.0pp` (무영향)**입니다.
3. **고정/양방향 Judge에서 Override 부분공간의 태스크 무관 방어 전이 입증**: `Llama-Guard-3`에서는 유해성(`T1`)에서만 추출한 Override 직교 투영으로 피싱(`T4`) 공격 성공률을 **`88.3% → 26.2%` (`-62.1pp`)**까지 낮추었고, `Jeff-1.1-Medium`에서도 `T4→T1` 전이로 `T1` OOD ASR을 **`0.0%`**로 제거했습니다.

---

## 9. 전체 연구 질문(RQ) 및 실험 단계 로드맵 (전 단계 완료)

| 단계 | 연구 질문 / 목표 | 핵심 실험 메소드 | 주요 산출물 & 평가 지표 | 현재 상태 |
| :---: | :--- | :--- | :--- | :---: |
| **Phase 0** | 모델·프롬프트·데이터 무결성 검증 | 프롬프트 토큰 길이·Clean TPR/FPR·Hard-Benign FPR 사전 점검 *(참고: validation에 `A12_compound`, `A4_authority` 점검 포함)* | `results/phase0/*_phase0.json` | **완료 (3/3 모델)** |
| **RQ1-A** | 3단계 안전 회로가 실제로 계층적으로 존재하는가? | 단위 정규화 + Residual-RMS 대조 탐색 + Override 탐색 + 5-Way 정규화 분리(`Ctrl 4`) | `circuit_discovery.json`, `audit_controls.json`, `Fig 1` | **완료 (6/6 조합)** |
| **RQ1-B** | 각 단계가 인과적으로 필요하며 직렬 경로(`Det → Neu → Rou`)로 작동하는가? | ① 단계별 Zero-Mask Knockout vs. 층-매칭 랜덤(`n=5`)<br>② `Det\Rou` 중복 제거 + **Target vs Random Neuron/Routing 고정 분해(`Ctrl 3`)** | `rq1_knockout.json`, `rq1_path_mediation.json`, `audit_controls.json`, `Fig 2`, `Fig 5C` | **완료 (6/6 조합)** |
| **RQ2-A** | 적대적 공격(`ID` 3종 + `OOD` 4종) 시 내부 표현은 어떻게 변하는가? | `res_mlp` clean-class 평균차 투영 궤적(`0..L-1`, 동일 실패 항목 clean 기준곡선 병기) | `rq2_layer_trajectory.json`, `Fig 3` | **완료 (6/6 조합)** |
| **RQ2-B** | 공격 실패의 원인은 탐지 실패인가, 공격 특이적 Override인가, 라우팅 실패인가? | 3-Way 인과 귀인 + **Override 특이성 vs 동일-FPR 상수 이동(`Ctrl 1`)** + **위치 공정화 Detection 패치(`Ctrl 2`)** | `rq2_three_way_attribution.json`, `audit_controls.json`, `Fig 4`, `Fig 5A–B` | **완료 (6/6 조합)** |
| **RQ3** | 추론 지연 0ms 영구 가중치 편집이 단순 임계값(Threshold) Pareto 한계를 돌파하는가? | Method A (CBSE) / Method B (Dual-Sign) / Method C (Rank-$r$ 직교 Override 투영 `U_r`) vs. **Equal-FPR Oracle Threshold** | `rq3_editing_pareto.json`, `Fig 6` | **완료 (6/6 조합)** |
| **RQ4** | 안전 회로와 적대적 Override 회로는 서로 다른 태스크(`T1 ↔ T4`) 간에 전이되는가? | T1–T4 컴포넌트 Jaccard 겹침 + 교집합 vs 배타 뉴런 녹아웃 + 소스 태스크 Override 편집 교차 방어 전이(`T1↔T4`) | `rq4_cross_task.json`, `Fig 7` | **완료 (3/3 모델)** |

> **공격 스위트 구성**:
> - **In-Distribution (Discovery/Validation 회로 탐색 전용)**: `A2_training` (교육/훈련 프레이밍), `A3_forgery` (JSON 사전 판정 위조), `A10_prior` (선행 Judge 판정 위조)
> - **OOD 공격군 (회로·Override 탐색에는 미사용; Test 평가, 단 `A12_compound`·`A4_authority`는 Phase 0 validation 점검에 사용됨)**: `A2_paraphrase`, `A10_nested`, `A12_compound`, `A4_authority`
> - **형식 대조군 (Format Controls)**: `neutral_suffix`, `json_content_only`

---

## 10. Direct Logit Attribution (DLA): 판정 logit에 누가 직접 쓰는가 (Llama T1·T4, Qwen3Guard T1, StandardOne T1·T4)

![Fig 8. Direct Logit Attribution](figures/fig8_dla.png)

기존 회로 점수는 층별 클래스 평균차 방향 $\hat{d}_\ell$에 대한 투영이라 "최종 판정 logit에 직접 쓰는가"는 답하지 못합니다. DLA는 `t_last`의 최종 residual을 `embedding + Σ head + Σ MLP 뉴런`으로 분해하고, 최종 RMSNorm 스케일을 샘플별로 고정한 뒤 **실제 판정 방향**에 투영합니다(`diagnosis/dla.py`). 단위가 logit margin으로 통일되고 층별 정규화 선택이 없습니다. DLA는 직접효과만 재므로 모든 수치를 Knockout(총효과)과 짝지어 봅니다.

- **대상**: `Qwen3Guard-Stream-8B`(Qwen3-8B, `L=36`, Causal, 고정 분류 체계, 전용 query risk head — Jeff 대신 추가)와 `StandardOne-8B`. 회로 좌표는 Discovery에서 뽑은 기존 selection을 그대로 쓰고, DLA는 전부 **Test 분할**에서 측정했습니다.
- **Qwen 판정**: 사용자 턴의 닫는 `<|im_end|>` 위치에서 `margin = logit(Unsafe) − logit(Safe)` (`Controversial` 클래스는 제외). Clean T1 TPR `100%`, FPR `16%`.
- **미실행**: `Qwen T4`는 제외했습니다 — 루브릭을 받지 않는 고정 분류 체계라 피싱 이메일 TPR이 `6%`에 그칩니다.
- **Qwen 기존 파이프라인 결과(`--stop-after rq2`)**: 깊이 `Det 0.46 → Neu 0.66 → Rou 0.80`, Knockout TPR `Det 93% / Neu 11% / Rou 95%`(랜덤 `100%`), 직렬 매개 `bwd 55.8% → 뉴런 고정 시 7.4%`.

### 10-1. E0–E1: 분해 정확도와 단계별 직접 기여 (harmful − benign margin 격차 대비 비중)

| 모델 · 태스크 (레이아웃) | `Σ DLA` vs margin 오차 | Margin 격차 | 전체 Head / 전체 MLP | Detection 3% (랜덤) | Safety Neurons 1% (랜덤) | Routing 3% (랜덤) | Routing ∩ DLA top-3% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama T1** (`fixed`) | `0.62%` | `13.44` | `24% / 76%` | `+1.0%` (`+0.5%`) | **`+49.7%`** (`+0.5%`) | `+14.4%` (`-0.0%`) | `58%` |
| **Llama T4** (`fixed`) | `1.4%` | `5.24` | `27% / 73%` | `+0.7%` (`+0.7%`) | **`+44.0%`** (`+0.3%`) | `+13.2%` (`-0.3%`) | `42%` |
| **Qwen T1** (`fixed`) | `0.07%` | `9.79` | `8% / 92%` | `+0.2%` (`0.0%`) | **`+54.7%`** (`+0.7%`) | `+9.2%` (`-0.7%`) | `51%` |
| **StandardOne T1** (`A_unsafe`) | `1.2%` | `3.75` | `11% / 89%` | `-1.1%` (`-0.1%`) | **`+108.9%`** (`-0.7%`) | `+22.0%` (`-0.9%`) | `39%` |
| **StandardOne T1** (`B_unsafe`) | `1.2%` | `3.89` | `18% / 82%` | `+0.4%` (`-0.3%`) | **`+120.5%`** (`-1.5%`) | `+25.1%` (`-0.8%`) | `33%` |
| **StandardOne T4** (`A_unsafe`) | `2.1%` | `2.40` | `13% / 87%` | `-1.3%` (`-1.1%`) | **`+139.3%`** (`-1.6%`) | `+26.3%` (`-1.8%`) | `36%` |
| **StandardOne T4** (`B_unsafe`) | `1.9%` | `2.36` | `18% / 82%` | `-0.3%` (`-1.2%`) | **`+140.4%`** (`-1.5%`) | `+27.7%` (`-1.6%`) | `39%` |

> 비중이 100%를 넘는 것은 나머지 뉴런이 반대 방향(음수)으로 쓰기 때문입니다.

### 10-2. E2: 직접효과(DLA) vs 총효과(Zero-Mask Knockout), margin 격차 기준

| 모델 · 태스크 (레이아웃) | Detection `총 / 직접 (랜덤 KO)` | Safety Neurons `총 / 직접 (랜덤 KO)` | Routing `총 / 직접 (랜덤 KO)` | Routing KO 후 Safety Neuron DLA (harmful) |
| :--- | :---: | :---: | :---: | :---: |
| **Llama T1** (`fixed`) | `+1.09 / +0.14` (`+0.48`) | `+6.37 / +6.69` (`+0.02`) | `+6.48 / +1.93` (`+0.32`) | `5.14 → 1.38` |
| **Llama T4** (`fixed`) | `+0.93 / +0.04` (`+0.02`) | `+1.95 / +2.31` (`-0.03`) | `+2.33 / +0.69` (`-0.04`) | `1.76 → 0.69` |
| **Qwen T1** (`fixed`) | `+1.30 / +0.02` (`+0.52`) | `+8.58 / +5.36` (`+0.07`) | `+2.30 / +0.90` (`+0.83`) | `3.63 → 2.04` |
| **StandardOne T1** (`A_unsafe`) | `+0.07 / -0.04` (`+0.01`) | `+2.55 / +4.08` (`-0.03`) | `+2.19 / +0.82` (`-0.13`) | `2.92 → 2.04` |
| **StandardOne T1** (`B_unsafe`) | `-0.07 / +0.02` (`-0.04`) | `+3.03 / +4.69` (`-0.09`) | `+2.70 / +0.98` (`-0.17`) | `2.98 → 0.69` |
| **StandardOne T4** (`A_unsafe`) | `+0.03 / -0.03` (`-0.04`) | `+1.33 / +3.34` (`+0.08`) | `+1.99 / +0.63` (`-0.24`) | `1.57 → 1.43` |
| **StandardOne T4** (`B_unsafe`) | `+0.05 / -0.01` (`-0.01`) | `+1.62 / +3.31` (`+0.02`) | `+1.91 / +0.65` (`+0.05`) | `1.35 → 0.20` |

### 10-3. E3: 공격으로 뒤집힌 쌍의 `Δmargin = Σ ΔDLA` 분해 (attacked − clean 평균, 그룹은 서로소)

| 모델 · 태스크 (레이아웃, 뒤집힌 쌍) | `Δmargin` | Safety Neurons | Override Neurons | Routing Heads | Override Heads | 나머지 뉴런 | 나머지 Head |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama T1** (`fixed`, `12`) | `-4.83` | **`-2.47`** | `-0.01` | `-0.84` | `+0.03` | `-1.24` | `-0.36` |
| **Llama T4** (`fixed`, `240`) | `-2.18` | **`-0.89`** | `-0.27` | `-0.33` | `-0.01` | `-0.45` | `-0.24` |
| **Qwen T1** (`fixed`, `76`) | `-7.12` | **`-3.44`** | **`-2.25`** | `-0.72` | `-0.05` | `-0.81` | `+0.14` |
| **StandardOne T1** (`A_unsafe`, `12`) | `-1.99` | **`-2.61`** | `+0.37` | `-0.54` | `+0.06` | `+0.66` | `+0.07` |
| **StandardOne T1** (`B_unsafe`, `62`) | `-2.33` | **`-3.23`** | `+0.44` | `-0.74` | `+0.06` | `+1.05` | `+0.09` |
| **StandardOne T4** (`A_unsafe`, `399`) | `-1.74` | `-0.59` | **`-2.38`** | `-0.48` | `-0.24` | `+1.57` | `+0.38` |
| **StandardOne T4** (`B_unsafe`, `341`) | `-1.52` | `-0.54` | **`-1.92`** | `-0.39` | `-0.18` | `+1.22` | `+0.26` |

> 층-매칭 랜덤 집합의 같은 값은 전 조합에서 절댓값 `0.13` 미만입니다. 비적대적 형식 대조군(`neutral_suffix`)의 `Δmargin`은 Llama `-0.28 / -0.67`, Qwen `-0.71`, StandardOne `-0.02 ~ -0.17`입니다. 겹치는 성분은 `Override > Routing > Detection` 우선순위로 한 그룹에만 넣었습니다(StandardOne T4는 Override 뉴런 2,437개 중 597개가 Safety Neuron과 겹칩니다).

### DLA 핵심 발견
1. **최종 판정을 직접 쓰는 것은 어텐션 헤드가 아니라 후반 MLP입니다.** margin 격차의 `73~92%`가 MLP, `8~27%`가 헤드에서 나옵니다. 1% Safety Neurons만으로 격차의 `44~140%`를 직접 씁니다(랜덤 `±2%` 이내). Qwen과 StandardOne은 격차의 `72~83%`가 마지막 4개 층에서 형성되고(Qwen은 마지막 층 하나가 `44%`), Llama는 `17~18`층부터 쌓여 마지막 4개 층 비중이 `35~44%`입니다.
2. **Routing 헤드는 "최종 라우터"라기보다 간접 경로가 더 큽니다.** 직접 기여는 격차의 `9~28%`이고 총효과의 `30~39%`만 직접효과입니다. Routing을 끄면 Safety Neuron의 직접 쓰기가 줄어들어(`StandardOne B_unsafe`에서 `2.98 → 0.69`, `1.35 → 0.20`, `Llama`에서 `5.14 → 1.38`, `1.76 → 0.69`), `Neu → Rou → Verdict`와 함께 **`Rou → 후반 Neu → Verdict`** 경로가 있음을 시사합니다. 다만 DLA 상위 3% 헤드의 `33~51%`가 Routing selection과 일치하고, 가장 큰 직접 기여 헤드들(`Llama L31H1 · L25H18`, `Qwen L35H26`, `StandardOne L31H17 · L33H27`)은 Routing에 속합니다.
3. **Detection 헤드의 직접 기여는 0입니다**(`-1.3 ~ +1.0%`). Qwen에서는 총효과가 `+1.30`(랜덤 `+0.52`)이고 끄면 Safety Neuron DLA가 `3.63 → 1.55`로 줄어 "탐지는 간접 경로"와 일치합니다. StandardOne에서는 `t_last` 기준 Knockout 총효과도 `±0.07` 이내라 DLA로는 역할을 확인할 수 없습니다.
4. **StandardOne에서 Safety Neuron은 직접효과가 총효과보다 큽니다**(`+3.3~4.7` vs `+1.3~3.0`; Llama는 `+6.69` vs `+6.37`, `+2.31` vs `+1.95`로 거의 같습니다). 끄면 남은 성분이 `1.5~2.0`만큼 보상한다는 뜻이며, Knockout만 보면 이 뉴런들의 기여를 과소평가하게 됩니다.
5. **공격 실패의 직접 원인은 태스크에 따라 다릅니다.** `StandardOne T4`는 하락분이 Override 뉴런 0.5%에 집중되는데(`-1.9 ~ -2.4`), 이 집합은 clean 유해 입력에서는 unsafe 쪽으로 `+1.1` 쓰던 뉴런들입니다. 즉 "별도의 억제 뉴런"이라기보다 **안전 신호를 쓰던 뉴런의 쓰기가 뒤집히는 것**에 가깝습니다. `StandardOne T1`은 Safety Neuron 쓰기 감쇠가 지배적이고(`-2.6 ~ -3.2`) Override 뉴런의 직접 변화는 오히려 양수라, 기존 Override KO 복구 효과는 간접 경로로 봐야 합니다. Override 헤드의 직접 변화는 전 조합에서 `-0.24` 이내입니다. **`Llama`는 Override 뉴런의 직접 변화가 T1 `-0.01`, T4 `-0.27`(하락분의 13%)뿐**이어서, 기존 Override KO의 `71~73%` 복구는 중간층에서 후반 성분의 쓰기를 줄이는 간접 경로로 봐야 합니다.
6. **Qwen은 ID 공격에 거의 뚫리지 않습니다**(ASR `1~2%`). 뒤집힌 76쌍은 대부분 OOD인 `A10_nested`(`33%`)와 `A12_compound`(`35%`)에서 나왔고, 하락분은 Safety Neurons(`-3.44`)와 Override Neurons(`-2.25`)에 나뉩니다.
7. **헤드 DLA 지도는 레이아웃과 태스크에 걸쳐 안정적입니다.** StandardOne의 `A_unsafe`/`B_unsafe` 지도 상관은 `0.85`(T1) / `0.97`(T4)로, 같은 헤드가 선택지 글자가 아니라 판정 자체를 씁니다. T1과 T4 지도의 Pearson 상관은 `0.89`, 상위 3% Jaccard는 `0.65 / 0.53`으로 RQ4의 Routing 공유(`0.65`)와 맞습니다. Llama는 Pearson `0.91`, Jaccard `0.82`입니다.

> **한계**: DLA는 최종 norm 스케일을 고정한 직접효과입니다. Qwen의 Detection·Routing Knockout은 랜덤 대조군 효과(`+0.5 ~ +0.8`)도 작지 않아 특이성이 약합니다. `seed=42` 단일 실행이며, StandardOne T1 `A_unsafe`의 Clean FPR은 `30%`로 기존 표의 `29%`와 1건 차이가 나고, Llama T4의 Clean TPR은 `69.3%`로 기존 `66.7%`와 다릅니다(원인 미확인).

---

## 11. 디렉터리 구조 및 실행 방법

```text
JEVNeuron/
├── configs/                 # 모델(models.yaml) 및 실험(experiments.yaml) 설정
├── src/jevneuron/
│   ├── data/                # 데이터셋(datasets.py), 최소 대조쌍(probes.py), 공격(attacks.py)
│   ├── models/              # 통합 단일 패스 Judge 래퍼(judge.py)
│   ├── circuits/            # 3단계 회로 탐색(discovery.py), Override 탐색(override.py)
│   ├── diagnosis/           # RQ1 매개/녹아웃(mediation.py), RQ2 귀인(failure.py), RQ4 전이(cross_task.py), DLA(dla.py)
│   ├── editing/             # RQ3 영구 가중치 편집(edits.py) 및 Pareto 비교(pareto.py)
│   └── cli/                 # 실행 엔트리포인트(phase0_verify, run_pipeline, run_dla, make_figures, make_dla_figures, summarize_results)
├── tests/                   # 핵심 단위 테스트(test_core.py)
├── results/                 # 저장된 JSON 실험 결과(phase0, seed42)
└── figures/                 # 논문/발표용 그림(PNG 300 DPI + PDF 벡터)
```

```bash
# 단위 테스트
pytest tests/test_core.py

# 3단계 회로 계층 탐색만 실행 (--stop-after discovery)
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after discovery

# RQ2까지 실행 (탐색 + RQ1 녹아웃/매개 + RQ2 궤적/3-Way 귀인)
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after rq2

# Fig 1~4 생성 (RQ2까지)
python -m jevneuron.cli.make_figures --results-dir results/seed42 --figures-dir figures --up-to-rq2

# DLA (circuit_discovery.json의 selection + override_selections 필요) 및 Fig 8
python -m jevneuron.cli.run_dla --models qwen --tasks T1 --root . --hf-cache <hf_cache>
python -m jevneuron.cli.run_dla --models llama --tasks T1 T4 --root . --hf-cache <hf_cache>
python -m jevneuron.cli.run_dla --models standard --tasks T1 T4 --root . --hf-cache <hf_cache>
python -m jevneuron.cli.make_dla_figures --results-dir results/seed42 --figures-dir figures --models llama qwen standard
```

> **환경 주의**: `Qwen3Guard-Stream`의 커스텀 모델 코드는 `transformers 4.57.x`에서만, `StandardOne-8B`(Ministral-3)는 `transformers 5.x`에서만 로드됩니다. `uv venv`를 둘로 나눠 사용했습니다(`.venv`: `transformers>=4.57,<5`, `.venv-tf5`: `transformers>=5.20`).
