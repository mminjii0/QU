# Phase 2: ETF–NAV 괴리 해소·경로 귀속·호가 의사결정 평가 설계

- 작성일: 2026-11-05
- 상태: approved for implementation — pre-access freeze
- 이력: reviewed — revision required before implementation → revised (검토 1~9번 반영, `848c0c2`) → approved → Phase 1 immutable boundary clarification (결과 정의 변경 없음) → Task 6 평가표 정의 동결 (7.3절: H2 표본 규칙, 행 위계·판정 열, bootstrap 기록, 빈 선택적 z 구간 not estimable, daily_effects)
- Phase 1 동결 커밋: `fe4c328`
- Phase 2 성격: 9/21~9/30 limited internal out-of-sample 평가

## 1. 목적

Phase 2는 새로운 모델이나 하이퍼파라미터를 찾는 단계가 아니다. Phase 1에서 동결한 모델과 feature 정의를 사용해 다음을 평가한다.

1. 구성종목 QI의 증분 예측력이 이후 기간에도 유지되는가.
2. QI가 괴리 해소량을 더 잘 예측하는가.
3. QI의 정보가 ETF 경로와 NAV 경로 중 어디에 주로 반영되는가.
4. 이 정보가 ETF 체결 이후의 price impact와 realized spread를 구분하는 데 도움이 되는가.

연구 검증이 주 분석이고, quote-skew 관련 평가는 실무 보조분석이다. 실제 LP 주문, queue position, LP 체결 식별자가 없으므로 P&L, Sharpe, 실제 체결률은 주장하지 않는다.

## 2. 데이터 지위와 금지사항

- 개발·학습기간: 9/1~9/18의 14거래일
- 평가기간: 9/21~9/30
- 평가기간은 모델 점수를 매기는 데 사용된 적은 없지만, 이전 FV 분석과 PDF 확인 이력이 있으므로 pristine test가 아니라 limited internal OOS이다.
- 9월 평가 이후 feature, 하이퍼파라미터, clipping, 임계값 또는 라벨 정의를 바꿔 같은 기간에서 확증 결과를 다시 만들지 않는다.
- 12개 LightGBM 후보 탐색은 Phase 2 전에 실시하지 않는다.
- 최종 외부 확인은 Phase 2 결과를 이용한 변경 없이 이후의 완전히 새로운 기간에서 수행한다.

## 3. 예측 생성 프로토콜

가설별 평가 프로토콜은 다음으로 고정한다. H1은 10/31 사전등록(확인 계획 3.1절)을 수정하지 않는다.

| 가설 | 주 판정 | 강건성 |
|---|---|---|
| H1 | fixed-origin (개발 14일로 한 번 학습, 테스트 6일 동안 재학습·온라인 갱신 없음) | expanding-origin (운영적 강건성) |
| H2-1, H2-2 | expanding-origin (사전 정의) | fixed-origin |

H1과 H2는 서로 다른 평가 프로토콜이므로 두 가설의 효과 크기를 직접 비교하지 않는다.

### 3.1 expanding-origin (H2 주 분석, H1 강건성)

각 평가일 `d`에 대해 `date < d`인 거래일만 사용해 모델을 다시 학습한다.

- 9/21 모델: 9/1~9/18 학습
- 이후 모델: 해당 평가일 전일까지 학습
- 당일 및 미래 자료는 학습·scaling·clipping 경계 계산에 사용하지 않는다.
- 알고리즘, feature 목록, feature 순서, 파라미터와 seed는 모든 평가일에 고정한다.

이는 테스트 결과를 이용한 모델 선택이 아니라 사전에 고정된 prequential forecasting이다.

### 3.2 fixed-origin (H1 주 판정, H2 강건성)

9/1~9/18 전체로 한 번 학습한 뒤 9/21~9/30 전체에 같은 모델을 적용한다. 테스트일은 학습에 쓰지 않는다.
가설별 역할은 위 표로 고정하며, 결과를 본 뒤 유리한 프로토콜을 고르지 않는다.

### 3.2.1 평가기간 접근 단계

- `september_prequential_evaluation` (expanding-origin): 평가일 `d`마다 학습 읽기는 `date < d`, 점수 계산은 `date == d`만 허용하고
  `date > d`는 금지한다. 각 접근을 `train` 또는 `score`로 기록한다.
- fixed-origin: 학습은 개발 14일만, 점수는 테스트 6일만 허용한다.
- processed 파일뿐 아니라 원자료 ZIP과 ZIP member 읽기도 같은 날짜 가드를 거친다. ZIP 목록 확인은 metadata access로 기록하고,
  member 내용은 날짜가 허용될 때만 읽는다. 호가와 Fill은 같은 중앙 파일 접근 함수를 거친다.

### 3.3 공통 실행조건

- CPU
- `n_jobs=8`
- seed 0
- LightGBM 4.7.0
- 기존 C1 파라미터 = 코드의 `baselines.LGBM_PARAMS` 그대로: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`,
  `colsample_bytree=0.5`, `subsample=0.8`, `subsample_freq=1` (행 subsampling 활성화), `min_child_samples=200`, `random_state=0`,
  `n_jobs=8`, `verbose=-1`
- 기록: 코드의 `LGBM_PARAMS`와 학습 직전 estimator의 `get_params()`를 함께 저장
- 새 조기 종료 없음
- h10 주 시계, h30 보조 시계
- 기존 1초 격자, 학습 stride 및 평가 규칙 유지

## 4. Feature 비교

| 이름 | 구성 | 역할 |
|---|---|---|
| M00 | 기존 G0+G1 | QI 없는 기준 |
| M10 | G0+G1+G2 | QI 포함 주 모델 |
| M01 | G0+G1+CTRADE | 체결흐름 통제 기준 |
| M11 | G0+G1+CTRADE+G2 | 체결흐름 통제 후 QI |

- 주 비교: `M10 − M00`
- 강건성 비교: `M11 − M01`
- with-QI와 no-QI 사이에서 QI 외의 행, 타깃, 전처리, non-QI feature는 같아야 한다.

## 5. 타깃과 경로 귀속

Phase 1과 동일한 단순수익률 정의를 유지한다.

\[
\Delta_t^{(h)}=r_{t,h}^{ETF}-r_{t,h}^{NAV}
\]

수렴 방향은 Phase 1/B′에서 사용한 평활 괴리 `z_t` (평활 평소 대비 괴리 / σ, `taskb_sec`의 `z` column)의 부호로 정한다.
새로 계산하지 않고 B′와 같은 column·같은 계산 경로를 재사용한다.

\[
C_t^{ETF}=-\operatorname{sign}(z_t)r_{t,h}^{ETF}
\]

\[
C_t^{NAV}=\operatorname{sign}(z_t)r_{t,h}^{NAV}
\]

\[
C_t=C_t^{ETF}+C_t^{NAV}=-\operatorname{sign}(z_t)\Delta_t^{(h)}
\]

- `C > 0`: 괴리 축소
- `C <= 0`: 괴리 유지 또는 확대
- `C > 0`이고 `C_ETF >= C_NAV`: ETF 주도 해소
- `C > 0`이고 `C_NAV > C_ETF`: NAV 주도 해소
- `z_t = 0`인 표본은 원인분류에서 UNDEFINED로 두고 개수를 공개한다.

연속형 `C`, `C_ETF`, `C_NAV`가 주 분석이다. 3분류는 본 연구에서 만든 해석 라벨이므로 보조분석으로만 사용한다.

## 6. 가설과 주장 순서

### H1: 기존 QI 증분효과의 기간 일반화

- 모델: ETF·NAV 분해 방식
- 비교: `M10 − M00`
- 타깃: `delta_gap`
- 시계: h10
- 프로토콜: fixed-origin (주 판정), expanding-origin (강건성)
- 지표: `pooled_within_day_rank_ic` 차이
- 기존 판정규칙: 30분 블록과 날짜 bootstrap 95% 구간이 모두 0 초과

이는 Phase 1에서 정한 기존 가설의 OOS 확인이다.

### H2-1: QI가 괴리 해소량 예측을 개선한다

- 모델: 직접 `delta_gap` 학습
- 비교: `M10 − M00`
- 타깃: 연속형 `C`
- 시계: h10
- 프로토콜: expanding-origin (주), fixed-origin (강건성)
- 주 지표: `pooled_within_day_rank_ic` 차이
- 보조 지표: MAE 차이, 괴리 축소 여부 AUC

### H2-2: QI 정보는 ETF보다 NAV 경로에 더 많이 반영된다

- 모델: ETF·NAV 분해 학습
- 지표:

\[
(IC_{NAV}^{M10}-IC_{NAV}^{M00})-(IC_{ETF}^{M10}-IC_{ETF}^{M00})
\]

- H2-1이 지지될 때만 H2-2를 순차적으로 확증 해석한다.

### H2-3: 사건 분류

- 클래스: 미해소, ETF 주도, NAV 주도
- 지표: macro-F1, balanced accuracy, confusion matrix, 클래스별 표본 수
- 보조·해석 결과이며 단독으로 강한 주장을 만들지 않는다.

## 7. 통계 추론

### 7.0 주 IC 정의

모든 가설의 주 IC는 Phase 1과 같은 `pooled_within_day_rank_ic`다.

1. 날짜마다 실제값과 예측값의 순위를 계산한다.
2. 날짜별 순위를 이어 붙인다.
3. 이어 붙인 두 순위열의 상관을 한 번 계산한다.

기존 Phase 1 metric 함수(`taskb_sec.metrics_from`, `continuous_metrics.point_metrics(dates=...)`)를 재사용한다.
날짜별 Spearman IC와 그 평균은 보조 지표이며 주 결과를 대신하지 않는다.

### 7.1 기존 H1

Phase 1과의 직접 비교를 위해 기존의 paired 30분 블록 bootstrap과 날짜 bootstrap을 그대로 재현한다.

### 7.2 신규 H2

- 주 추론: 일중 시계열을 유지하는 paired stationary bootstrap
- 평균 block length: 1,800초. 기존 30분 의존 단위와 비교 가능하도록 테스트 개봉 전에 고정한다.
- 구현: 초 단위 Python 반복이 아닌 배치 벡터화 구현. 요구조건은 동일 seed면 동일 결과, restart 확률 1/block_length,
  index 주변분포 균등, 기대 연속확률 1−1/block_length, 실제값과 M00/M10 예측이 같은 index로 함께 재표본, 메모리 제한을 위한
  draw 배치 처리, 같은 date·block length·seed의 index를 여러 비교에서 재사용. 작은 표본에서 느린 참조 구현과 분포·구간을 대조하되
  index 원소별 동일성은 요구하지 않는다. 최종 구현과 seed는 테스트 개봉 전에 동결한다.
- 민감도: 평균 block length 600초와 3,600초
- 날짜별 효과와 양수인 날짜 수를 전부 공개한다.
- 날짜 bootstrap은 평가일 수가 적으므로 강건성 지표로 보고, 신규 H2의 유일한 판정근거로 삼지 않는다.
- MAE 같은 loss 차이는 serial dependence를 반영한 Diebold–Mariano류 결과를 보조로 제공할 수 있다.

Stationary bootstrap과 fixed 30분 bootstrap 중 유리한 쪽을 사후 선택하지 않는다. 각 방법의 지위를 위와 같이 고정한다.

### 7.3 평가표 정의 (Task 6, 테스트 개봉 전 동결)

구현: `phase2_scientific_eval.py`. 구현계획 Task 6의 "Frozen Task 6 definitions"와 같은 내용이다.

표본·통계량
- H2-1: 직접 `delta_gap` 예측으로 `C = −sign(z)·Δ`, `Ĉ = −sign(z)·Δ̂`. `z = 0` 행은 `C = 0`으로 포함한다.
- H2-2: `z = 0` 행은 제외하고 NAV·ETF 공통 행만 쓴다. `C_NAV = sign(z)·r_nav`, `C_ETF = −sign(z)·r_etf`와 같은 부호를 붙인 예측의
  `pooled_within_day_rank_ic`로 `(IC_NAV^new − IC_NAV^base) − (IC_ETF^new − IC_ETF^base)`를 계산한다. bootstrap replicate마다
  네 IC와 최종 contrast를 같은 index로 함께 다시 계산하며, 개별 CI를 따로 계산한 뒤 빼지 않는다.
- 부호 없는 경로 IC (`IC(r̂_NAV, r_NAV)`, `IC(r̂_ETF, r_ETF)`, Phase 1 `ic_nav`·`ic_etf`)는 path 표에 `bridge_to_phase1` 보조·연결 지표로 보고한다.
- H2-3: UNDEFINED(`z = 0`)는 제외하고 제외 개수를 공개한다. macro-F1 차이와 balanced accuracy 차이(같은 index), confusion matrix·클래스별 표본 수.
- H2-1 보조 지표(MAE 차이 = base − new, 괴리 축소 AUC)는 점값만 낸다. 블록 600·3,600초 민감도는 H2-1·H2-2 주 셀에만 계산한다.

행 위계와 판정 열
- `analysis_role` ∈ {`confirmatory`, `robustness`, `secondary`, `exploratory`}. `variation_tags`는 세부 역할을 코드에서 고정한 순서로 `|`로 연결한다:
  `robustness_protocol`, `secondary_horizon`, `robustness_model`, `robustness_featureset`, `robustness_method`, `heterogeneity_gap_region`,
  `sensitivity_block`. 주 셀은 `primary_confirmatory_legacy`·`primary_confirmatory`·`hierarchical_confirmatory`, H2-3은 맨 앞에
  `secondary_descriptive`, raw path IC는 맨 앞에 `bridge_to_phase1`, hybrid 신호는 `exploratory_signal`(예약).
- 큰 분류: 1. 정확한 주 셀 → `confirmatory`, 2. exploratory tag → `exploratory`, 3. secondary tag (`secondary_horizon`,
  `heterogeneity_gap_region`, `bridge_to_phase1`, `secondary_descriptive`) → `secondary`, 4. 나머지 → `robustness`.
  예: fixed-origin이면서 h30 → `secondary`, `robustness_protocol|secondary_horizon`.
- 주 확증 셀은 정확히 세 개다.

| 가설 | Protocol | h | 모델 | 방식·타깃 | 비교 | 표본 | 추론 | eligible |
|---|---|---|---|---|---|---|---|---|
| H1 | fixed | 10 | LightGBM | 분해 `delta_gap` | M10−M00 | 전체 | 기존 30분+날짜 | True |
| H2-1 | expanding | 10 | LightGBM | 직접 `c_total` | M10−M00 | 전체 | stationary 1,800 | True |
| H2-2 | expanding | 10 | LightGBM | 분해 `c_nav`/`c_etf` contrast | M10−M00 | 전체 | stationary 1,800 | H2-1 통과 시 True |

- H2-2 주 셀은 자기 결과가 나빠도 `analysis_role = "confirmatory"`, `variation_tags = "hierarchical_confirmatory"`를 유지한다. H2-3은 항상 `secondary`.
- `gate_hypothesis`·`gate_passed`: H2-2 행만 (`"H2-1"`, H2-1 주 셀 통과 여부), 나머지는 결측.
- `confirmatory_eligible`: H1·H2-1 주 셀 True, H2-2 주 셀 = `gate_passed`, 나머지 False.
- `decision_pass`: eligible인 확증 행만 True/False (H1은 30분 블록·날짜 두 구간의 하한이 모두 0 초과, H2는 stationary 1,800초 구간의 하한이 0 초과).
  gate가 닫힌 H2-2와 비확증 행은 NA.
- 결과는 부호나 신뢰구간으로 거르지 않는다.

bootstrap 기록
- H2 행: `n_boot_requested`·`n_boot_valid`·`n_boot_dropped`. 유효 replicate가 요청 수의 99% 미만이면 실패한다.
- H1 legacy 행: 30분 블록 기준 `n_boot_valid`·`n_boot_dropped`와 날짜 기준 `n_boot_valid_day`·`n_boot_dropped_day`를 구분해 기록한다.
  Phase 1 재현이므로 99% 규칙으로 실패시키지 않고 개수만 보고한다 (`qi_increment`와 같은 함수·seed 0·`N_BOOT`로 유한한 replicate 수를 센다).
- stationary bootstrap index cache는 한 평가 실행 안에서 재사용하고, 실행 끝에 entry 수·예상 메모리를 로그에 남긴 뒤 비운다.

빈 선택적 z 구간
- `|z|≥1`, `|z|≥2` 구간은 보조·이질성 분석이다. 비어 있으면 실행 오류가 아니라 not estimable 행
  (`estimable=False`, `estimate`·`lower`·`upper`·`lower_day`·`upper_day` NA, `n_rows=0`, `not_estimable_reason="no_rows"`,
  `confirmatory_eligible=False`, `decision_pass=NA`)으로 기록하고 파이프라인은 계속한다.
- 모든 구간이 있으면 `qi_increment`를 그대로 쓴다. 빈 선택 구간이 있는 h만 `run_research_models.SUBSETS`를 남은 구간만 담은 새 dict로
  잠시 교체해 `qi_increment`를 부르고 finally에서 원래 객체(identity)로 복원한다. 전체 구간은 제거할 수 없고, 중첩·병렬 실행은 거부하며,
  표본 수는 동결된 `taskb_sec.block_sums`의 predicate로 센다. 계산 가능한 행은 `qi_increment` 출력 그대로이고, 개발 panel에서 원래
  `qi_increment` 행과 1e-12 이하로 같음을 테스트로 고정한다. Phase 1 파일은 수정하지 않는다.
- 전체 구간이 비거나 M00/M10/M01/M11·필수 target이 빠지면 오류로 중단한다 (필수 입력 누락과 실제로 표본이 없는 하위 구간을 구분).

daily_effects
- 결과 행마다 가설별 주 effect(H1·H2-1: `pooled_within_day_rank_ic` 차이, H2-2: signed contrast, H2-3: macro-F1·balanced accuracy 차이)를
  날짜별로 계산해 날짜순으로 고정된 JSON(`{"YYYYMMDD": 값}`)으로 저장하고, 양수인 날짜 수(`n_days_positive`)를 함께 기록한다.

열 사전 (column dictionary, 주 결과표 `primary`)
- `inference_method`: `legacy_30m_and_date` (H1: 30분 블록 구간과 날짜 구간이 한 행에 함께 들어감) 또는 `stationary` (H2).
- `mean_block_seconds`: H2 stationary bootstrap의 평균 블록 길이 600·1,800·3,600초. 해당 없는 행(H1)은 NA.
- `lower`, `upper`: H1은 30분 블록 bootstrap 95% 구간, H2는 해당 행의 stationary-bootstrap 95% 구간.
- `lower_day`, `upper_day`: H1은 날짜 bootstrap 95% 구간. 적용되지 않는 행(H2)은 NA.
- `estimate`: 행의 주 effect (`metric` 열이 정의를 적는다: `pooled_within_day_rank_ic_diff`, `signed_path_ic_contrast`,
  `macro_f1_diff`, `balanced_accuracy_diff`).
- `n_rows`: 해당 분석에 실제 사용된 행 수 (H2-2·H2-3은 `z = 0` 제외 후). not-estimable 행은 0.
- `estimable`: 계산 가능 여부. `not_estimable_reason`: 계산 불가 사유 (`no_rows`), 계산 가능한 행은 NA.
- `n_boot_requested`·`n_boot_valid`·`n_boot_dropped`: H1은 30분 블록 기준, H2는 해당 stationary bootstrap. `n_boot_valid_day`·
  `n_boot_dropped_day`: H1 날짜 기준, 그 밖은 NA. not-estimable 행의 valid·dropped는 NA.
- `n_days`, `n_days_positive`, `daily_effects`: 효과를 계산한 날짜 수, 양수인 날짜 수, 날짜순 JSON.
- `analysis_role`, `variation_tags`, `confirmatory_eligible`, `gate_hypothesis`, `gate_passed`, `decision_pass`: 위 행 위계와 판정 열 규칙.

## 8. 강건성 및 탐색 분석

다음은 주 성공판정을 바꾸지 않는다.

- h30
- `M11 − M01`
- Ridge
- fixed-origin
- 초기 괴리 `|z| >= 1`, `|z| >= 2`
- spread 또는 tick으로 정규화한 괴리 해소량
- 3분류 성능
- 직접 모델과 분해 모델의 일관성 오차

고정 1bp 해소 임계값은 주 분석에서 사용하지 않는다.

## 9. 실무 보조분석: 거래 후 가격충격과 realized spread

### 9.1 관측 단위와 시점 정렬

- ETF의 각 시장 체결을 개별 관측치로 사용한다.
- `f_side=2`는 매수 주도, `f_side=1`은 매도 주도이다.
- 체결방향을 `q=+1` 매수 주도, `q=-1` 매도 주도로 변환한다. 원자료의 `f_side`는 문자열이므로 입구에서 한 번만 정규화한다
  (`frame["f_side"].astype("string").str.strip().map({"1": -1, "2": 1})`). 매핑되지 않는 값은 결측 처리하지 않고 값과 개수를 출력한 뒤 실패한다.
- 체결 직전의 유효한 best bid·ask로 midpoint `M_t`를 계산한다.
- 신호는 체결 전에 끝난 마지막 1초 구간에서만 가져온다: `signal_time = f_time.ceil("s") - 1초`
  (09:05:02.100000 체결 → 09:05:02 신호, 09:05:02.000000 체결 → 09:05:01 신호). (t−1, t] 구간이 완전히 끝난 신호만 쓴다.
- 같은 초의 체결을 하나로 합치지 않는다.
- 동일가중과 거래량가중 결과를 모두 보고한다.
- 연속매매가 아니거나 quote가 잠김·교차·결측인 체결은 사전 규칙에 따라 제외하고 개수를 공개한다.

### 9.2 표준 미시구조 지표

체결가격을 `P_t`, 미래 midpoint를 `M_(t+h)`라 할 때 bp 단위로 다음을 계산한다.

\[
EffectiveHalfSpread=q\frac{P_t-M_t}{M_t}\times10^4
\]

\[
PriceImpact_h=q\frac{M_{t+h}-M_t}{M_t}\times10^4
\]

\[
RealizedHalfSpread_h=q\frac{P_t-M_{t+h}}{M_t}\times10^4
\]

`EffectiveHalfSpread = PriceImpact + RealizedHalfSpread` 항등식을 허용오차 내에서 검사한다.

### 9.3 예측 신호

- 주 신호: 동결된 ETF 수익률 예측 `r_etf_hat`
- 주 비교: M10과 M00
- 탐색 신호: `r_nav_hat + delta_direct_hat` hybrid

Hybrid는 직접 ETF 예측보다 우선하지 않으며, 9월 결과를 보고 주 신호로 승격하지 않는다.

### 9.4 평가 방식

- 예측 신호 decile별 미래 ETF 수익률, price impact, realized spread
- 신호 강도에 따른 coverage–markout 곡선
- 동일가중·거래량가중 결과
- h10 주 결과, h30 보조
- QI 포함·제외 신호의 차이와 paired dependent-data interval

70·80·90% 중 하나를 보편적 성공 임계값으로 정하지 않는다. 재고비용, queue, 주문 취소, 수수료가 없으므로 최적 quote-skew 폭이나 최적 거래 임계값도 추정하지 않는다.

## 10. 실행 게이트

### Gate A: 개발기간 구현

1. 타깃·경로 라벨 구현
2. expanding-origin 및 fixed-origin runner 구현
3. standard spread 지표와 시점 정렬 구현
4. 개발 OOF에서 전체 표 생성
5. 단위·통합테스트 통과

이 단계에서는 평가기간 데이터 경로 접근을 금지한다.

### Gate B: 동결

1. feature 목록·순서와 파라미터 저장
2. bootstrap 방법과 seed 저장
3. 코드·환경·입력 메타데이터 기록
4. SHA-256 manifest 생성
5. clean commit·push

### Gate C: 개봉 전 검사

- `dirty=false`
- 현재 commit과 manifest 일치
- 전체 테스트 통과
- 평가기간 접근 플래그가 명시적으로 설정됨
- 평가 runner가 파라미터 override를 허용하지 않음
- 최초 출력 디렉터리가 비어 있음

### Gate D: 평가 실행

1. 최초 접근 시각·commit·명령·입력 해시 기록
2. expanding-origin 예측 생성
3. 초 단위 예측과 체결 단위 평가파일 저장
4. 즉시 SHA-256 기록
5. 최초 실행 marker 생성
6. 이후의 표와 보고서는 저장된 예측에서 생성

### Gate E: 결과 동결

- 사전 정의한 표를 결과 방향과 무관하게 모두 생성
- 날짜별 결과와 표본 수 공개
- 오류·재실행 여부 기록
- manifest 재검증
- 결과 commit·push

### Phase 1 동결 경계

Phase 1 freeze manifest에 포함된 모든 파일은 Phase 2에서 immutable이다. Phase 2는 `phase2_*` 모듈을 통해 기존 함수를 호출하거나 감싸며,
manifest 대상 파일의 수정이 필요하면 구현을 중단하고 별도 설계 변경을 요청한다.

### 경로 기록 규칙

- 앞으로 커밋하는 코드·설정·문서에는 절대경로를 쓰지 않고 `${REPO_ROOT}`, `${QU_PROCESSED_DIR}`, `${QU_RAW_DIR}`를 쓴다.
- 새 manifest에는 실제 절대경로 대신 환경변수 이름과 상대경로를 기록한다.
- gitignore 대상 로컬 로그에는 실행에 필요한 절대경로가 남아도 된다.
- 이미 동결된 Phase 1 증거파일은 경로 정리만을 위해 수정하지 않고, Git history도 다시 쓰지 않는다.

## 11. 오류 처리

| 상황 | 처리 |
|---|---|
| 평가기간 접근 전 코드 오류 | 수정 후 다시 동결 |
| 접근했으나 결과 열람 전 실행 실패 | 접근기록을 남기고 새 run ID로 재실행 |
| 결과 열람 후 명백한 구현 오류 | 최초 결과 보존, 오류·영향·수정근거 기록, corrected run 생성 |
| 성능 부진 또는 예상과 다른 부호 | 수정 사유가 아니며 그대로 보고 |
| 특정 날짜 성능 부진 | 사전 정의한 데이터 오류가 아니면 제외 금지 |
| 입력 손상·결측 | 임의 제외하지 않고 데이터 감사 후 처리 |
| 모델·feature·threshold 변경 필요 | 9월에서 재확증하지 않고 다음 외부기간에서 평가 |
| 개봉 후 새 아이디어 | exploratory로 분리 |

최초 결과와 corrected result를 덮어쓰거나 삭제하지 않는다.

## 12. 필수 테스트

- `C = C_ETF + C_NAV`
- 직접·분해 타깃의 단위 및 부호
- `z=0` 처리 (UNDEFINED)
- 모든 feature와 clipping 경계가 평가일 이전 자료로만 계산됨
- 접근 단계별 날짜 가드 (prequential: 학습 `< d`, 점수 `== d`, `> d` 금지; fixed: 학습 개발 14일만), 원자료 ZIP member 포함
- 주 IC가 `pooled_within_day_rank_ic`이며 Phase 1 함수와 같은 값
- 체결 신호 시각이 `ceil(f_time) − 1초`
- `f_side` 미매핑 값에서 실패
- stationary bootstrap의 restart 확률·주변분포·연속확률, 같은 index의 paired 재표본
- expanding-origin의 최대 학습일 `< 평가일`
- M00/M10 사이 QI 외 feature·행·타깃 동일
- M01/M11 사이 QI 외 feature·행·타깃 동일
- 체결 신호가 체결시각보다 앞섬
- 체결 직전 quote를 사용함
- spread 분해 항등식
- h초 후 midpoint가 장 마감을 넘지 않음
- 최초 결과를 덮어쓰지 않음
- manifest 해시 검증

## 13. 산출물

커밋 가능한 요약 산출물:

- `evaluation-spec.md`
- `freeze-manifest.json`
- `primary-results.csv`
- `path-attribution.csv`
- `closure-classification.csv`
- `spread-impact-results.csv`
- `daily-results.csv`
- `test-access-log.md`

큰 중간 산출물은 gitignore 대상 디렉터리에 두고 해시만 manifest에 기록한다.

- 일별 모델
- 초 단위 예측
- 체결 단위 지표
- bootstrap 원본
- 실행 로그

## 14. 완료 및 주장 기준

Phase 2 완료는 효과의 존재가 아니라 다음 절차의 완료로 정의한다.

- 사전 정의된 expanding-origin 평가가 실행됨
- 모든 결과표가 방향과 무관하게 생성됨
- 최초 접근과 오류 기록이 완전함
- 테스트 결과를 이용한 재튜닝이 없음
- manifest 검증이 통과함

가능한 주장 수준:

- H1 통과: 이후 기간에도 QI의 증분 예측력이 확인됨
- H2-1 통과: QI가 괴리 해소량의 OOS 순위예측을 개선함
- H2-2 통과: 그 증분정보가 ETF보다 NAV 경로에 더 집중됨
- 실무 보조분석 양호: QI 신호가 이후 price impact 또는 realized spread를 구분할 가능성이 있음

9월 결과만으로 실제 LP 수익성, 실행가능 차익거래, 최적 quote-skew 정책을 주장하지 않는다.

## 15. 방법론 근거

- Tashman (2000), *Out-of-sample tests of forecasting accuracy*: fixed/rolling origin과 재추정 설계
- Politis and Romano (1994), *The Stationary Bootstrap*: 의존 시계열의 bootstrap 추론
- Politis and White (2004), *Automatic Block-Length Selection for the Dependent Bootstrap*: block 길이 선택
- Diebold and Mariano (1995), *Comparing Predictive Accuracy*: forecast loss 비교
- White (2000), *A Reality Check for Data Snooping*: 반복적 후보 탐색과 사후선택 위험
- Huang and Stoll (1997), *Components of the Bid-Ask Spread*: spread·정보효과 분해
- Cont, Kukanov, and Stoikov (2014), *The Price Impact of Order Book Events*: OFI와 단기 가격충격
- Gould and Bonart (2016), *Queue Imbalance as a One-Tick-Ahead Price Predictor*: QI와 단기 가격방향
