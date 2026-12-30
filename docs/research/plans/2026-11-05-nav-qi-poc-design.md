# 구성종목 주문흐름을 이용한 ETF NAV·괴리 예측 PoC 설계

> **상태 (2026-11-05): Phase 2 이후의 기준 설계로 유지, 일부 갱신 필요.** 아래 본문은 작성 당시 그대로 두었다.
> - 7.2절 하이퍼파라미터 탐색 (12개 후보) 은 Phase 1 에서 보류했다. Phase 1 주 분석은 고정 C1 (기존 B′ 설정) 이다.
> - 4절 로그수익률 정의와 달리 Phase 1 주 분석은 기존 B′ 와 같은 단순수익률을 썼다.
> - 6절 feature 그룹 이름 (G0, G1, G2-Q, G2-O, G2-T) 은 코드에서 HIST·ETF·COFI·CQI·CTRADE 블록으로 구현됐다 (`research_features.py`).

- 작성일: 2026-11-05
- 상태: 검토용 설계안
- 대상: KODEX 반도체 ETF와 당일 PDF에 포함된 전체 주식 구성종목

## 1. 연구 목적

이 연구는 구성종목의 호가 불균형(QI), 주문흐름 불균형(OFI), 체결 흐름이 ETF의 단기 NAV와 괴리 조정에 증분 예측력을 제공하는지 검증한다. 학술적 목표를 우선하되, 예측값을 ETF 호가 중심 조정에 사용할 수 있는지도 보조 PoC로 평가한다.

핵심 연구질문은 다음과 같다.

1. 구성종목 QI가 10초·30초 후 NAV의 예측 공정가치를 개선하는가?
2. QI가 ETF-NAV 괴리의 수렴을 더 잘 예측하는가? 수렴 시 실현된 조정 경로는 ETF-led인가 NAV-led인가?
3. QI·OFI·체결 중 어떤 정보와 어떤 구성종목 집합이 안정적인 증분 예측력을 제공하는가?
4. QI 기반 ETF 수익률 예측으로 호가 중심을 조정하면 같은 체결기회에서 역선택 markout이 개선되는가?

이 연구에서 ETF-led와 NAV-led는 인과적 원인이 아니라 관측된 가격조정 경로를 뜻한다.

## 2. 데이터와 연구 범위

### 2.1 9월 데이터

- 기간: 2026년 9월 20거래일
- 개발기간: 9/1-9/18, 14거래일
- 기존 미개봉 테스트: 9/21-9/30, 6거래일
- 종목: ETF 1개와 9월 중 한 번이라도 편입된 구성종목 37개
- 호가: 이벤트 발생 시점별 10단계 전체 호가 스냅샷
- 체결: 시장 전체 체결, 거래소 시각·가격·수량·매수/매도 주도 방향 포함
- 표본 격자: 09:05:00-15:20:00의 매 1초
- 장 시작 직후 5분과 종가 동시호가 제외
- 학습은 2초 stride, 평가는 모든 1초를 사용하는 기존 설정을 유지

9/11에 PDF 주식 구성종목 수가 35개에서 21개로 변한다. 모든 NAV와 구성종목 집계는 당일 PDF 구성 및 비중을 사용하고, 결과는 리밸런싱 전후로도 보고한다.

### 2.2 10월 외부검증

- 최소 연속 10거래일, 가능하면 20거래일
- 확보된 연속 구간 전체를 사용하며 성과에 따라 날짜를 선택하지 않는다.
- 주 결과는 9월 전체로 한 번 학습한 고정 모델이다.
- 전일까지 자료를 추가하는 expanding walk-forward는 보조 결과로 둔다.

고정 모델과 expanding 모델을 분리해 학습자료 증가 효과와 기간·장세 이전성을 구분한다.

## 3. 시점 정렬과 표본 구조

시각 t의 입력에는 t까지 관측된 정보만 사용한다.

- QI·스프레드·괴리: t 직전 또는 t의 최신 호가 상태
- OFI·체결: (t-1초, t]의 이벤트 집계
- t+h 가격: t+h 직전의 최신 호가를 as-of 방식으로 결합
- 해당 초에 호가 이벤트가 없으면 직전 상태를 유지
- 목표가 장 마감을 넘는 마지막 h초는 제외

과제별 표본 시계는 분리한다.

1. 연속형 예측: 1초 고정 격자
2. 괴리 닫힘 이벤트: 괴리 episode당 최초 진입 시점 하나
3. 호가 정책: 매초 판단하고 다음 1초 동안 하나의 가상 호가 상태를 유지

10초·30초 라벨이 겹치므로 초 단위 관측치를 독립 표본으로 해석하지 않는다. 추론에는 시간 블록과 날짜 단위 재표집을 사용한다.

## 4. 연구 라벨

ETF와 NAV의 로그가격을 다음처럼 정의한다.

\[
p^E_t=\log(\mathrm{ETF\ mid}_t),\qquad
p^N_t=\log(\mathrm{mid\ NAV}_t)
\]

ETF-NAV 괴리는 bp 단위로 정의한다.

\[
g_t=10^4(p^E_t-p^N_t)
\]

10초·30초 수익률과 괴리 변화는 다음과 같다.

\[
r^E_{t,h}=10^4(p^E_{t+h}-p^E_t)
\]

\[
r^N_{t,h}=10^4(p^N_{t+h}-p^N_t)
\]

\[
\Delta g_{t,h}=r^E_{t,h}-r^N_{t,h}
\]

현재 괴리 방향을 \(s_t=\operatorname{sign}(g_t)\)라 하면 수렴 점수와 두 가격의 기여는 다음과 같다.

\[
C_{t,h}=-s_t\Delta g_{t,h}
\]

\[
C^E_{t,h}=-s_t r^E_{t,h},\qquad
C^N_{t,h}=s_t r^N_{t,h}
\]

\[
C_{t,h}=C^E_{t,h}+C^N_{t,h}
\]

연속형 \(C, C^E, C^N\)을 주 분석으로 삼는다. 닫힘/비닫힘 및 ETF-led/NAV-led 하드 분류는 임계값에 민감하므로 보조 분석으로 둔다.

## 5. 예측모델

### 5.1 하이브리드 구조

세 출력을 병렬로 예측한다.

1. 직접 괴리모델: \(\widehat{\Delta g}_{t,h}\)
2. ETF 경로모델: \(\hat r^E_{t,h}\)
3. NAV 경로모델: \(\hat r^N_{t,h}\)

직접 괴리모델은 기존 개발자료에서 분해형보다 성능이 좋았으므로 RQ2의 주 모델로 유지한다. ETF·NAV 경로모델은 조정 경로 해석과 호가 정책에 사용한다.

모델 간 일관성은 다음 값으로 측정한다.

\[
\epsilon_{\mathrm{consistency}}
=\widehat{\Delta g}-(\hat r^E-\hat r^N)
\]

1차 PoC에서는 세 예측을 사후 보정하지 않고 원예측과 일관성 오차를 함께 보고한다.

### 5.2 모델군

- 경제학 benchmark: intraday ECM 및 조건이 충족되는 구간의 VECM
- 선형 예측 benchmark: 표준화한 ridge 또는 Elastic Net
- 주 비선형 모델: LightGBM C1 Base
- Lee et al. 계열 딥러닝 모델: 구현 작동 여부를 확인하는 benchmark
- 새로운 attention/multi-task 딥러닝 모델: 10월 외부검증에서도 신호가 재현된 뒤 확장 여부를 결정

이번 PoC의 기여는 새로운 신경망 자체가 아니라 구성종목 정보의 증분 예측력, ETF/NAV 조정 경로, 외부검증 및 호가 응용에 둔다.

### 5.3 ECM/VECM과 price-discovery benchmark

ETF와 NAV 중 어느 가격이 괴리에 반응하는지 설명하기 위해 다음 intraday error-correction regression을 사용한다.

\[
r^E_{t,h}=\alpha_E g_t+\Gamma_E Z_t+\beta_E X^{QI}_t+\epsilon^E_t
\]

\[
r^N_{t,h}=\alpha_N g_t+\Gamma_N Z_t+\beta_N X^{QI}_t+\epsilon^N_t
\]

\(Z_t\)는 ETF·NAV 수익률 및 괴리의 사전 지정 lag, 시간대와 시장상태를 포함한다. \(\alpha_E\)와 \(\alpha_N\)은 각 가격의 오차수정 속도를, \(\beta_E\)와 \(\beta_N\)은 QI의 추가 설명력을 나타낸다.

연속된 거래일을 단순 연결해 overnight 단절을 VECM의 한 과정으로 취급하지 않는다. 주 benchmark는 일중 수익률과 lagged gap을 이용한 pooled ECM이며 날짜·시간대 효과를 포함한다. 고전적 VECM, Hasbrouck information share, Gonzalo-Granger component share는 다음 조건을 충족하는 경우의 보조 분석이다.

- ETF mid와 mid NAV가 해당 분석창에서 공적분 관계를 보임
- 일중 연속매매 구간만 사용
- lag와 공적분 rank는 개발자료에서 사전 결정한 규칙으로 선택
- 식별 조건을 충족하지 못한 날짜는 값을 강제로 만들지 않고 not identified로 보고

ECM/VECM은 경제적 해석을, LightGBM은 비선형 표본외 예측을 담당한다.

## 6. Feature 그룹과 RQ3

| 그룹 | 내용 |
|---|---|
| G0 | 괴리 수준·lag·변화·시간대 |
| G1 | ETF 스프레드·depth·QI·OFI·체결 |
| G2-Q | 구성종목 QI와 QI 기반 micro NAV |
| G2-O | 구성종목 OFI |
| G2-T | 구성종목 체결 흐름 |
| G3 | 선물; 보조 분석만 |

RQ3의 사전 지정 비교는 다음 다섯 개다.

1. 전체 구성종목 정보 대 구성종목 정보 없음
2. full 대 QI 블록 제외
3. full 대 OFI 블록 제외
4. full 대 체결 블록 제외
5. 삼성전자·SK하이닉스만 대 나머지 구성종목 대 전체

각 블록은 약한 기준모형에 추가하는 방식과 full 모델에서 제거하는 방식을 모두 확인한다. QI와 micro NAV처럼 대체 가능한 정보는 묶어서 제거한다.

종목 집합은 다음처럼 정의한다.

- T1: 삼성전자·SK하이닉스
- T2: 삼성전자·SK하이닉스를 포함한 전체 누적 주식 비중이 80%에 도달할 때까지 추가되는 종목 중 두 종목을 제외한 집합
- T3: 나머지 종목
- All: 당일 PDF의 전체 주식 구성종목

T2와 T3는 당일 PDF에 따라 다시 계산한다. 37개 개별 종목의 단순 중요도 순위는 주 결과로 사용하지 않는다.

RQ3 보조 분석으로 종목-시각 계층 패널모형을 사용해 공통 QI·OFI·체결 효과와 종목별 축소 추정치를 구한다. grouped SHAP은 설명용으로만 사용한다.

Placebo는 구성종목 QI를 다른 종목에 무작위 배정하거나 날짜 안에서 시간 블록을 이동해 실제 종목-시각 대응에만 효과가 존재하는지 확인한다.

## 7. 하이퍼파라미터 선택

### 7.1 기존 9월 테스트

기존 사전등록 H1에는 이미 동결한 코드·feature·하이퍼파라미터를 그대로 사용한다. 아래의 새 탐색공간으로 기존 H1을 다시 튜닝하지 않는다.

### 7.2 새 10월 PoC용 LightGBM

하이퍼파라미터 선택은 day-based nested anchored walk-forward로 수행한다.

1. 바깥 fold는 날짜별 표본외 성능을 측정한다.
2. 각 바깥 fold의 학습기간 안에서 마지막 1-2일을 inner validation으로 사용한다.
3. 하이퍼파라미터는 inner validation에서만 선택한다.
4. 선택한 설정으로 바깥 validation day를 한 번 예측한다.
5. 바깥 fold 예측을 결합해 개발 성능과 안정성을 평가한다.
6. 최종 설정을 동결한 뒤 10월 외부검증에서는 재튜닝하지 않는다.

탐색 알고리즘 자체보다 테스트 격리가 중요하다. 이번 PoC에서는 재현성과 연구자 자유도를 제한하기 위해 다음 12개 사전 지정 LightGBM 후보를 inner validation에서 비교한다.

| 복잡도 | num_leaves | min_data_in_leaf | lambda_l2 |
|---|---:|---:|---:|
| 보수적 | 7 | 2,000 | 10 |
| 중간 | 15 | 1,000 | 1 |
| 유연 | 31 | 500 | 1 |

각 복잡도에 다음을 교차한다.

- learning rate: 0.03, 0.05
- feature fraction: 0.8, 1.0
- bagging fraction: 0.8 고정
- 최대 tree 수: 2,000
- early stopping: 100 rounds
- random seed 고정

선택 기준은 다음과 같다.

- 직접 괴리모델: 개발 fold의 평균 h10 Spearman IC 최대
- NAV 모델: 개발 fold의 h10 MAE 최소
- ETF 경로모델: 개발 fold의 h10 MAE 최소
- h30 모델: h10에서 선택한 설정을 재사용

성능 차이가 불확실하면 더 작은 num_leaves와 더 큰 min_data_in_leaf를 가진 모델을 선택한다.

구체적으로 최고 평균 성능과 one-standard-error 범위 안에 있는 후보 중 가장 단순한 모델을 선택한다. 12개 후보의 개별 validation 결과와 최종 선택 이유를 연구 로그에 남긴다.

Ridge는 표준화 후 \(\alpha\in\{0.01,0.1,1,10,100,1000\}\)만 같은 inner validation에서 비교한다. Elastic Net을 사용할 경우 혼합비와 규제강도의 유한한 탐색공간을 분석 전에 추가로 고정하며, Ridge와 Elastic Net 중 하나만 주 선형 benchmark로 선택한다.

입력 절단은 각 fold 학습자료의 0.1%·99.9% 분위수로 계산해 validation/test에 적용한다. 이 규칙은 새 PoC에서 사전 고정된 데이터 처리 규칙이다.

## 8. RQ1 평가

RQ1은 현재 NAV의 회계적 정확도가 아니라 10초·30초 후 NAV의 예측 공정가치를 평가한다.

비교군은 다음과 같다.

- 현재 mid NAV 유지
- 체결가 기반 NAV
- QI 기반 micro NAV
- KOSCOM iNAV
- QI·OFI·체결 예측모델

주 지표는 h10 MAE(bp), 보조 지표는 h30 MAE, RMSE, IC다. QI를 포함한 모델과 QI를 제외한 동일 모델의 paired loss 차이를 보고한다.

## 9. 괴리 episode와 first-passage

보조 이벤트 과제는 매초 표본을 반복 생성하지 않고 episode 단위로 구성한다.

- 진입: 평활 괴리가 처음 \(|z|\ge1\)에 도달
- 복귀: \(|z|\le0.5\)
- 최대 관찰시간: 30초
- episode 종료 전에는 새 episode를 생성하지 않음
- 민감도: 진입 1.5, 복귀 0.25
- \(|z|\ge2\)는 표본 부족으로 주 분석에서 제외

결과는 정상 범위 우선 도달, 괴리 확대 경계 우선 도달, 30초 timeout으로 구분한다. 정상 범위에 진입한 episode는 \(C^E\)와 \(C^N\)으로 ETF-led, NAV-led, 공동 이동, 상충 이동을 기술한다.

## 10. 호가 기울이기 PoC

### 10.1 정책

매초 h10 ETF 경로예측 \(\hat r^E_{10}\)을 사용해 호가 중심을 이동한다.

\[
d_t=\operatorname{clip}(\lambda\hat r^E_{10},-c_t,c_t)
\]

- 새 중심: 현재 ETF mid + \(d_t\)
- bid-ask 폭: 기준 호가와 동일
- 가격: 실제 호가 단위에 맞춰 반올림
- 시장가가 되거나 bid와 ask가 교차하는 호가는 금지

모델을 먼저 동결한 뒤 다음 24개 정책 후보를 9월에서 비교한다.

- 예측 반영률 \(\lambda\): 0.25, 0.5, 1.0
- 중심 이동 상한: 1틱, 스프레드의 0.5배
- 갱신 기준: 기존 예측 중심과 1틱, 2틱 차이
- 최대 유지시간: 1초, 5초

### 10.2 체결기회 proxy

- 매수 주도 체결(f_side=2): 가상 ask와 비교
- 매도 주도 체결(f_side=1): 가상 bid와 비교
- 실제 체결가격이 가상 호가를 통과한 경우만 체결기회로 인정
- 실제로 관측되지 않은 추가 체결은 생성하지 않음
- 실제 체결이 하나의 유효한 가상 호가에만 대응하도록 상태형 replay 사용

주문 단위 대기열이 없으므로 실제 LP 체결률이나 실현 P&L로 해석하지 않는다.

### 10.3 Markout

공격적 체결 방향을 \(a=+1\) for buy-initiated, \(a=-1\) for sell-initiated로 두면 maker signed markout은 다음과 같다.

\[
M_h=a(P_{\mathrm{fill}}-M_{t+h})
\]

이를 spread capture와 post-fill drift로 분리한다.

\[
M_h=
a(P_{\mathrm{fill}}-M_t)
+a(M_t-M_{t+h})
\]

QI 신호의 직접 효과는 post-fill drift 개선으로 보고, 전체 경제효과는 maker markout으로 보고한다.

### 10.4 정책 평가

24개 고정 정책으로 markout-체결기회 frontier를 만든다. frontier 자체가 주 결과이며 특정 유지율 하나를 절대 성공기준으로 삼지 않는다. 개발자료에서 정책별 체결기회 유지율과 markout을 계산하고, 유지율 70%, 80%, 90%에서 frontier를 보간하는 규칙을 동결한다. 외부검증에서는 정책이나 보간 규칙을 다시 선택하지 않는다. 테스트 frontier가 특정 유지율을 포함하지 않으면 그 점은 추정 불가로 보고하며 외삽하지 않는다.

체결기회 유지율 70%, 80%, 90%에서 QI 정책을 동일한 유지율을 갖도록 보정한 무신호·랜덤 정책과 비교한다. 랜덤 정책은 QI 정책과 같은 호가 이동량 분포와 갱신 빈도를 유지하되 신호의 시점·방향만 무작위화한다.

- 주 결과: 70-90% 체결기회 범위에서 QI 정책의 markout-체결기회 frontier가 비교 정책보다 우위인지 여부
- 보조 결과: h30 markout, 독성 체결 비율, spread capture, quote churn
- 80% 유지율: 대표 운영점
- 70%와 90% 유지율: frontier의 일관성을 보여주는 해석점

실제 LP inventory, queue position, 수수료 차감 P&L, Sharpe 개선은 주장하지 않는다.

## 11. 검증 순서

### 11.1 테스트 전 감사

- 코드·설정·feature 목록과 데이터 manifest 고정
- as-of 결합과 시각 누수 점검
- 10초·30초 라벨 검산
- 체결 방향 검증
- 9/11 전후 NAV를 PDF와 대조
- fold별 입력 절단 검증
- 기존 개발 결과 재실행
- 시각 정렬·라벨·fold 분리를 중심으로 한 독립 코드 검토 완료

### 11.2 기존 9월 가설 확증

- Primary: LightGBM h10에서 G0+G1+G2와 G0+G1의 \(\Delta IC\)
- 추론: 30분 블록과 날짜 paired bootstrap
- 성공: 두 95% 구간이 모두 0 초과
- h30, 선형, 직접/분해 비교: secondary
- 결과를 본 뒤 수정하거나 재학습하지 않음

### 11.3 새 PoC 개발과 10월 검증

9월 테스트를 기록한 뒤 9월 전체로 새 경로모델과 호가 정책을 개발·동결한다. 10월에는 고정 모델을 primary로 한 번 평가한다. expanding walk-forward는 secondary다.

## 12. 통계추론과 다중비교

- 모든 모델 비교는 같은 시점 또는 같은 체결기회의 paired 차이를 사용한다.
- 초 단위 의존성을 반영해 30분 블록 bootstrap을 사용한다.
- 날짜 단위 bootstrap, 일별 부호, leave-one-day-out을 병기한다.
- 새 10월 PoC의 주 추론은 paired loss 차이와 stationary/block bootstrap 신뢰구간으로 한다.
- Diebold-Mariano 또는 Giacomini-White predictive-ability test는 보조 검정으로 사용한다.
- 기존 사전등록 H1은 단일 primary로 판정한다.
- RQ3의 다섯 사전 지정 비교에서 확증적 유의성을 주장할 경우 Holm 보정을 사용한다.
- 개발자료에서 많은 모델·정책을 탐색한 결과 중 최선만 보고해야 하는 경우 White Reality Check 또는 Hansen SPA를 강건성 분석으로 사용한다.
- 나머지 종목별·임계값별 분석은 exploratory로 명시한다.

## 13. 실패·중단·제외 규칙

- 성능이 나쁜 날짜나 리밸런싱 날짜를 사후 제외하지 않는다.
- 파일 누락, PDF 구성 불일치, 장시간 데이터 단절 등 데이터 품질 문제는 모델 결과를 보기 전에 판정한다.
- 연속매매가 아닌 구간은 사전 규칙으로 제외하거나 상태 feature로 처리한다.
- 테스트 실패 후 같은 테스트에서 하이퍼파라미터·임계값을 수정하지 않는다.
- 실패 결과도 효과크기와 신뢰구간을 포함해 보고한다.

## 14. 주장 수준

- 9월 개발에서만 관측: 탐색적 증거
- 9월 미개봉 테스트에서 재현: 내부 표본외 증거
- 10월 고정 모델에서 재현: 외부 기간 재현
- markout 개선: LP 호가 의사결정 가능성
- 실제 LP 수익성: 미검증

## 15. 최종 산출물

1. 데이터·시각정렬·라벨 감사표
2. 기존 H1 테스트 보고서
3. RQ1-RQ3 결과표와 일별 안정성
4. 리밸런싱 전후 결과
5. ETF/NAV 경로 및 consistency 분석
6. 정보 그룹 ablation과 계층 패널 분석
7. markout-체결기회 frontier
8. placebo·민감도·실패 결과
9. 재현 가능한 설정 및 연구 로그

## 16. 방법론적 기준문헌

- Ntakaris et al. (2018), day-based anchored forward cross-validation for LOB prediction
- Diebold and Mariano (1995), comparing predictive accuracy
- Giacomini and White (2006), conditional predictive ability
- Politis and Romano (1994), stationary bootstrap
- White (2000), Reality Check for data snooping
- Hansen (2005), superior predictive ability test
- Hasbrouck (1995), information share and price discovery
- Gonzalo and Granger (1995), common components and error correction
- Chu, Hsieh, and Tse (1999), price discovery across spot index, index futures, and SPDR

