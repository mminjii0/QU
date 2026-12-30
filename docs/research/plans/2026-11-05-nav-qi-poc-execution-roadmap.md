# NAV-QI 연구 PoC 실행 로드맵

> **상태 (2026-11-05): Phase 1 완료, 일부 전제 superseded.** 아래 본문은 작성 당시 그대로 두었다.
> - "B′·직접학습·group ablation 결과를 재현하는 코드와 산출물은 현재 브랜치에서 확인되지 않음" 은 사실이 아니었다. 코드는 브랜치에 있었고
>   결과 CSV 만 Git 제외 대상 `analysis/` 에 있었다. 저장소 경로도 서버 `연구실 서버의 작업 폴더` 다.
> - Phase 1 은 고정 C1 로 실행했고 12개 후보 탐색은 보류했다 (`NOTES.md` 'Phase 1 연속형 모델').
> - Phase 2~4 는 아직 계획 단계다.

## 확인된 코드베이스

- 저장소: `${REPO_ROOT}`
- 현재 브랜치: `stage1-baselines`
- 현재 상태: 추적 파일 기준 clean, `origin/stage1-baselines`보다 10커밋 앞섬
- 기존 구성: 9월 전처리, 날짜 분할, G0-G3 feature, 선형·LightGBM 기준선, RQ1/RQ2 이벤트 평가, 테스트 23개 안팎

## 중요한 증거 상태

`NOTES.md`에는 2026-10-28 이전에 9/21-9/30 자료를 FV 선택과 선행·후행 분석에 사용했다고 기록돼 있다. 따라서 이 기간은 완전한 미개봉 테스트가 아니다.

- 9월 9/21-9/30: 제한적 내부 표본외 검증
- 10월 연속 거래일: 최초의 깨끗한 외부 확증기간
- 대화에서 보고된 B′·직접학습·group ablation 결과를 재현하는 코드와 산출물은 현재 브랜치에서 확인되지 않음

새 연구를 실행하기 전에 보고된 수치와 실제 코드·산출물의 대응을 먼저 복구해야 한다.

## 하위 프로젝트

### Phase 1. 증거 감사와 연속형 예측 코어

목표: 기존 코드를 보존하면서 데이터 접근을 강제하고, RQ1/RQ2의 연속형 세 출력 `delta_gap`, `r_etf`, `r_nav`를 개발 14일에서 nested anchored walk-forward로 재현한다.

완료 조건:

- 테스트 접근 기록과 결과 provenance가 문서화됨
- 개발 단계에서 9월 테스트 날짜를 읽으면 즉시 실패함
- 시간정렬·PDF 구성·라벨 감사가 통과함
- direct gap, ETF leg, NAV leg OOF 예측이 생성됨
- h10 기준으로 하이퍼파라미터가 선택되고 h30에 재사용됨
- 코드·설정·개발 결과 manifest가 고정됨

### Phase 2. 학술 benchmark와 RQ3

목표: ECM/VECM, Ridge/Elastic Net, LightGBM을 같은 OOF 프로토콜에서 비교하고 구성종목 정보의 그룹별·종목집합별 증분효과를 검증한다.

핵심 산출물:

- pooled intraday ECM과 공적분 조건부 VECM 결과
- QI·OFI·체결 block add/drop ablation
- 삼성전자·SK하이닉스, 누적 80%, 나머지, 전체 비교
- Holm 보정, placebo, leave-one-day-out
- Hasbrouck/Gonzalo-Granger는 식별 가능한 날만 보조 분석

### Phase 3. Quote-skew replay

목표: 시장 전체 체결 tape와 당시 L2 상태를 이용해 실제 LP 체결이 아닌 보수적 체결기회 replay를 만든다.

핵심 산출물:

- ETF 체결별 직전 호가·예측값 as-of 결합
- 24개 사전 지정 quote-skew 정책
- spread capture와 post-fill drift 분해
- 70-90% 체결기회 범위의 markout frontier
- 무신호·시점/방향 무작위 placebo

### Phase 4. 제한적 9월 평가와 10월 외부검증

목표: 동결된 파이프라인으로 9월을 제한적 내부 표본외 자료로 점수화하고, 10월을 최초의 깨끗한 외부검증으로 평가한다.

순서:

1. Phase 1-3 코드·설정 hash 고정
2. 9월 9/21-9/30 제한적 점수화 및 오염 이력 명시
3. 9월 전체로 고정 모델 학습
4. 10월 고정 모델 평가
5. expanding walk-forward 보조 평가
6. paired block bootstrap, 날짜별 부호, leave-one-day-out 보고

## 실행 순서 원칙

- 각 Phase는 별도 구현계획과 검토 체크포인트를 갖는다.
- Phase 1이 재현되지 않으면 Phase 2-4로 진행하지 않는다.
- 현재 `features.py`, `run_baselines.py`는 과거 결과 재현용으로 보존하고 새 연속형 연구는 별도 모듈에 구현한다.
- 테스트나 외부검증 결과를 본 뒤 같은 기간에서 설정을 수정하지 않는다.
- 실패 결과도 산출물과 manifest에 남긴다.

