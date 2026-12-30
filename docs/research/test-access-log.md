# Evaluation-period access log

## 2026-10-28 and earlier

- Dates accessed: 2026-09-21 through 2026-09-30.
- Recorded purpose: fair-value correlation comparison, lead-lag analysis, and anomaly-day selection.
- Consequence: this interval is not a pristine confirmatory holdout.
- Scores not computed on this interval: frozen B-prime delta-IC, model 3, RQ3, and the new continuous hybrid model.

## Preprocessing (all dates)

- `preprocess.py` and `preprocess_futures.py` convert all 20 September days, including 9/21-9/30, into `processed/`.
  This is mechanical conversion; no statistic from those days was inspected in that step.

## 2026-11-04 (data-description questions)

- Operator: analysis session on the lab server, answering data-structure questions.
- Files read for 9/21-9/30: the daily PDF master JSON (`KODEX 반도체/master/*.json`) only.
- Facts seen: number of PDF items (22 on every day) and the implied cash weight (0.01-0.32%, larger on 9/29-9/30).
- Not read: quotes, fills, NAV, gap, labels, or any model output for 9/21-9/30.

## 2026-11-05 Phase 1 (development OOF)

- 이번 Phase 1 실행에서는 9/21~9/30 데이터를 읽지 않았다. 다만 해당 기간은 이전 FV 분석 및 PDF 확인 이력이 있으므로
  완전한 pristine test는 아니며 limited internal OOS로 취급한다.
- 근거: 모든 학습·채점은 `dataset.load_days(stage="development")` 를 거치며, 평가 기간 날짜는 PermissionError 로 막힌다
  (`research_protocol.py`, `tests/test_research_protocol.py`). `QU_ALLOW_SEPTEMBER_EVAL` 은 설정하지 않았다.

## Forward protocol

- September 9/21-9/30 is described as limited internal out-of-sample evidence.
- October consecutive trading days are reserved as the first clean external confirmation.
- Every future access must append date, operator, script, Git commit, configuration hash, files read, and outputs written.

## 2026-12-18 접근 이력 점검 (기록 기반 점검)

- 목적: "9/21~9/30 에서 모델 점수를 낸 적이 있는가"를 이 로그와 서버 기록으로 확인.
- 이 PC 확인: 이 로그와 `NOTES.md`·코드에서 9/21~9/30 사용 이력은 (1) 10/28 이전 FV 비교·선행후행·이상일 선정(20일 전체), (2) 전처리 변환, (3) 11/04 PDF 마스터 JSON 읽기뿐. 11/05 이후 모든 학습·채점은 `stage="development"`.
- 서버(`서버 작업 폴더`, `integration` 브랜치) 확인: `analysis/phase2` 에는 `dev_runs`(dev-trial-1·2)·`logs`·`parity` 뿐이고 `TEST_OPENED.json`, `phase2-*` 태그, `docs/research/artifacts/phase2` 가 없다. 접근 로그(`access-*.jsonl`)의 날짜는 20260911~20260918 뿐. `analysis/phase2` 안에서 9/21~9/30 날짜 문자열이 나온 파일은 `dev_runs/dev-trial-2/freeze-manifest.candidate.json` 하나이며 설정 항목 `test_start`·`test_end` 만 해당(데이터 읽은 흔적 아님). 확인한 셸 `history` 에 `QU_ALLOW_SEPTEMBER_EVAL` 사용 명령 없음(점검 명령 자체 제외).
- 오늘 이 PC 에서 장 시작 직후 5분 확인용 전처리를 개발 14일만 다시 처리(코드에 날짜 ≤ 20260918 가드). 평가 구간은 읽지 않았다.
- 결론: **기록상** 9/21~9/30 에서 모델 점수를 낸 적은 없다. 한계: 로그를 남기지 않은 임의 작업과 다른 셸 세션의 history 는 확인할 수 없다.
