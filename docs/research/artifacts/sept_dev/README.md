# 9월 개발 14일 결과 요약 산출물 (추적용 사본)

`analysis/` 는 용량·데이터 라이선스 때문에 Git 에서 제외돼 있어, 다른 컴퓨터의 clone 에는 결과 CSV 가 없다.
보고한 수치의 근거를 저장소 안에서 확인할 수 있도록, 원자료가 들어 있지 않은 **요약 지표 파일만** 여기에 복사했다.
초 단위 예측(`analysis/*_f{0..5}_sec.parquet`)과 원자료는 서버 `연구실 서버의 작업 폴더` 에만 있다.

| 파일 | 내용 | 만든 코드 | 예측 생성 커밋 |
|---|---|---|---|
| `b3_sec_scores.csv`, `b3_sec_bootstrap.csv`, `b3_sec_days.csv` | 과제 B′ 묶음별 점수, 짝지은 부트스트랩, 날짜별·leave-one-day-out (RQ2 주 결과, H1) | `run_baselines.py --out b3` → `taskb_sec.py --runs b3` | `4d54bbd` (선형 입력 자르기 반영) |
| `m3_candidates.csv`, `m3_bootstrap.csv`, `m3_choice.json` | ③ 후보 10개 비교와 선택 | `run_baselines.py --direct --out m3` → `model3_eval.py --runs m3` | `d6858f9` |
| `rq1_table_groups.csv`, `rq1_table_folds.csv` | RQ1 fold 별·평소 날/구성 변경일 오차 감소율 | `rq1_table.py` | `37d3c6e` |
| `rq3_groups.csv`, `rq3_stocks.csv`, `rq3_stock_summary.json` | RQ3 그룹 drop-column·permutation, 종목 permutation | `rq3.py` → `rq3.py --eval --runs rq3` | `1d6c4a3` |

## 검증 (2026-11-05)

- HEAD `2fa3917` 의 채점 코드로 저장된 초 단위 예측을 다시 채점해 위 파일과 비교했다. 모든 파일이 일치했다.
  - 최대 차이는 0이고, RQ1 은 2.8e-16(부동소수점)이다.
  - `rq3_stocks.csv` 는 CSV 저장 때 종목코드 앞의 0 이 빠진 것(000660 → 660)만 다르다. 읽을 때 `dtype={"대상": str}` 를 쓴다.
- 모델 학습(초 단위 예측 생성) 자체는 다시 돌리지 않았다. 예측 생성 커밋 이후 `run_baselines.py`·`features.py` 의 변경은
  `--direct`·G4 feature 추가뿐이며, 기존 묶음(G0~G3)의 분해 예측 경로는 바뀌지 않았다.
- 원본과의 동일성은 `SHA256SUMS` 로 확인한다 (`sha256sum -c SHA256SUMS`). 다시 채점하는 검증은 `python verify_artifacts.py`.
