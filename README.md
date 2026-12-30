# Incremental Predictive Power of Order Imbalance Information for the Resolution of Ultra-Short-Term ETF Price Deviations: Baseline and Deep Learning Models on the KODEX Semiconductor ETF

## 파일 구조

```
QU/
├── d1/                    현재 연구 (기준선, 입력 분리, 정의 민감도, 딥러닝)
├── tests/                 테스트
├── docs/
│   ├── research/
│   │   ├── artifacts/     결과 CSV·스크립트
│   │   ├── plans/         Phase 1·2 설계와 구현 계획
│   │   └── test-access-log.md   평가 구간 접근 기록
│   └── superpowers/       초기 연구 설계
├── archive/               보관용 이전 작업
├── NOTES.md               방법론·결정·실험 결과 기록
├── preprocess*.py         전처리
├── dataset.py, features.py, event_labels.py, metrics.py   분할·입력·이벤트 정의·지표
├── baselines.py, run_baselines.py, paper_model.py         모델과 실행
├── rq1~3, taskb*, pooled_eval.py ...                      이전 단계 분석·평가
├── phase2_*.py, run_phase2_*.py                           Phase 2 평가 설계
└── audit_*, verify_*, freeze_manifest.py ...              검증·동결
```
