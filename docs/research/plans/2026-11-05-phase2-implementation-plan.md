# Phase 2 OOS Evaluation and Market-Microstructure Analysis Implementation Plan

> **상태:** approved for implementation — pre-access freeze (2026-11-05). 이력: reviewed — revision required before implementation →
> revised (검토 1~9번 반영, `848c0c2`) → approved (Task 2 기대값 수정과 함께) → Phase 1 immutable boundary clarification (결과 정의 변경 없음)
> → H2 추론법 명확화 (`c050ff9`): H2 stationary bootstrap은 raw rows를 재표본한 뒤 replicate마다 날짜별 순위를 다시 계산하며, H1 legacy 경로는 변경하지 않음.
> → Task 6 평가표 정의 동결 (Task 6 "Frozen Task 6 definitions", 설계 7.3절): H2 표본 규칙, 행 위계·판정 열, bootstrap 기록, 빈 선택적 z 구간 not estimable, daily_effects.
> → Task 7 구현 명확화: 중앙 raw-ZIP I/O를 `phase2_raw_io.py`로 분리(접근 정책은 `phase2_access.py`), 거래소 시각 정렬·연속매매·`f_side`·호가 유효성·시계별 미래 호가 규칙 명시.
> → Task 8 구현 명확화: 신호 출처(expanding·LightGBM 주), 거래소 시각 신호 정렬, 격자 밖 체결 제외, breakpoint key·decile 경계, alignment_score, M10−M00 paired stationary 구간 통계량 명시.
> → Task 8 보완: 체결 분석 행 위계·tag 규칙, QI 구간을 초당 최대 한 번(Phase 1 r_etf 실제값, 체결 초만, 조건부 평균 차)으로 확정, Task 10 breakpoint 동결 순서 명시.
> → Task 9 보완: report-only는 환경변수 불필요(무결성 검사만), results 검증은 내용 검증기 전까지 실패, run-id 경로 제한. Task 10은 freeze candidate까지(tag·잠금 해제는 검토 후).
> → Task 9 구현 명확화: Task 9는 안전장치(manifest·gate·날짜 거부·append-only 파일 접근 로그·CLI)만, 파이프라인 본체는 Task 10 Step 0. test receipt에 source hash 추가. test runner CLI 3개 모드(first-open, report-only, correction).
> → Task 10 실행 최적화 (2026-11-08, 연구 설계 변경 없음): bootstrap 작업을 최대 34개 독립 프로세스로 병렬 실행(CPU·메모리 안전 한도로 제한, worker당 스레드 1개, 원자적 부분 파일, 하나라도 실패하면 결과표 없음). 통계량·seed·재표본 index·판정 규칙 불변.
> → Task 10 보완 (2026-11-09, 연구 설계 변경 없음): dev-trial-2 완주 후 FAILED.json 감사 기록, worker 메모리 기준 7 GiB, 민감도 작업은 대상 셀만, 얇은 `verify_phase2 --mode dev-results`, 시험 실행 산출물은 run 폴더에만·중앙 게시는 유효한 receipt가 있는 공식 `dev-freeze-v1`만.
> 설계: `docs/research/plans/2026-11-05-phase2-evaluation-design.md`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a gated, reproducible Phase 2 pipeline that performs expanding-origin OOS evaluation for ETF–NAV gap prediction and path attribution, then evaluates ETF trade-level price impact and realized spread without changing the frozen Phase 1 model specification.

**Architecture:** Reuse the Phase 1 feature, clipping, model, and legacy-bootstrap paths through a narrow adapter. Add independent modules for target attribution, origin scheduling, stationary-bootstrap inference, and trade-level spread decomposition. Development and freeze commands may read only 9/1–9/18; a separate guarded runner is the only code allowed to read 9/21–9/30.

**Tech Stack:** Python 3, pandas, NumPy, SciPy, scikit-learn, LightGBM 4.7.0, pytest, Git, SHA-256 manifests.

## Global Constraints

- Start from the clean pushed Phase 1 freeze commit `fe4c328` or a documented descendant containing only path sanitization and documentation changes.
- CPU only, `n_jobs=8`, seed `0`, LightGBM `4.7.0`.
- Reuse `baselines.LGBM_PARAMS` unchanged: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `colsample_bytree=0.5`, `subsample=0.8`, `subsample_freq=1` (row subsampling enabled), `min_child_samples=200`, `random_state=0`, `n_jobs=8`, `verbose=-1`. Record both the code's `LGBM_PARAMS` and the estimator's `get_params()` immediately before every fit.
- Do not add early stopping or run the 12-candidate search.
- Protocol by hypothesis (H1 pre-registration of 2026-10-31 is not modified): H1 primary = fixed-origin (train once on the 14 development days, no refit or online update during the 6 test days), H1 expanding-origin = operational robustness; H2-1/H2-2 primary = expanding-origin, H2 fixed-origin = robustness. H1 and H2 effect sizes are not compared directly.
- Primary IC for every hypothesis is `pooled_within_day_rank_ic` (rank within each date, concatenate, one correlation), computed by the Phase 1 functions (`taskb_sec.metrics_from`, `continuous_metrics.point_metrics(dates=...)`). Daily Spearman IC and its mean are secondary only.
- Closing direction uses the smoothed deviation `z` sign from Phase 1/B′ (same column and code path as `taskb_sec`); `z == 0` is `UNDEFINED` in cause labels.
- Evaluation-period access: stage `september_prequential_evaluation` allows, for each score date `d`, training reads of `date < d` and scoring of `date == d` only, forbids `date > d`, and logs each access as `train` or `score`. Fixed-origin trains on development days only and scores test days only. The same guard covers raw ZIP members (quotes and Fill) through one central file-access function; ZIP listing is logged as metadata access.
- Paths: committed code, config, and docs use `${REPO_ROOT}`, `${QU_PROCESSED_DIR}`, `${QU_RAW_DIR}`, never absolute paths; new manifests record environment-variable names and relative paths. Frozen Phase 1 evidence files are not edited for path cleanup.
- Development dates are 9/1–9/18. Evaluation dates are 9/21–9/30. No Phase 2 development command may read an evaluation-date file.
- h10 is primary and h30 is secondary.
- M00/M10 is the primary comparison; M01/M11 is robustness.
- Keep Phase 1 simple-return targets, 1-second grid, training stride, clipping, feature order, and evaluation-row rules unchanged.
- Existing H1 retains the paired 30-minute and date-bootstrap rule. New H2 uses paired stationary bootstrap with mean block length 1,800 seconds; 600 and 3,600 seconds are sensitivity values.
- Continuous closing contributions are primary. Three-class cause labels are secondary.
- Trade analysis uses actual ETF trade prices and prevailing pre-trade quotes. It does not claim LP fills, queue position, P&L, Sharpe, or an optimal quote-skew threshold.
- Every test-period run is immutable: never overwrite or delete the first run.
- Phase 1 freeze manifest에 포함된 모든 파일은 Phase 2에서 immutable이다. Phase 2는 `phase2_*` 모듈을 통해 기존 함수를 호출하거나 감싸며, manifest 대상 파일의 수정이 필요하면 구현을 중단하고 별도 설계 변경을 요청한다. (예: `research_protocol.py`, `dataset.py`, `research_models.py`, `research_features.py`, `run_research_models.py`, `baselines.py`, `taskb_sec.py`, `continuous_metrics.py` 와 그 테스트 — 전체 목록은 `analysis/phase1/freeze_manifest.json`.)

---

## Planned File Structure

Create the following focused modules at repository root, matching the repository's existing flat Python layout:

- `phase2_config.py`: immutable dates, horizons, feature-set names, model settings, schemas, and gate constants.
- `phase2_targets.py`: closing-contribution targets and cause labels.
- `phase2_origins.py`: expanding- and fixed-origin schedules and leakage checks.
- `phase2_forecast.py`: adapter over frozen Phase 1 feature/model code; emits one canonical prediction schema.
- `phase2_inference.py`: stationary bootstrap and paired confidence intervals.
- `phase2_scientific_eval.py`: H1/H2 tables from canonical predictions.
- `phase2_spreads.py`: as-of trade/quote alignment and standard spread decomposition.
- `phase2_trade_eval.py`: signal alignment, frozen development breakpoints, decile and coverage tables.
- `phase2_manifest.py`: environment, source, input, model, threshold, and output hashes.
- `run_phase2_dev.py`: development-only dry run and freeze-artifact builder.
- `run_phase2_test.py`: guarded one-shot evaluation runner.
- `verify_phase2.py`: independent verification of manifest and output invariants.

Add corresponding tests:

- `tests/test_phase2_config.py`
- `tests/test_phase2_targets.py`
- `tests/test_phase2_origins.py`
- `tests/test_phase2_forecast.py`
- `tests/test_phase2_inference.py`
- `tests/test_phase2_scientific_eval.py`
- `tests/test_phase2_spreads.py`
- `tests/test_phase2_trade_eval.py`
- `tests/test_phase2_manifest.py`
- `tests/test_phase2_gate.py`

Committed Phase 2 summaries live in `docs/research/artifacts/phase2/`. Large predictions, fitted models, trade-level rows, bootstrap draws, and logs live in gitignored `analysis/phase2/` and are linked by SHA-256.

---

### Task 1: Verify the Frozen Phase 1 Interfaces and Add the Phase 2 Contract

**Files:**
- Create: `phase2_config.py`
- Create: `tests/test_phase2_config.py`
- Create: `docs/research/plans/2026-11-05-phase2-evaluation-design.md`
- Inspect without changing: `baselines.py`, `research_models.py`, `run_baselines.py`, `taskb_sec.py`, `model3_eval.py`, `verify_artifacts.py`

**Interfaces:**
- Consumes: `baselines.LGBM_PARAMS`, existing Phase 1 feature-set definitions, Phase 1 prediction schema.
- Produces: `Phase2Config`, `FEATURE_SETS`, `PREDICTION_COLUMNS`, `assert_frozen_phase1_contract()`.

- [ ] **Step 1: Synchronize and verify the starting commit**

Run:

```bash
git fetch origin
git switch stage1-baselines
git pull --ff-only
git status --short
git log -1 --oneline
```

Expected: clean status and a commit at or after `fe4c328`. If the commit differs, record the descendant commit and confirm that Phase 1 manifest verification still prints `변경 없음` before continuing.

- [ ] **Step 2: Locate the exact frozen interfaces**

Run:

```bash
rg -n "LGBM_PARAMS|M00|M01|M10|M11|G0\+G1|G0\+G1\+G2|verified_retrain_full_oof|PREDICTION" \
  baselines.py research_models.py run_baselines.py taskb_sec.py model3_eval.py rq3.py tests docs/research
```

Expected: one authoritative LightGBM parameter dictionary, frozen feature groups, and the Phase 1 prediction/output code paths. Write their exact module and symbol names into comments beside the imports in `phase2_config.py`; do not duplicate feature lists.

- [ ] **Step 3: Write the failing configuration-contract test**

```python
from baselines import LGBM_PARAMS
from phase2_config import Phase2Config, assert_frozen_phase1_contract


def test_phase2_contract_matches_frozen_c1():
    cfg = Phase2Config()
    assert cfg.horizons == (10, 30)
    assert cfg.primary_horizon == 10
    assert cfg.n_jobs == 8
    assert cfg.seed == 0
    assert cfg.stationary_block_seconds == 1800
    assert cfg.stationary_sensitivity_seconds == (600, 3600)
    assert cfg.feature_sets == ("M00", "M10", "M01", "M11")
    assert cfg.primary_protocol == {"H1": "fixed", "H2-1": "expanding", "H2-2": "expanding"}
    assert LGBM_PARAMS["n_estimators"] == 300
    assert_frozen_phase1_contract()
```

- [ ] **Step 4: Run the test and verify failure**

Run: `pytest tests/test_phase2_config.py -v`

Expected: FAIL because `phase2_config` does not exist.

- [ ] **Step 5: Implement the immutable configuration**

```python
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

from baselines import LGBM_PARAMS


FEATURE_SETS = ("M00", "M10", "M01", "M11")
PREDICTION_COLUMNS = (
    "date", "timestamp", "origin", "protocol", "model_kind",
    "feature_set", "target", "horizon", "y_true", "y_pred",
    "z", "row_id",
)


@dataclass(frozen=True)
class Phase2Config:
    dev_start: date = date(2026, 9, 1)
    dev_end: date = date(2026, 9, 18)
    test_start: date = date(2026, 9, 21)
    test_end: date = date(2026, 9, 30)
    horizons: tuple[int, ...] = (10, 30)
    primary_horizon: int = 10
    feature_sets: tuple[str, ...] = FEATURE_SETS
    targets: tuple[str, ...] = ("delta_gap", "r_etf", "r_nav")
    seed: int = 0
    n_jobs: int = 8
    stationary_block_seconds: int = 1800
    stationary_sensitivity_seconds: tuple[int, ...] = (600, 3600)
    allow_test_env: str = "QU_ALLOW_SEPTEMBER_EVAL"
    primary_protocol: MappingProxyType = MappingProxyType({"H1": "fixed", "H2-1": "expanding", "H2-2": "expanding"})


FROZEN_LGBM_PARAMS = MappingProxyType(dict(LGBM_PARAMS))


def assert_frozen_phase1_contract() -> None:
    expected = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "colsample_bytree": 0.5,
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 200,
        "random_state": 0,
        "n_jobs": 8,
        "verbose": -1,
    }
    if dict(LGBM_PARAMS) != expected:
        raise AssertionError(f"frozen C1 mismatch: {dict(LGBM_PARAMS)}")
    for key, value in expected.items():
        if LGBM_PARAMS.get(key) != value:
            raise AssertionError(f"frozen C1 mismatch: {key}")
```

Use the repository's actual year constant if the stored September data use a different year; the resolved dates must match the PDF master and Phase 1 audit, and the resulting values must be committed rather than passed on the command line.

- [ ] **Step 6: Run configuration and existing tests**

Run:

```bash
pytest tests/test_phase2_config.py tests/test_config.py tests/test_baselines.py -v
```

Expected: PASS.

- [ ] **Step 7: Copy the approved design into the repository and commit**

The approved design is already at `docs/research/plans/2026-11-05-phase2-evaluation-design.md` (status `approved for implementation — pre-access freeze`); do not edit it in this task. Run:

```bash
git add phase2_config.py tests/test_phase2_config.py docs/research/plans/2026-11-05-phase2-evaluation-design.md
git commit -m "docs: freeze phase2 evaluation contract"
```

---

### Task 2: Implement Closing Contributions and Cause Labels

**Files:**
- Create: `phase2_targets.py`
- Create: `tests/test_phase2_targets.py`

**Interfaces:**
- Consumes: DataFrame columns `z` (Phase 1/B′ smoothed deviation, same column as `taskb_sec`), `r_etf`, `r_nav`.
- Produces: `add_closing_targets(frame) -> DataFrame` with `delta_gap`, `c_etf`, `c_nav`, `c_total`, `is_closing`, `cause`.

- [ ] **Step 1: Write failing algebra and label tests**

```python
import numpy as np
import pandas as pd

from phase2_targets import add_closing_targets


def test_closing_contributions_obey_identity_and_labels():
    frame = pd.DataFrame({
        "z": [5.0, -5.0, 4.0, 0.0],
        "r_etf": [2.0, -0.5, -1.0, 1.0],
        "r_nav": [0.5, -2.0, 1.0, 0.0],
    })
    out = add_closing_targets(frame)
    np.testing.assert_allclose(out["c_total"], out["c_etf"] + out["c_nav"])
    np.testing.assert_allclose(out["c_total"], [-1.5, 1.5, 2.0, 0.0])
    assert out["cause"].tolist() == ["NO_CLOSE", "NAV", "ETF", "UNDEFINED"]
    assert out["is_closing"].tolist() == [False, True, True, False]


def test_equal_positive_contributions_use_frozen_etf_tiebreak():
    frame = pd.DataFrame({"z": [4.0], "r_etf": [-1.0], "r_nav": [1.0]})   # C_ETF = C_NAV = 1
    out = add_closing_targets(frame)
    assert out.loc[0, "c_etf"] == out.loc[0, "c_nav"] == 1.0
    assert out.loc[0, "cause"] == "ETF"                                    # frozen rule: C_ETF >= C_NAV -> ETF


def test_closing_targets_do_not_mutate_input():
    frame = pd.DataFrame({"z": [1.0], "r_etf": [0.2], "r_nav": [0.1]})
    original = frame.copy(deep=True)
    add_closing_targets(frame)
    pd.testing.assert_frame_equal(frame, original)
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_targets.py -v`

Expected: FAIL because `phase2_targets` does not exist.

- [ ] **Step 3: Implement the target transformation**

```python
import numpy as np
import pandas as pd


def add_closing_targets(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"z", "r_etf", "r_nav"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing closing-target columns: {sorted(missing)}")
    out = frame.copy()
    sign = np.sign(out["z"].to_numpy(dtype=float))     # same sign as taskb_sec: s = -sign(z)
    out["delta_gap"] = out["r_etf"] - out["r_nav"]
    out["c_etf"] = -sign * out["r_etf"]
    out["c_nav"] = sign * out["r_nav"]
    out["c_total"] = out["c_etf"] + out["c_nav"]
    out["is_closing"] = out["c_total"] > 0
    cause = np.full(len(out), "NO_CLOSE", dtype=object)
    cause[sign == 0] = "UNDEFINED"
    closing = out["c_total"].to_numpy() > 0
    etf = out["c_etf"].to_numpy() >= out["c_nav"].to_numpy()
    cause[closing & etf & (sign != 0)] = "ETF"
    cause[closing & ~etf & (sign != 0)] = "NAV"
    out["cause"] = cause
    return out
```

- [ ] **Step 4: Run tests and commit**

Run: `pytest tests/test_phase2_targets.py -v`

Expected: PASS.

```bash
git add phase2_targets.py tests/test_phase2_targets.py
git commit -m "feat: add phase2 closing contribution targets"
```

---

### Task 3: Implement Expanding- and Fixed-Origin Schedules

**Files:**
- Create: `phase2_origins.py`
- Create: `tests/test_phase2_origins.py`

**Interfaces:**
- Consumes: ordered available trading dates and `Phase2Config`.
- Produces: `OriginSplit(protocol, score_date, train_dates)` and `build_origin_splits()`.

- [ ] **Step 1: Write failing leakage tests**

```python
from datetime import date

from phase2_origins import build_origin_splits


def test_expanding_origin_uses_only_prior_dates():
    dates = tuple(date(2026, 9, d) for d in (1, 2, 3, 21, 22))
    splits = build_origin_splits(dates, (date(2026, 9, 21), date(2026, 9, 22)), "expanding")
    assert splits[0].train_dates == dates[:3]
    assert splits[1].train_dates == dates[:4]
    assert all(max(s.train_dates) < s.score_date for s in splits)


def test_fixed_origin_never_adds_test_dates():
    dates = tuple(date(2026, 9, d) for d in (1, 2, 3, 21, 22))
    splits = build_origin_splits(dates, (date(2026, 9, 21), date(2026, 9, 22)), "fixed")
    assert splits[0].train_dates == splits[1].train_dates == dates[:3]
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_origins.py -v`

Expected: FAIL because `phase2_origins` does not exist.

- [ ] **Step 3: Implement deterministic schedules**

```python
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class OriginSplit:
    protocol: str
    score_date: date
    train_dates: tuple[date, ...]


def build_origin_splits(
    available_dates: tuple[date, ...],
    score_dates: tuple[date, ...],
    protocol: str,
) -> tuple[OriginSplit, ...]:
    if protocol not in {"expanding", "fixed"}:
        raise ValueError(f"unknown protocol: {protocol}")
    first_score = min(score_dates)
    fixed_train = tuple(d for d in available_dates if d < first_score)
    splits = []
    for score_date in score_dates:
        train_dates = fixed_train if protocol == "fixed" else tuple(
            d for d in available_dates if d < score_date
        )
        if not train_dates or max(train_dates) >= score_date:
            raise AssertionError("forecast-origin leakage")
        splits.append(OriginSplit(protocol, score_date, train_dates))
    return tuple(splits)
```

- [ ] **Step 3a: Add the per-date prequential access stage**

Create `phase2_access.py` (tests: `tests/test_phase2_access.py`), which imports and wraps the frozen `research_protocol`; do not edit `research_protocol.py` or `tests/test_research_protocol.py`. Implement stage `september_prequential_evaluation` and a function
`assert_prequential_access(score_date, dates, role)` where `role in {"train", "score"}`: `train` allows only `date < score_date`,
`score` allows only `date == score_date`, any `date > score_date` raises `PermissionError`, and every call appends
`{score_date, role, dates}` to the access log. Fixed-origin uses `assert_fixed_access(dates, role)`: `train` allows development dates only,
`score` allows test dates only. Both still require `QU_ALLOW_SEPTEMBER_EVAL=1` for any test date; a prequential origin `d` itself counts as a test date (so the 9/21 model needs the unlock even though it trains on development days only), while fixed-origin training on development days alone needs no unlock. Add tests for each rule.

The in-memory `ACCESS_LOG` is a test and development observer only: tests reset it explicitly, every allowed and rejected attempt is recorded, and the record is written before any file is opened. It is not the final evidence; see Task 9.

- [ ] **Step 4: Run tests and commit**

Run: `pytest tests/test_phase2_origins.py tests/test_phase2_access.py tests/test_research_protocol.py -v`

Expected: PASS.

```bash
git add phase2_origins.py tests/test_phase2_origins.py phase2_access.py tests/test_phase2_access.py
git commit -m "feat: add phase2 origin schedules and per-date access stage"
```

---

### Task 4: Build the Frozen Phase 1 Forecast Adapter

**Files:**
- Create: `phase2_forecast.py`
- Create: `tests/test_phase2_forecast.py`
- Do not modify `research_models.py`, `dataset.py`, or any other Phase 1 manifest file. Implement the needed connections in `phase2_forecast.py`, `phase2_access.py`, and, if needed, `phase2_data_access.py`. If the frozen code cannot be wrapped, stop and return to design review.

**Interfaces:**
- Consumes: Phase 1 processed daily frames, frozen feature groups, `OriginSplit`.
- Produces: `fit_predict_origin(...) -> DataFrame` with exactly `PREDICTION_COLUMNS` plus the realized `r_etf`, `r_nav`, and Phase 2 targets.

- [ ] **Step 1: Write a failing adapter contract test using synthetic data**

```python
import pandas as pd

from phase2_forecast import validate_prediction_frame


def test_prediction_frame_requires_unique_rows_and_frozen_schema():
    frame = pd.DataFrame({
        "date": ["2026-09-21"],
        "timestamp": ["09:05:00"],
        "origin": ["2026-09-21"],
        "protocol": ["expanding"],
        "model_kind": ["lightgbm"],
        "feature_set": ["M10"],
        "target": ["delta_gap"],
        "horizon": [10],
        "y_true": [0.2],
        "y_pred": [0.1],
        "z": [1.0],
        "row_id": ["2026-09-21T09:05:00"],
    })
    validate_prediction_frame(frame)
    duplicated = pd.concat([frame, frame], ignore_index=True)
    try:
        validate_prediction_frame(duplicated)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate prediction row accepted")
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_forecast.py -v`

Expected: FAIL because `phase2_forecast` does not exist.

- [ ] **Step 3: Implement schema validation before model integration**

```python
import pandas as pd

from phase2_config import PREDICTION_COLUMNS


def validate_prediction_frame(frame: pd.DataFrame) -> None:
    missing = set(PREDICTION_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"missing prediction columns: {sorted(missing)}")
    key = ["row_id", "protocol", "model_kind", "feature_set", "target", "horizon"]
    if frame.duplicated(key).any():
        raise ValueError("duplicate prediction rows")
    if frame[["y_true", "y_pred", "z"]].isna().any().any():
        raise ValueError("missing prediction values")
```

- [ ] **Step 4: Add a narrow adapter over the actual Phase 1 pure functions**

Implement this public signature in `phase2_forecast.py`:

```python
def fit_predict_origin(
    *,
    daily_frames: dict,
    split,
    feature_set: str,
    target: str,
    horizon: int,
    model_kind: str,
    stride: int = 2,
):
    """Fit on split.train_dates and score every eligible second of split.score_date."""
```

The implementation must call the same Phase 1 functions that produced the verified B-prime and model-3 predictions. It must not copy feature lists or clipping logic. Add assertions that:

```python
assert max(split.train_dates) < split.score_date
assert stride == 2
assert feature_set in {"M00", "M10", "M01", "M11"}
assert target in {"delta_gap", "r_etf", "r_nav"}
assert horizon in {10, 30}
assert model_kind in {"lightgbm", "ridge"}
```

For the overlapping Phase 1 development fold, require exact LightGBM equality and Ridge tolerance `1e-7 bp` against stored Phase 1 predictions.
Immediately before each fit, record the estimator's `get_params()` next to the code's `LGBM_PARAMS` in the run record.

- [ ] **Step 5: Add the stored-artifact parity test**

```python
def test_phase2_adapter_reproduces_phase1_fold0(phase1_fold0_fixture):
    old, new = phase1_fold0_fixture
    assert (old.lightgbm_pred.to_numpy() == new.lightgbm_pred.to_numpy()).all()
    assert abs(old.ridge_pred.to_numpy() - new.ridge_pred.to_numpy()).max() <= 1e-7
```

Build `phase1_fold0_fixture` in `tests/conftest.py` from the committed small parity fixture or from hashed Phase 1 artifact rows, not from September evaluation files.

- [ ] **Step 6: Run parity and regression tests**

Run:

```bash
pytest tests/test_phase2_forecast.py tests/test_baselines.py tests/test_features.py tests/test_dataset_split.py -v
```

Expected: PASS, with LightGBM maximum prediction difference `0` on the stored parity fixture.

- [ ] **Step 7: Commit**

```bash
git add phase2_forecast.py tests/test_phase2_forecast.py tests/conftest.py
git commit -m "feat: add frozen phase2 forecast adapter"
```


---

### Task 5: Implement Paired Stationary-Bootstrap Inference

**Files:**
- Create: `phase2_inference.py`
- Create: `tests/test_phase2_inference.py`

**Interfaces:**
- Consumes: date, timestamp, realized target, paired M00/M10 predictions.
- Produces: `paired_stationary_interval(...) -> BootstrapResult` and deterministic bootstrap indices.

- [ ] **Step 1: Write failing determinism and block tests**

```python
import numpy as np

from phase2_inference import stationary_indices


def test_stationary_indices_are_deterministic_and_in_range():
    a = stationary_indices(100, mean_block=10, rng=np.random.default_rng(0))
    b = stationary_indices(100, mean_block=10, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)
    assert len(a) == 100
    assert a.min() >= 0 and a.max() < 100


def test_stationary_indices_preserve_local_runs():
    idx = stationary_indices(1000, mean_block=100, rng=np.random.default_rng(0))
    continuation_rate = np.mean(idx[1:] == (idx[:-1] + 1) % 1000)
    assert continuation_rate > 0.95
```

Also test, on the batched implementation: restart rate close to `1/mean_block`, uniform marginal of indices (chi-square on many draws),
expected continuation rate `1 - 1/mean_block`, identical output for the same seed, and that a slow per-element reference
implementation gives matching distributions and interval estimates on a small sample (element-wise index equality is not required).

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_inference.py -v`

Expected: FAIL because `phase2_inference` does not exist.

- [ ] **Step 3: Implement a batched, vectorized Politis–Romano stationary index generator**

Do not use a per-element Python loop. Generate a whole batch of draws at once: restart flags `rng.random((n_boot, n)) < 1/mean_block`
(first position always a restart), uniform start indices at restarts, and positions as `start_of_current_run + offset` modulo `n`
computed with cumulative operations. Requirements: same seed gives the same result; restart probability `1/mean_block`; uniform index
marginal; expected continuation `1 - 1/mean_block`; draws processed in memory-bounded batches; indices for a given date, block length,
and seed are generated once and reused across all comparisons. Keep a slow reference implementation only in the tests.

- [ ] **Step 4: Add paired date-preserving resampling**

Implement:

```python
@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    n_boot: int
    seed: int
    mean_block: int


def paired_stationary_interval(
    frame,
    *,
    statistic,
    mean_block: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> BootstrapResult:
    """Resample paired rows within each date, concatenate dates, and recompute statistic."""
```

H2 stationary bootstrap은 각 날짜에서 raw aligned rows를 paired resampling한 뒤, 각 bootstrap 표본에서 `pooled_within_day_rank_ic`를 처음부터 다시 계산한다. 즉 날짜별 rank도 replicate마다 다시 계산한다. M00·M10·실제값에는 동일한 resampling index를 적용한다. H1 legacy bootstrap은 이 경로를 사용하지 않고 기존 `taskb_sec` 구현을 그대로 재현한다.

- [ ] **Step 5: Test a known positive paired effect**

```python
def test_paired_interval_detects_known_improvement():
    frame = make_autocorrelated_prediction_fixture(seed=7, n_days=6, n_per_day=600)
    result = paired_stationary_interval(
        frame,
        statistic=pooled_within_day_rank_ic_difference,
        mean_block=60,
        n_boot=500,
        seed=0,
    )
    assert result.estimate > 0
    assert result.lower > 0
```

Add these exact helpers to `tests/test_phase2_inference.py`:

```python
import pandas as pd


def make_autocorrelated_prediction_fixture(*, seed, n_days, n_per_day):
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(n_days):
        y = np.empty(n_per_day)
        y[0] = rng.normal()
        for i in range(1, n_per_day):
            y[i] = 0.8 * y[i - 1] + rng.normal(scale=0.6)
        for i in range(n_per_day):
            rows.append({
                "date": f"2026-09-{day + 1:02d}",
                "timestamp": i,
                "y_true": y[i],
                "pred_m00": y[i] + rng.normal(scale=1.0),
                "pred_m10": y[i] + rng.normal(scale=0.3),
            })
    return pd.DataFrame(rows)


def pooled_within_day_rank_ic_difference(frame):
    from continuous_metrics import point_metrics
    ic0 = point_metrics(frame["y_true"], frame["pred_m00"], dates=frame["date"])["ic"]
    ic1 = point_metrics(frame["y_true"], frame["pred_m10"], dates=frame["date"])["ic"]
    return float(ic1 - ic0)
```

- [ ] **Step 6: Run tests and commit**

Run: `pytest tests/test_phase2_inference.py -v`

Expected: PASS.

```bash
git add phase2_inference.py tests/test_phase2_inference.py
git commit -m "feat: add paired stationary bootstrap"
```

---

### Task 6: Build Scientific H1/H2 Evaluation Tables

**Files:**
- Create: `phase2_scientific_eval.py`
- Create: `tests/test_phase2_scientific_eval.py`

**Interfaces:**
- Consumes: canonical direct and decomposed predictions.
- Produces: `primary-results.csv`, `path-attribution.csv`, `closure-classification.csv`, `daily-results.csv`.

- [ ] **Step 1: Write failing tests for the exact H2 contrast**

```python
import pandas as pd

from phase2_scientific_eval import path_increment_contrast


def test_path_increment_contrast_is_nav_increment_minus_etf_increment():
    scores = pd.DataFrame({
        "target": ["r_nav", "r_nav", "r_etf", "r_etf"],
        "feature_set": ["M00", "M10", "M00", "M10"],
        "ic": [0.30, 0.34, 0.16, 0.162],
    })
    assert path_increment_contrast(scores) == (0.34 - 0.30) - (0.162 - 0.16)
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_scientific_eval.py -v`

Expected: FAIL because `phase2_scientific_eval` does not exist.

- [ ] **Step 3: Implement daily IC and path contrasts**

```python
def path_increment_contrast(scores):
    lookup = scores.set_index(["target", "feature_set"])["ic"]
    nav = lookup["r_nav", "M10"] - lookup["r_nav", "M00"]
    etf = lookup["r_etf", "M10"] - lookup["r_etf", "M00"]
    return float(nav - etf)
```

Add a frozen `ScientificTables` dataclass with four DataFrame fields named
`primary`, `path`, `classification`, and `daily`. Implement
`daily_spearman_table(predictions)`, `h1_legacy_table(predictions, seed=0,
n_boot=2000)`, `h2_continuous_table(predictions, block_seconds=1800, seed=0,
n_boot=2000)`, `cause_classification_table(predictions, block_seconds=1800,
seed=0, n_boot=2000)`, and `build_scientific_tables(predictions)`.

Primary scores use `pooled_within_day_rank_ic` from the Phase 1 functions. `daily_spearman_table` is secondary only: it must group by
date, protocol, model kind, feature set, target, and horizon and calculate `scipy.stats.spearmanr(y_true, y_pred).statistic`, and it
must never replace the primary IC. `h1_legacy_table` scores fixed-origin as the H1 primary row and expanding-origin as H1 robustness;
H2 tables score expanding-origin as primary and fixed-origin as robustness, with an `analysis_role` column on every row.
`h1_legacy_table` must invoke the exact Phase 1 legacy rescorer identified in
Task 1. `h2_continuous_table` and `cause_classification_table` must invoke
`paired_stationary_interval`. `build_scientific_tables` must return all four
tables without filtering on sign or confidence interval.

The H1 function must call the existing Phase 1 paired 30-minute/date bootstrap implementation. The H2 functions must call `paired_stationary_interval`.

- [ ] **Step 4: Add hierarchy fields instead of silently suppressing results**

Every result row must include:

```python
{
    "hypothesis": "H2-2",
    "confirmatory_eligible": bool(h2_1_lower > 0),
    "analysis_role": "confirmatory_if_H2-1_passes",
    "protocol": "expanding",
    "horizon": 10,
}
```

Always calculate and report H2-2; the field controls interpretation, not computation.

**Frozen Task 6 definitions (테스트 개봉 전 동결, 설계 7.3절과 같음):**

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

- [ ] **Step 5: Test output completeness**

Step 5의 synthetic effect fixture는 H2 stationary-bootstrap 단위테스트에만 사용한다. H1 legacy parity는 `qi_increment`의 전체 입력 계약을 만족하는 별도 integration fixture 또는 저장된 전체 B′ 개발 예측으로 검증한다. 빈 z 구간이나 누락된 M01/M11을 production rescorer에서 허용하지 않는다.

`build_scientific_tables`의 완전성 테스트는 전체 입력 계약을 만족하는 작은 fixture를 쓴다: 2개 이상 날짜, 날짜마다 |z| = 0.5·1.5·2.5 행, 양·음 방향 모두, 네 feature set, 분해·직접 두 방식. 결과는 H1·H2-1·H2-2·H2-3, h10·h30, expanding·fixed를 모두 포함하고 음의 효과도 걸러내지 않아야 한다. Task 6은 전체 prediction panel을 `qi_increment`에 넘겨 전체 legacy 결과를 만든 뒤 그중 H1 확증 행을 고른다 (H1 행만 만들려고 입력을 M00/M10으로 줄이지 않는다).

- [ ] **Step 6: Run tests and commit**

Run:

```bash
pytest tests/test_phase2_scientific_eval.py tests/test_metrics.py tests/test_pooled_eval.py -v
```

Expected: PASS.

```bash
git add phase2_scientific_eval.py tests/test_phase2_scientific_eval.py
git commit -m "feat: add phase2 scientific evaluation tables"
```

---

### Task 7: Implement Trade/Quote Alignment and Standard Spread Decomposition

**Files:**
- Create: `phase2_spreads.py`
- Create: `tests/test_phase2_spreads.py`
- Create: `phase2_raw_io.py` (구현 명확화: 중앙 guarded raw-ZIP I/O)
- Create: `tests/test_phase2_raw_io.py`
- Modify: `phase2_access.py`, `tests/test_phase2_access.py` (접근 정책: raw member·metadata 접근 검사와 기록)

**구현 명확화 (승인 상태 유지):**
- 책임 분리: `phase2_access.py`는 날짜·stage·role 검사와 접근 이벤트 기록만 맡는다. `phase2_raw_io.py`가 ZIP 목록 조회, member 날짜 파싱,
  guarded member 읽기, Fill·Quote schema 정규화, `f_side` 변환을 맡는다. `phase2_spreads.py`는 DataFrame을 받는 정렬·spread 계산 순수 함수이며
  ZIP을 직접 열지 않는다.
- 중앙 I/O: `list_raw_zip_members(zip_path, *, stage, role, score_date=None) -> tuple[str, ...]`(role은 `"metadata"`),
  `read_raw_zip_member(zip_path, member_name, *, stage, role, score_date=None) -> bytes`, `load_fill_frame(...)`, `load_quote_frame(...)`.
  읽기 순서는 반드시 1. ZIP/member 접근 시도 기록, 2. member 이름에서 날짜 파싱, 3. Phase 2 접근 검사, 4. 허용된 경우에만 ZIP을 열고 읽기,
  5. schema와 `f_side` 정규화. 날짜를 파싱할 수 없는 member는 거부한다. 테스트는 `tmp_path`의 합성 ZIP만 쓰고 실제 평가 ZIP은 읽지 않는다.
- 시각: 정렬·비교는 거래소 시각 `f_time`·`q_time`(`HHMMSSffffff` 문자열 + 날짜, 마이크로초)을 쓰고, 수신 시각 `timestamp`는 감사용으로만 남긴다.
- 연속매매: Phase 1 규칙대로 `board_id = G1`, `session_id = 40` 체결만 쓴다. `f_side`는 연속매매 체결에서만 엄격하게 변환한다
  (`"1" → −1`, `"2" → +1`, 그 밖의 값이 하나라도 있으면 값과 개수를 출력하고 실패). 비연속 체결은 `q = NA`로 두고 정렬 단계에서
  `non_continuous_trade`로 제외·집계한다. 변환 함수는 `phase2_raw_io`에 하나만 두고 `add_spread_components`도 같은 함수를 쓴다.
- 체결 직전 호가: G1 호가 중 `q_time < f_time`인 마지막 하나. 그 호가가 session 40이 아니거나 잠김·교차·0 이하이면 더 이전 호가를 찾지 않고
  그 체결을 제외한다.
- 미래 호가: `q_time ≥ f_time + h`인 첫 G1 호가. `f_time + h`가 15:20:00을 넘거나, 미래 호가가 없거나, 유효하지 않으면 그 시계만 NA로 두고
  체결 행은 남긴다. 미래 호가 시각 열은 시계별 `q_time_future_{h}`이다.
- 제외 사유표는 (시계, 사유)별 개수다. 시작 시각은 자르지 않는다 (09:05 이전 체결은 Task 8에서 신호 없음으로 제외·집계).

**Interfaces:**
- Consumes: raw ETF Fill rows and timestamped ETF best bid/ask states, read only through the central guarded raw-ZIP accessor
  (`${QU_RAW_DIR}`), which checks the date of every ZIP member before reading it and logs ZIP listing as metadata access.
- Produces: one row per ETF trade with pre-trade quote, `effective_half_spread_bp`, `price_impact_10_bp`, `realized_half_spread_10_bp`, and h30 counterparts.

- [ ] **Step 1: Write failing direction and identity tests**

```python
import numpy as np
import pandas as pd

from phase2_spreads import add_spread_components


def test_spread_components_use_actual_trade_and_future_mid():
    trades = pd.DataFrame({
        "trade_price": [101.0, 99.0],
        "mid_pre": [100.0, 100.0],
        "mid_10": [100.5, 99.5],
        "f_side": ["2", "1"],
    })
    out = add_spread_components(trades, horizon=10)
    np.testing.assert_allclose(
        out["effective_half_spread_bp"],
        out["price_impact_10_bp"] + out["realized_half_spread_10_bp"],
        atol=1e-12,
    )
    assert (out["effective_half_spread_bp"] > 0).all()
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_spreads.py -v`

Expected: FAIL because `phase2_spreads` does not exist.

- [ ] **Step 3: Implement standard spread formulas**

```python
import numpy as np


def add_spread_components(trades, *, horizon: int):
    if horizon not in {10, 30}:
        raise ValueError("horizon must be 10 or 30")
    out = trades.copy()
    side = out["f_side"].astype("string").str.strip()
    q = side.map({"1": -1, "2": 1})
    if q.isna().any():
        bad = side[q.isna()].value_counts(dropna=False).to_dict()
        raise ValueError(f"unknown f_side values: {bad}")
    q = q.to_numpy(dtype=float)
    denom = out["mid_pre"].to_numpy(dtype=float)
    trade = out["trade_price"].to_numpy(dtype=float)
    future = out[f"mid_{horizon}"].to_numpy(dtype=float)
    out["effective_half_spread_bp"] = q * (trade - denom) / denom * 1e4
    out[f"price_impact_{horizon}_bp"] = q * (future - denom) / denom * 1e4
    out[f"realized_half_spread_{horizon}_bp"] = q * (trade - future) / denom * 1e4
    return out
```

- [ ] **Step 4: Implement microsecond as-of alignment**

Add:

```python
def align_trades_to_quotes_and_future_mid(trades, quotes, *, horizons=(10, 30)):
    """Use the latest quote strictly before each f_time and first quote at/after f_time+h."""
```

Requirements:

- sort by exchange timestamps, not receive timestamps;
- use a strict pre-trade quote (`q_time < f_time`), never a quote generated after the trade;
- compute `mid_pre=(bid1+ask1)/2`;
- reject locked/crossed/nonpositive quotes;
- reject targets beyond 15:20:00;
- retain every eligible trade, including multiple trades in one second;
- add an exclusion-reason table with counts.

- [ ] **Step 5: Test same-microsecond ordering and horizon cutoff**

```python
def test_alignment_never_uses_same_time_or_future_quote():
    base = pd.Timestamp("2026-09-21 09:05:00")
    trades = pd.DataFrame({
        "f_time": [base + pd.Timedelta(microseconds=500)],
        "trade_price": [101.0],
        "fill_quantity": [10],
        "f_side": ["2"],
    })
    quotes = pd.DataFrame({
        "q_time": [
            base + pd.Timedelta(microseconds=400),
            base + pd.Timedelta(microseconds=500),
            base + pd.Timedelta(seconds=10, microseconds=500),
        ],
        "bid1": [99.0, 100.0, 100.0],
        "ask1": [101.0, 102.0, 102.0],
    })
    aligned = align_trades_to_quotes_and_future_mid(
        trades, quotes, horizons=(10,)
    )
    assert (aligned["q_time_pre"] < aligned["f_time"]).all()
    assert (aligned["q_time_future_10"] >= aligned["f_time"] + pd.Timedelta(seconds=10)).all()
```

- [ ] **Step 6: Run tests and commit**

Run: `pytest tests/test_phase2_spreads.py -v`

Expected: PASS.

```bash
git add phase2_spreads.py tests/test_phase2_spreads.py
git commit -m "feat: add trade-level spread decomposition"
```

---

### Task 8: Join Frozen Signals to Trades and Build Decile/Coverage Tables

**Files:**
- Create: `phase2_trade_eval.py`
- Create: `tests/test_phase2_trade_eval.py`

**구현 명확화 (승인 상태 유지):**
- 신호 출처: 주 표는 expanding-origin LightGBM의 `r_etf_hat`(target `r_etf` 예측), 비교는 M10과 M00. fixed-origin은
  `robustness_protocol`, Ridge는 `robustness_model`, h30은 `secondary_horizon`, hybrid `r_nav_hat + delta_direct_hat`(직접 `delta_gap` 예측)은
  `exploratory_signal`로 같은 표에 행을 추가한다.
- 행 위계: 체결 분석은 전부 논문의 확증 가설이 아니라 실무 보조분석이다. `analysis_role`은 주 `r_etf_hat` 분석이 `secondary`, hybrid가
  `exploratory`이고, 모든 체결 분석 행은 `confirmatory_eligible=False`, `decision_pass`·`gate_hypothesis`·`gate_passed`는 NA다.
  `variation_tags`(순서 고정): `trade_primary`(h10·주 신호·기본 가중; 실무 보조분석 안의 대표 결과이지 확증이 아님) 또는 `exploratory_signal`
  (hybrid)을 맨 앞에 두고, `robustness_protocol`, `secondary_horizon`(h30), `robustness_model`, `robustness_weighting`(거래량가중),
  `sensitivity_block`, `descriptive_frontier`(decile·coverage 전체표)를 붙인다.
- 시각: `signal_time = ceil(거래소 f_time) − 1초`. Phase 1 신호는 수신 시각 (t−1, t] 구간이고 수신은 거래소 시각보다 늦으므로 신호의 모든 사건은
  체결 전에 일어나고 수신됐다. 수신 시각으로 맞추면 미래 사건이 섞일 수 있어 쓰지 않는다.
- 신호 없음: `signal_time`이 그 날짜 신호 격자의 시작보다 이르면 `before_signal_grid`, 끝보다 늦으면 `after_signal_grid`로 제외하고
  (시계, 사유)별 개수를 낸다. 격자 안인데 신호가 없으면 `ValueError`로 멈춘다.
- breakpoint: Phase 1 개발 OOF(fixed_c1, 6 fold, 9/11~9/18)로 (model_kind, feature_set, horizon, signal_name)별 signed·absolute 10% 단위
  분위수를 만든다. decile은 `searchsorted(side="right")`로 고정해 breakpoint와 같은 값은 위 구간(D1~D10)으로, coverage는 `|신호| ≥` 절대값
  breakpoint인 체결을 고른다. 평가기간 분위수는 쓰지 않는다.
- 미래 mid 수익률 = `(mid_h − mid_pre) / mid_pre × 10⁴` bp(부호 없음). `alignment_score = −q · 신호`이고 coverage 행마다 유리(>0)·불리(<0)·0 측을
  따로 보고한다.
- QI 포함·제외 차이 구간 (설계 9.4절, 주 secondary 통계량, expanding·LightGBM·`r_etf_hat`·h10): 같은 신호 초에 체결이 여러 개여도 미래 수익률을
  여러 번 더하지 않는다. 신호 격자 초 t마다 하나인 `r_mid_t` = Phase 1 `r_etf` 실제값(canonical `y_true`, t → t+h)을 쓰고, 모델 m마다 체결이
  하나 이상 있는 신호 초만 `1(D10_{m,t})`·`1(D1_{m,t})`를 가진다(초당 최대 한 번). 통계량은 조건부 평균 차
  `[Σ1(D10)r / Σ1(D10) − Σ1(D1)r / Σ1(D1)]_M10 − [·]_M00`이며, 신호 격자의 모든 초(체결 없는 초·D1/D10이 아닌 초는 0)를 행으로 두고
  `phase2_inference.paired_stationary_interval`(평균 블록 1,800초, M00·M10 같은 index)로 구간을 낸다. 체결 수·거래량 가중은 spread/impact 표에만
  남긴다. 성공 임계값은 두지 않고 보고만 한다.

**Interfaces:**
- Consumes: canonical second-level predictions and aligned trade-level spread rows.
- Produces: frozen development breakpoints, decile tables, coverage–markout tables, equal- and volume-weighted summaries.

- [ ] **Step 1: Write failing no-lookahead signal-alignment test**

```python
import pandas as pd

from phase2_trade_eval import align_signals_to_trades


def test_trade_uses_last_completed_second_signal():
    base = pd.Timestamp("2026-09-21 09:05:00")
    trades = pd.DataFrame({
        "date": [base.date(), base.date()],
        "f_time": [base + pd.Timedelta(seconds=2, microseconds=100), base + pd.Timedelta(seconds=2)],
    })
    signals = pd.DataFrame({
        "date": [base.date(), base.date()],
        "timestamp": [base + pd.Timedelta(seconds=1), base + pd.Timedelta(seconds=2)],
        "y_pred": [0.25, 0.5],
    })
    out = align_signals_to_trades(trades, signals)
    assert (out["signal_time"] < out["f_time"]).all()
    # 09:05:02.000100 -> 09:05:02 signal; 09:05:02.000000 -> 09:05:01 signal
    assert out["signal_time"].tolist() == [base + pd.Timedelta(seconds=2), base + pd.Timedelta(seconds=1)]
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_trade_eval.py -v`

Expected: FAIL because `phase2_trade_eval` does not exist.

- [ ] **Step 3: Implement lagged signal alignment**

```python
def align_signals_to_trades(trades, signals):
    out = trades.copy()
    out["signal_time"] = out["f_time"].dt.ceil("s") - pd.Timedelta(seconds=1)   # last fully completed (t-1, t] interval
    key = ["date", "signal_time"]
    merged = out.merge(
        signals.rename(columns={"timestamp": "signal_time"}),
        on=key,
        how="left",
        validate="many_to_one",
    )
    if merged["y_pred"].isna().any():
        raise ValueError("missing pre-trade signal")
    return merged
```

- [ ] **Step 4: Freeze development breakpoints without using test values**

Implement:

```python
def fit_signal_breakpoints(dev_oof, *, quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    records = []
    keys = ["feature_set", "horizon", "signal_name"]
    for key, group in dev_oof.groupby(keys, sort=True):
        for breakpoint_type, series in (
            ("signed", group["y_pred"]),
            ("absolute", group["y_pred"].abs()),
        ):
            values = series.quantile(quantiles)
            for quantile, value in values.items():
                records.append({
                    "feature_set": key[0],
                    "horizon": int(key[1]),
                    "signal_name": key[2],
                    "breakpoint_type": breakpoint_type,
                    "quantile": float(quantile),
                    "value": float(value),
                })
    return records
```

Save the result to `docs/research/artifacts/phase2/signal-breakpoints.json` before evaluation access. Test-period deciles must use these frozen breakpoints rather than test-period quantiles.

- [ ] **Step 5: Implement standard summaries**

Add `spread_by_signal_decile(aligned, breakpoints, weight)` and
`coverage_markout_curve(aligned, breakpoints, weight)`. Both functions must
validate `weight in {"equal", "quantity"}`. For equal weighting use a vector
of ones; for quantity weighting use strictly positive `fill_quantity`.
Assign deciles with `breakpoint_type="signed"` and coverage cutoffs with
`breakpoint_type="absolute"`, using only frozen development breakpoints. Then aggregate the
weighted numerator and denominator explicitly:

```python
def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.nan
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))
```

The coverage curve must iterate over the nine frozen absolute-signal
breakpoints and report the selected-trade count, selected volume, fraction of
eligible trades, and weighted spread/impact/markout at every breakpoint. It
must not choose or label a best breakpoint.

Produce both `weight="equal"` and `weight="quantity"`. Include counts, volume, effective spread, price impact, realized spread, and future midpoint return for h10/h30 and M00/M10. The hybrid `r_nav_hat + delta_direct_hat` must have `analysis_role="exploratory"`.

For directional quote-skew summaries, define the liquidity-provider side as
`maker_side = -q`, where `q=+1` for buyer-initiated trades and `q=-1` for
seller-initiated trades. Define `alignment_score = maker_side * r_etf_hat`.
A positive alignment score means the hypothetical maker fill direction agrees
with the predicted ETF move; a negative score means adverse directional
alignment. Coverage rows select on frozen absolute-signal cutoffs and always
report favorable and adverse sides separately. This is a conditional market
trade analysis, not an assertion that the observed trade filled the studied LP.

- [ ] **Step 6: Test that test-period values cannot alter breakpoints**

```python
def test_breakpoints_depend_only_on_dev_oof(dev_signals, extreme_test_signals):
    before = fit_signal_breakpoints(dev_signals)
    _ = assign_signal_deciles(extreme_test_signals, before)
    after = fit_signal_breakpoints(dev_signals)
    assert before == after
```

- [ ] **Step 7: Run tests and commit**

Run: `pytest tests/test_phase2_trade_eval.py tests/test_phase2_spreads.py -v`

Expected: PASS.

```bash
git add phase2_trade_eval.py tests/test_phase2_trade_eval.py
git commit -m "feat: add phase2 trade signal evaluation"
```

---

### Task 9: Implement Immutable Manifests and Test-Opening Gates

**Files:**
- Create: `phase2_manifest.py`
- Create: `run_phase2_dev.py`
- Create: `run_phase2_test.py`
- Create: `verify_phase2.py`
- Create: `tests/test_phase2_manifest.py`
- Create: `tests/test_phase2_gate.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: config, source commit, environment, Phase 1 artifact hashes, dev breakpoints, outputs.
- Produces: `freeze-manifest.json`, immutable run directories, `TEST_OPENED.json`, verification report.

**구현 명확화 (승인 상태 유지):**

- 범위: Task 9는 안전장치만 구현한다. canonical hash·환경 기록·freeze manifest 생성/검증, test receipt 생성/검증, 개발 날짜 거부,
  one-shot gate, `TEST_OPENED.json` 원자적 생성, append-only 파일 접근 로그, CLI 인자 검사. 데이터 로드→학습→표→breakpoint 저장의
  파이프라인 본체는 Task 10 Step 0에서 dev dry run 전에 구현한다(동결 tag 전에 완성). Task 9의 runner는 파이프라인 함수 자리를 남긴다.
- 날짜 비교: `dataset` 날짜 문자열(`YYYYMMDD`)을 `date`로 바꿔 `cfg.dev_end`와 비교한다.
- test receipt: `count`, `commit`, `command`, 시작/종료 시각, pytest 버전에 더해 `failed`와 `source_hashes`(git이 추적하는 모든 `*.py`,
  tests 포함, 경로순 SHA-256)를 기록한다. gate 5번은 `failed == 0`이고 `source_hashes`가 현재 tree와 정확히 같을 때만 통과한다.
- `run_phase2_test.py` CLI는 세 모드만 허용하고, 날짜·feature·horizon·파라미터·경로 인자는 모두 거부한다.
  1. `--run-id X` (first-open): gate 1~7단계를 위 순서대로 모두 적용한다.
  2. `--run-id X --report-only`: `QU_ALLOW_SEPTEMBER_EVAL`을 요구하지 않는다(원자료 평가기간 접근 허용 장치이고, report-only는
     저장된 예측만 읽는다). gate 2~5단계(clean tree, freeze tag, 동결 hash, test receipt)에 더해 `TEST_OPENED.json`, 요청한 run
     directory, prediction·run-manifest hash가 모두 있고 일치할 때만 허용한다. 원자료 loader 호출과 모델 학습은 하지 않는다.
     첫 개봉·correction은 환경변수가 필요하다.
  3. `--correction-run-id Y --reason-file F [--freeze-tag T]`: gate 1~6단계는 tag `T`(기본값 `phase2-freeze`, annotated tag여야 함)
     기준으로 적용한다. 7단계는 반대로 `TEST_OPENED.json`이 이미 있어야 통과한다. reason file이 있어야 하고 `CORRECTION_<Y>.json`이
     없어야 한다. 원자료 로드 전에 reason file SHA-256을 담은 `analysis/phase2/CORRECTION_<Y>.json`을 원자적으로 만든다.
     `--freeze-tag`는 두 correction 인자와 함께일 때만 받는다.
- 파일 접근 로그: `phase2_access.set_access_sink(path)`를 켜면 모든 시도, 허용/거부 판정, metadata 기록을
  `analysis/phase2/logs/<run-id>/access.jsonl`에 한 줄씩 쓰고 flush+fsync한 뒤에야 판정하거나 반환한다. 이미 있는 로그 파일에는
  붙이지 않는다(새 run-id마다 새 파일). dev runner와 test runner 모두 사용한다. processed parquet loader(`phase2_forecast` 의
  `guarded_load_days`)도 판정 전에 시도를 기록하고, 개발 단계 판정도 기록한다.
- `TEST_OPENED.json`과 `CORRECTION_<Y>.json`은 임시 파일을 쓴 뒤 `os.link`로 만든다. 같은 이름이 있으면 실패하므로 원자적이고 덮어쓰지
  않는다. 기존 `.gitignore`가 이미 `analysis/` 전체를 무시하므로 Step 7의 줄은 의도를 기록하려고 그대로 추가한다.
- gate 테스트 fixture는 Phase 1 manifest에 없는 `tests/conftest.py`에 둔다.
- run 위치: 개발 `analysis/phase2/dev_runs/<run-id>`, 평가 `analysis/phase2/runs/<run-id>`. 양쪽 모두 같은 run-id 재사용·덮어쓰기를 거부한다.
  `--run-id`와 correction ID는 경로에 쓰이므로 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`만 허용하고 `..`를 포함하면 거부한다
  (슬래시, 역슬래시, 빈 문자열도 거부).
- `verify_phase2.py --mode results`: 내용 검증기가 붙기 전에는 `result content validation not installed`를 출력하고 nonzero로
  끝난다. Task 10에서 다음 검사를 붙인 뒤에만 성공할 수 있다. 필수 날짜 전부, 필수 가설·주 셀, 사전 정의한 robustness/secondary 행,
  class count와 exclusion count, 결과 부호·CI 포함 여부와 무관한 행 누락 없음, not-estimable 행의 NA·사유 일관성,
  prediction hash·result table hash 일치, confirmatory/secondary 역할과 gate 열 일관성.

- [ ] **Step 1: Write failing gate tests**

```python
import pytest

from run_phase2_test import assert_test_gate


def test_gate_rejects_missing_unlock(monkeypatch, clean_freeze_fixture):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(RuntimeError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_test_gate(clean_freeze_fixture)


def test_gate_rejects_dirty_tree(monkeypatch, dirty_freeze_fixture):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    with pytest.raises(RuntimeError, match="dirty"):
        assert_test_gate(dirty_freeze_fixture)


def test_gate_rejects_existing_run(monkeypatch, opened_freeze_fixture):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    with pytest.raises(RuntimeError, match="already opened"):
        assert_test_gate(opened_freeze_fixture)
```

Define the three fixtures in `tests/conftest.py` using an immutable probe
object so the test never shells out or touches real evaluation files:

```python
from dataclasses import replace
import pytest

from run_phase2_test import GateProbe


@pytest.fixture
def clean_freeze_fixture(tmp_path):
    return GateProbe(
        dirty=False,
        head="abc123",
        freeze_tag_commit="abc123",
        hashes_match=True,
        test_receipt_matches=True,
        output_exists=False,
        opened_marker_exists=False,
        run_dir=tmp_path / "sept-oos-v1",
    )


@pytest.fixture
def dirty_freeze_fixture(clean_freeze_fixture):
    return replace(clean_freeze_fixture, dirty=True)


@pytest.fixture
def opened_freeze_fixture(clean_freeze_fixture):
    return replace(clean_freeze_fixture, opened_marker_exists=True)
```

`run_phase2_test.py` must define the matching frozen `GateProbe` dataclass.
Production code constructs it from Git, manifest, receipt, and filesystem
checks before calling `assert_test_gate(probe)`.

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_phase2_manifest.py tests/test_phase2_gate.py -v`

Expected: FAIL because the modules do not exist.

- [ ] **Step 3: Implement canonical hashing and environment capture**

```python
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

The freeze manifest must include:

- source-code commit used for the dry run and `dirty=false`;
- Python, LightGBM, NumPy, pandas, SciPy, scikit-learn versions;
- CPU device, `n_jobs=8`, seed 0;
- exact LGBM/Ridge parameters;
- feature names and order for M00/M10/M01/M11;
- clipping bounds or their artifact hashes;
- dev/test dates and origin protocol;
- bootstrap seeds and block lengths;
- Phase 1 artifact/manifest hashes;
- signal-breakpoint hash;
- source-file hashes;
- input metadata without committing raw data;
- paths as environment-variable names (`${REPO_ROOT}`, `${QU_PROCESSED_DIR}`, `${QU_RAW_DIR}`) plus relative paths, never absolute paths;
- per-fit `LGBM_PARAMS` and estimator `get_params()`.

- [ ] **Step 4: Implement development-path denial**

`run_phase2_dev.py` must resolve every input date before reading any file and reject dates after the configured development end:

```python
def assert_dev_only(dates, cfg):
    forbidden = [d for d in dates if d > cfg.dev_end]
    if forbidden:
        raise RuntimeError(f"development run requested evaluation dates: {forbidden}")
```

- [ ] **Step 5: Implement the one-shot gate**

`assert_test_gate()` must verify, in this order, before loading an evaluation file:

1. environment variable exactly equals `1`;
2. Git tree is clean;
3. current `HEAD` equals the commit referenced by the annotated tag `phase2-freeze`;
4. source/model/breakpoint hashes match;
5. complete pytest receipt exists and its source-file hashes match the current tree;
6. output run directory does not exist;
7. `analysis/phase2/TEST_OPENED.json` does not exist.

The test runner accepts only `--run-id`; dates, features, horizons, parameters, and paths come from the frozen config/environment and cannot be overridden.

- [ ] **Step 6: Make first access immutable**

The evaluation runner writes an append-only file access log entry before every file read (processed parquet and raw ZIP member alike);
saving the in-memory `ACCESS_LOG` after the run is not sufficient. This file log is the final access evidence.

Before loading evaluation rows, atomically create `analysis/phase2/TEST_OPENED.json` containing run ID, UTC/KST timestamp, commit, command, manifest hash, and operator hostname. If later execution fails, retain this marker and require a new runner command with `--correction-run-id` and `--reason-file` rather than deleting it.

- [ ] **Step 7: Update gitignore**

Add only:

```gitignore
analysis/phase2/models/
analysis/phase2/dev_predictions/
analysis/phase2/test_predictions/
analysis/phase2/trades/
analysis/phase2/bootstrap/
analysis/phase2/logs/
analysis/phase2/runs/
analysis/phase2/TEST_OPENED.json
```

Committed summary artifacts remain outside ignored paths.

- [ ] **Step 8: Run gate and manifest tests**

Run:

```bash
pytest tests/test_phase2_manifest.py tests/test_phase2_gate.py -v
```

Expected: PASS, including rejection before any fixture data loader is called.

- [ ] **Step 9: Commit**

```bash
git add phase2_manifest.py run_phase2_dev.py run_phase2_test.py verify_phase2.py \
  tests/test_phase2_manifest.py tests/test_phase2_gate.py .gitignore
git commit -m "feat: add phase2 freeze and test gates"
```

---

### Task 10: Complete the Development-Only Dry Run and Freeze Package

**Breakpoint 동결 순서 (Task 8에서 확정):** 1. 개발 OOF 예측만 읽는다. 2. breakpoint를 만든다. 3. key 순서와 record 순서를 고정해
`docs/research/artifacts/phase2/signal-breakpoints.json`으로 저장한다. 4. 메타데이터를 함께 넣는다: quantile 9개, `side="right"`, signed/absolute
구분, model kind·feature set·horizon·signal name, 개발 OOF prediction hash, 생성 코드 commit. 5. 파일 SHA-256을 freeze manifest에 기록한다.
6. 테스트 runner는 새로 계산하지 않고 이 파일만 읽는다. 7. 파일 내용이나 hash가 다르면 테스트 데이터를 읽기 전에 실패한다.

**Files:**
- Create during execution: `docs/research/artifacts/phase2/freeze-manifest.json`
- Create during execution: `docs/research/artifacts/phase2/signal-breakpoints.json`
- Create during execution: `docs/research/artifacts/phase2/dev-dry-run-summary.csv`
- Create during execution: `docs/research/artifacts/phase2/test-receipt.json`
- Modify: `docs/research/test-access-log.md`

**Interfaces:**
- Consumes: development data and all Phase 2 modules.
- Produces: the reviewable freeze package required by the test gate.

**범위 (2026-11-08 확정):** Task 10은 개발 파이프라인과 freeze candidate까지만 만든다. 최종 `phase2-freeze` tag 생성·push(Step 5의 tag
부분)와 평가기간 잠금 해제는 검토 뒤에 한다.

- [ ] **Step 0: Implement the runner pipeline body (Task 9 구현 명확화)**

`run_phase2_dev.py`와 `run_phase2_test.py`가 함께 쓰는 파이프라인 본체(guarded 데이터 로드, expanding/fixed 원점 예측,
Task 6 평가표, Task 7/8 체결표, breakpoint 동결 순서, 예측·산출물 hash, run manifest)와 `verify_phase2.py --mode results`의 내용
검증기(Task 9 구현 명확화의 검사 목록)를 구현하고 개발 날짜만으로 테스트한 뒤 커밋한다.

Step 0 구현 명확화 (2026-11-08 확정, 승인 상태 유지):

- 공통 본체는 `phase2_pipeline.py`(테스트 `tests/test_phase2_pipeline.py`)에 두고 두 runner가 부른다.
- dev 원점: 평가일 9/11~9/18(Phase 1 walk-forward와 같음). expanding은 평가일 전 모든 개발일로 학습하므로 Phase 1 fold와 같고, 이것이
  overlap parity 검사다(LightGBM 0, Ridge ≤1e-7 bp, 짝 없는 행 0). fixed는 9/1~9/10으로 한 번 학습한다. test 원점: expanding은
  평가일 전 모든 날짜, fixed는 개발 14일로 한 번 학습한다.
- 원자료 읽기는 Phase 1 `main`과 같게 `needed_columns()`만 읽고 float64를 float32로 바꾼다. 학습일은 `train`, 평가일은 `score` 역할로
  판정한다.
- fixed-origin "한 번 학습": Phase 1 파일을 고치지 않고 `run_research_models.make_regressor`를 범위를 제한해 감싼다. 학습 데이터
  fingerprint(SHA-256: 모델 이름·파라미터·X·y)가 같으면 처음 학습한 추정기를 재사용한다. 원점마다 실제 fit 수를 검사한다(fixed 48,
  expanding 평가일당 48). 모든 fit 직전에 코드 파라미터와 `get_params()`를 기록한다.
- breakpoint: Phase 1 manifest hash를 확인한 뒤 저장된 Phase 1 OOF(`analysis/phase1/fixed_c1_oof_predictions.parquet`)만 읽어 만든다.
  `signal-breakpoints.json`은 `{"metadata", "breakpoints"}`이고 metadata에 quantile, `side="right"`, signed/absolute, key, 원본 경로·
  SHA-256·날짜, 생성 commit을 담는다. test runner는 freeze manifest의 hash와 맞을 때만 이 파일을 읽는다.
- 병렬: 원점(12개)과 체결 날짜는 spawn 프로세스(동시 4개, 작업당 8 스레드)로 돌린다. 결과는 작업 입력 순서로
  모으므로 순차 계산과 같다(테스트로 고정). 작업이 끝날 때마다 index cache를 비운다. 작업마다 access log 파일을 따로 만든다.
- Bootstrap 병렬 (실행 최적화, 2026-11-08 승인): Bootstrap 작업(과학 평가표 34개, QI 구간 3개)은 독립 프로세스로 병렬 실행하며
  최대 동시 작업 수는 34이다. 실제 worker 수는 사용 가능한 CPU와 사전 측정한 worker당 peak memory에 따른 안전 한도로 제한한다
  (`min(34, CPU affinity 수, ⌊0.8·MemAvailable / 7 GiB⌋, 작업 수)`; 7 GiB는 dev-trial-2 관측 최대 peak RSS 6.9 GiB(QI)를 올림한 값이며 가용 메모리의 20%를 따로 남긴다).
  병렬화는 통계량, seed, 재표본 index 및 판정 규칙을 변경하지 않는다. worker는 OMP/MKL/OpenBLAS 스레드를 1개로 제한한다.
  작업마다 결과를 임시 파일에 쓴 뒤 원자적으로 이름을 바꿔 저장하고(`bootstrap/<단계>/parts/`), 부모 프로세스는 모든 작업이
  성공하고 부분 파일이 빠짐없이 있을 때만 입력 순서대로 결과표를 합친다. 작업 하나라도 실패·누락되면 실행 전체를 실패 처리하고
  결과표·run manifest를 만들지 않는다. 작업 로그(`jobs.jsonl`)에 작업명, 시작·종료 시각, PID, seed, 요청·유효·dropped replicate 수,
  소요 시간, 프로세스 peak RSS를 남기고 worker 수 결정 근거(`workers.json`)와 함께 run manifest에 기록한다.
  순차 = 병렬(worker 0·1·2·3), 행 중복·누락 없음, 실패 시 결과표 없음을 작은 n_boot 테스트로 고정한다.
  dev-trial-1(동시 4개, bootstrap 단계에서 중단)은 중단 실행으로 보존하고 dev-trial-2부터 이 방식으로 실행한다.
- Task 10 보완 (2026-11-09 승인, 실행·감사 규칙만 변경):
  - 실패 기록: 실패하면 성공용 run manifest·결과표·게시 파일은 없고(이미 쓴 run manifest는 `run-manifest.failed.json`으로 이름 변경)
    run 폴더에 `FAILED.json`을 남긴다: 실패 작업과 오류, 완료·취소·미완료 작업 목록, 단계별 `jobs.jsonl`·`workers.json` hash,
    실패 시각, 실행 commit, `official_result=false`. bootstrap 작업이 실패하면 실행 중인 다른 작업을 기다리지 않고 종료한다.
  - 민감도(600·3,600초) bootstrap 작업은 행이 생기는 대상 셀(H2-1·H2-2 주 셀과 같은 `tags_for` 판정)에 대해서만 만든다.
    제거한 작업은 0행이었으므로 최종 결과표는 정렬 후 정확히 같다(테스트로 고정).
  - 결과 검증: 평가기간은 `verify_phase2 --mode results`. 개발기간 시험 실행은 summary의 `content_validation`과
    `verify_phase2 --mode dev-results --run-id X`(저장된 산출물만 읽어 `validate_result_contents`를 그대로 호출하는 얇은 진입점,
    별도 판정 없음, 원자료·평가기간 파일·모델 학습 미호출)의 결과가 같아야 하며, 검증 commit과 결과를 `revalidation-<시각>.json`에 남긴다.
  - 게시 조건: 시험 실행(run-id ≠ `dev-freeze-v1`)은 breakpoint·summary·`freeze-manifest.candidate.json`을 run 폴더에만 쓴다.
    중앙 `docs/research/artifacts/phase2/` 게시(`signal-breakpoints.json`, `dev-dry-run-summary.csv`, `freeze-manifest.json`)는
    유효한 test receipt(완전·통과·source hash 일치)가 있는 공식 `dev-freeze-v1` 실행이 모든 검사를 통과했을 때만, 배타적 생성으로 한다.
    receipt는 실행 시작 전과 게시 직전에 두 번 확인한다.
  - dev-trial-2(2026-11-08, 107분, 34 worker, 검사 6개 통과)는 개발기간 완주 검증으로 인정하되 공식 freeze candidate가 아니다.
    중앙 경로에 쓰였던 시험 산출물 3개는 hash를 기록하고 run 폴더로 옮겼다(`POSTRUN_RELOCATION.json`). H1/H2 수치는 파이프라인 점검용이며
    연구 증거로 인용하지 않는다.
- QI 포함·제외 구간은 평균 블록 1,800초(주)와 600·3,600초(`sensitivity_block`)로 낸다.
- 결과표: `primary-results.csv`, `path-attribution.csv`, `closure-classification.csv`, `daily-results.csv`, `spread-impact-results.csv`
  (`table` 열: decile, coverage, qi_interval, quote_exclusions, signal_exclusions). 대용량 체결 행은 `trade_metrics.parquet`으로 run
  directory에 hash와 함께 둔다. report-only는 이 파일과 예측만으로 표를 다시 만든다.
- dev run은 시작할 때 clean tree를 요구하고, 그때의 commit과 source hash로 freeze manifest를 만든다. 검사(평가일 접근 없음, parity,
  항등식 오차 ≤1e-10 bp, breakpoint 범위, 결과 내용 검증)가 하나라도 실패하면 freeze manifest를 쓰지 않는다.

이 단계는 Step 1의 receipt보다 먼저 끝나야 한다.

- [ ] **Step 1: Run the complete test suite before the dry run**

Run:

```bash
pytest -q
```

Expected: all existing 76 tests plus the new Phase 2 tests PASS. Save the count, commit, command, start/end timestamps, and pytest version in `test-receipt.json`. Also save `failed` and `source_hashes` (SHA-256 of every git-tracked `*.py`, tests included, sorted by path) for gate step 5: `python phase2_manifest.py receipt --out docs/research/artifacts/phase2/test-receipt.json`.

- [ ] **Step 2: Run development-only Phase 2**

Run:

```bash
python run_phase2_dev.py --run-id dev-freeze-v1
```

Expected:

- no file dated 9/21 or later appears in the access log;
- Phase 1 overlap parity remains LightGBM `0`, Ridge `<=1e-7 bp`;
- H1/H2 development tables contain every prespecified row, including negative effects;
- spread decomposition identity maximum error is `<=1e-10 bp`;
- signal breakpoint file contains M00/M10, h10/h30, and primary ETF signal entries.

- [ ] **Step 3: Verify the freeze package independently**

Run:

```bash
python verify_phase2.py --mode freeze
```

Expected: exit code 0 and `변경 없음`.

- [ ] **Step 4: Perform a manual review checkpoint**

Review and sign off these exact items before any evaluation access:

- expanding dates use only prior dates (train `< d`, score `== d`, nothing `> d`), including raw ZIP members;
- fixed-origin never adds September evaluation dates and is the H1 primary protocol;
- H2-1/H2-2 primary rows use expanding-origin;
- primary IC is `pooled_within_day_rank_ic`;
- trade signals use `ceil(f_time) - 1s`;
- M00/M10 differ only by G2;
- M01/M11 differ only by G2;
- H1 uses legacy inference and H2 uses stationary inference;
- trade quotes are strictly pre-trade;
- test deciles use development breakpoints;
- no CLI parameter can alter dates, features, horizons, model parameters, or bootstrap settings;
- no September evaluation output exists.

Record reviewer name, timestamp, commit, and decision in `docs/research/artifacts/phase2/freeze-review.md`.

- [ ] **Step 5: Commit, tag, and push the freeze package**

```bash
git add docs/research/artifacts/phase2 docs/research/test-access-log.md
git commit -m "research: freeze phase2 evaluation package"
git tag -a phase2-freeze -m "Freeze Phase 2 evaluation code and artifacts"
git push origin stage1-baselines
git push origin phase2-freeze
```

Run `git status --short` and require empty output. Then require
`git rev-parse HEAD` and `git rev-parse phase2-freeze^{commit}` to be identical.

---

### Task 11: Execute the One-Shot September Evaluation

**Files:**
- Create in ignored storage: `analysis/phase2/TEST_OPENED.json`
- Create in ignored storage: `analysis/phase2/runs/<run-id>/predictions.parquet`
- Create in ignored storage: `analysis/phase2/runs/<run-id>/trade_metrics.parquet`
- Create in ignored storage: `analysis/phase2/runs/<run-id>/run-manifest.json`
- Create after scoring: `docs/research/artifacts/phase2/primary-results.csv`
- Create after scoring: `docs/research/artifacts/phase2/path-attribution.csv`
- Create after scoring: `docs/research/artifacts/phase2/closure-classification.csv`
- Create after scoring: `docs/research/artifacts/phase2/spread-impact-results.csv`
- Create after scoring: `docs/research/artifacts/phase2/daily-results.csv`
- Create after scoring: `docs/research/artifacts/phase2/result-manifest.json`
- Modify: `docs/research/test-access-log.md`

**Interfaces:**
- Consumes: frozen commit and manifest, 9/21–9/30 data.
- Produces: immutable OOS predictions and all prespecified result tables.

- [ ] **Step 1: Confirm the freeze state without opening test data**

Run:

```bash
git status --short
python verify_phase2.py --mode freeze
```

Expected: clean status and `변경 없음`.

- [ ] **Step 2: Enable the explicit gate and run once**

On Linux/macOS:

```bash
QU_ALLOW_SEPTEMBER_EVAL=1 python run_phase2_test.py --run-id sept-oos-v1
```

On PowerShell:

```powershell
$env:QU_ALLOW_SEPTEMBER_EVAL = '1'
python run_phase2_test.py --run-id sept-oos-v1
Remove-Item Env:QU_ALLOW_SEPTEMBER_EVAL
```

Expected: fixed-origin predictions (H1 primary, H2 robustness), expanding-origin predictions (H2 primary, H1 robustness), immutable prediction hashes, and no parameter-selection output.

- [ ] **Step 3: Generate every prespecified table from stored predictions**

Run:

```bash
python run_phase2_test.py --run-id sept-oos-v1 --report-only
```

`--report-only` must refuse to read raw test inputs and must verify prediction hashes before calculating tables.
It bypasses the first-open checks only after confirming that `TEST_OPENED.json`, the requested
run directory, and its prediction hashes already exist; it must never call the raw-data loader or
fit a model.

- [ ] **Step 4: Verify results and preserve failures**

Run:

```bash
python verify_phase2.py --mode results --run-id sept-oos-v1
```

Expected: exit code 0; all required tables exist; every date and class count is reported; no result row is omitted because its interval includes zero or has an unexpected sign.

- [ ] **Step 5: Apply the correction protocol only for objective implementation failures**

If an implementation failure occurs after access:

1. Do not delete `sept-oos-v1` or `TEST_OPENED.json`.
2. Write `docs/research/artifacts/phase2/corrections/<id>.md` with discovery time, affected files, violated frozen rule, evidence, and minimal fix.
3. Add a regression test that fails on the old behavior.
4. Commit the fix.
5. Create and push a new immutable annotated tag such as
   `phase2-freeze-correction-1`; never move or delete `phase2-freeze`.
6. Run a new immutable ID with
   `--correction-run-id sept-oos-v2 --reason-file <correction.md> --freeze-tag phase2-freeze-correction-1`.
   The `--freeze-tag` option is accepted only together with both correction
   arguments and a reason file whose hash is recorded before raw data load.
7. Report the original invalid output and corrected output lineage.

Poor performance, an unexpected sign, a failed confidence interval, or a bad date is not an implementation failure.

- [ ] **Step 6: Commit and push all summaries**

```bash
git add docs/research/artifacts/phase2 docs/research/test-access-log.md
git commit -m "research: record phase2 september oos results"
git push origin stage1-baselines
```

Do not commit raw second-level or trade-level outputs.

---

### Task 12: Freeze Interpretation and Prepare the External-Confirmation Handoff

**Files:**
- Create: `docs/research/phase2-report.md`
- Create: `docs/research/artifacts/phase2/evidence-registry.csv`
- Modify: `NOTES.md`

**Interfaces:**
- Consumes: verified result tables and manifests.
- Produces: claim-to-artifact registry and a report that distinguishes confirmatory, robustness, and exploratory evidence.

- [ ] **Step 1: Write the evidence registry directly from result files**

Required columns:

```text
claim_id,analysis_role,hypothesis,protocol,horizon,model,comparison,metric,
estimate,ci_method,ci_lower,ci_upper,positive_days,source_csv,source_row,
prediction_hash,code_commit,result_manifest_hash,status,note
```

Populate values programmatically from CSVs; do not transcribe them from console output or chat.

- [ ] **Step 2: Write the report in the frozen claim order**

Use these sections:

1. Data status and protocols by hypothesis (H1 fixed-origin, H2 expanding-origin)
2. H1 period generalization
3. H2-1 continuous closing prediction
4. H2-2 ETF/NAV path contrast
5. H2-3 descriptive classification
6. CTRADE, Ridge, h30, and the robustness protocol of each hypothesis
7. Trade-level effective spread, price impact, and realized spread
8. Failure cases, daily heterogeneity, and limitations
9. Exact claims allowed and disallowed
10. Unchanged specification for a future clean period

- [ ] **Step 3: Enforce interpretation rules with a report test**

Add to `tests/test_phase2_manifest.py`:

```python
def test_report_does_not_claim_lp_profitability():
    text = Path("docs/research/phase2-report.md").read_text(encoding="utf-8")
    forbidden = ("LP 수익성이 입증", "실제 P&L", "Sharpe가 개선", "차익거래 가능")
    assert not any(term in text for term in forbidden)
```

- [ ] **Step 4: Run final verification**

Run:

```bash
pytest -q
python verify_phase2.py --mode results --run-id sept-oos-v1
git status --short
```

Expected: all tests PASS, manifest verification prints `변경 없음`, and only the report/registry/NOTES edits are uncommitted.

- [ ] **Step 5: Commit and push the interpretation freeze**

```bash
git add docs/research/phase2-report.md docs/research/artifacts/phase2/evidence-registry.csv \
  NOTES.md tests/test_phase2_manifest.py
git commit -m "docs: freeze phase2 interpretation and external handoff"
git push origin stage1-baselines
```

The next clean-period evaluation must reuse this commit's features, models, origin protocol, targets, inference roles, and trade metrics without using September to retune them.

---

## Final Review Gates

Before declaring Phase 2 complete, require all of the following:

- Phase 1 artifact verification still passes.
- All pre-existing and new tests pass.
- Development commands have zero evaluation-period accesses.
- The first evaluation access is logged and immutable.
- Expanding-origin training uses only prior dates.
- H1 is judged on fixed-origin; H2 is judged on expanding-origin; the other protocol is reported only as robustness for each.
- Primary IC is `pooled_within_day_rank_ic`; daily Spearman is secondary.
- H1/H2 inference methods are not swapped based on results.
- Continuous closing/path results are primary; three-class results are secondary.
- Trade metrics satisfy the spread-decomposition identity.
- Test signal bins use development OOF breakpoints.
- Negative and null results remain in committed tables.
- Raw predictions and trades are hashed but not committed.
- The evidence registry links every reported number to code, result row, commit, and prediction hash.
- No statement upgrades limited internal OOS evidence to a clean external confirmation.
