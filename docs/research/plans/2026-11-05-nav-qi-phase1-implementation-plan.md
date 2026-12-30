# NAV-QI Phase 1: Evidence Audit and Continuous Prediction Core Implementation Plan

> **상태 (2026-11-05): 실행 완료 · 이 문서는 superseded.** 아래 본문은 작성 당시 그대로 두었다. 실제 실행과 다른 점:
> - 전제 정정: B′·직접학습·group ablation 의 코드는 `stage1-baselines` 에 있었고, 결과 CSV 는 Git 제외 대상인 `analysis/` 에만 있었다.
>   레지스트리는 `missing_artifact` 대신 실제 출처로 채웠다 (`docs/research/evidence-registry.csv`).
> - Task 4: 목표는 기존 B′ 와 같은 단순수익률 (로그는 옵션), IC 는 확인 계획 3.2 의 날짜 안 순위 정의.
> - Task 6~7: 12개 후보 nested 탐색은 보류. 주 분석은 고정 C1 (기존 `LGBM_PARAMS`·선형), feature 2×2
>   (M00 = G0+G1, M10 = G0+G1+G2, M01 = M00+CTRADE, M11 = M10+CTRADE). 출력 파일명은 `fixed_c1_*`.
> - 단계 1~3 (fold 0 재학습 대조, `retrain_check.py`) 과 기존 산출물 재채점 (`verify_artifacts.py`) 을 추가했다.
> - 경로·명령은 Windows/PowerShell 이 아니라 서버 `연구실 서버의 작업 폴더` 에서 실행했다.
> - 결과: `NOTES.md` 'Phase 1 연속형 모델', `docs/research/artifacts/phase1/`, manifest `analysis/phase1/freeze_manifest.json`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the frozen September research code, reconcile every reported result with a code artifact, prevent accidental evaluation-period access, and produce development-only out-of-fold predictions for future NAV, ETF return, and ETF-NAV gap change under nested anchored walk-forward validation.

**Architecture:** Existing files such as `features.py`, `run_baselines.py`, and `pooled_eval.py` remain untouched as legacy reproduction code. New research work is isolated in `research_*` modules: protocol and access control, processed-data audit, semantically separated feature blocks, continuous targets and metrics, nested model selection, a development-only runner, and a cryptographic freeze manifest. Phase 1 never reads September evaluation dates or October data.

**Tech Stack:** Python 3.12, pandas, numpy, scipy, scikit-learn 1.8, LightGBM, pytest 9, Git

**Repository:** `${REPO_ROOT}`, branch `stage1-baselines`

**Design:** `docs/research/plans/2026-11-05-nav-qi-poc-design.md`

## Global Constraints

- Do not read `dataset.TEST` dates in this plan. September 9/21-9/30 has prior analytical exposure and is not a pristine holdout.
- October remains the first clean external confirmation period; this plan does not acquire or inspect it.
- Preserve `features.py`, `run_baselines.py`, `rq1_gate.py`, `rq2_gate.py`, and existing CSV outputs as legacy reproduction artifacts.
- Use `nav_mid` as the NAV label and gap reference. `nav_micro` and `micro_mid_bps` are predictors only.
- Use endpoint ETF mid `etf_mid_last`, not one-second average `etf_mid`, for RQ1/RQ2.
- Primary horizon is 10 seconds; the 10-second-selected hyperparameters are reused at 30 seconds.
- Training rows use stride 2; outer validation scores every eligible second.
- Every scaler, quantile clip, stock scale, and model is fit on the relevant training dates only.
- New input clipping uses the training fold's 0.1% and 99.9% quantiles.
- LightGBM search uses the twelve predeclared candidates in Task 6. No Optuna or test-driven search.
- All generated development outputs go under `analysis/phase1/`; no existing CSV is overwritten.
- Each task ends with focused tests and a commit containing only that task's files.

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `NOTES.md` | Modify | Correct test-status wording and record Phase 1 protocol/results |
| `docs/research/test-access-log.md` | Create | Human-readable history of every evaluation-period access |
| `docs/research/evidence-registry.csv` | Create | Map each reported claim to code, output, hash, and verification status |
| `research_protocol.py` | Create | Date stages, anchored folds, inner split, access guard |
| `dataset.py` | Modify | Route all `load_days` calls through the access guard |
| `data_audit.py` | Create | Audit processed schemas, timestamps, PDF weights, prices, and regime counts |
| `path_targets.py` | Create | Continuous `r_etf`, `r_nav`, `delta_gap`, and closure components |
| `continuous_metrics.py` | Create | MAE, RMSE, Spearman IC, paired block/day bootstrap |
| `research_features.py` | Create | HIST, ETF, COFI, CQI, CTRADE feature blocks without changing legacy groups |
| `research_models.py` | Create | Training-only clipper, Ridge/LightGBM factories, candidate definitions |
| `nested_cv.py` | Create | Inner selection, outer OOF fitting, one-standard-error final selection |
| `run_research_models.py` | Create | Development-only hybrid-model runner and CSV/Parquet outputs |
| `freeze_manifest.py` | Create | Hash code, config, metadata, and Phase 1 outputs |
| `tests/test_research_protocol.py` | Create | Access and fold tests |
| `tests/test_data_audit.py` | Create | Synthetic processed-day audit tests |
| `tests/test_path_targets.py` | Create | Accounting identity and closure tests |
| `tests/test_continuous_metrics.py` | Create | Metric and dependent-bootstrap tests |
| `tests/test_research_features.py` | Create | Block membership and no-lookahead tests |
| `tests/test_research_models.py` | Create | Clipping, factories, and fixed candidates |
| `tests/test_nested_cv.py` | Create | Train-only selection and h10 reuse tests |
| `tests/test_run_research_models.py` | Create | OOF schema and consistency-output tests |
| `tests/test_freeze_manifest.py` | Create | Stable hashes and change detection |

---

### Task 1: Reconcile Test Access and Reported Evidence

**Files:**
- Create: `docs/research/test-access-log.md`
- Create: `docs/research/evidence-registry.csv`
- Modify: `NOTES.md`

**Interfaces:**
- Produces: an auditable record consumed by every later research report; no Python API.

- [ ] **Step 1: Record the evaluation-period access history**

Create `docs/research/test-access-log.md` with this exact initial content:

```markdown
# Evaluation-period access log

## 2026-10-28 and earlier

- Dates accessed: 2026-09-21 through 2026-09-30.
- Recorded purpose: fair-value correlation comparison, lead-lag analysis, and anomaly-day selection.
- Consequence: this interval is not a pristine confirmatory holdout.
- Scores not known from the current repository record: frozen B-prime delta-IC and the new continuous hybrid model.

## Forward protocol

- September 9/21-9/30 is described as limited internal out-of-sample evidence.
- October consecutive trading days are reserved as the first clean external confirmation.
- Every future access must append date, operator, script, Git commit, configuration hash, files read, and outputs written.
```

- [ ] **Step 2: Create the evidence registry**

Create `docs/research/evidence-registry.csv` with the header and initial records below. Empty artifact fields mean the claim is not yet reproducible from this branch.

```csv
claim_id,claim,reported_value,code_path,artifact_path,git_commit,artifact_sha256,status
rq1_h10_micro_minus_trade,RQ1 h10 micro minus trade,+0.009,,,,,missing_artifact
rq2_bprime_lgbm_h10_delta_ic,RQ2 B-prime LightGBM h10 delta IC,+0.009,,,,,missing_artifact
rq2_bprime_lgbm_h30_delta_ic,RQ2 B-prime LightGBM h30 delta IC,+0.013,,,,,missing_artifact
rq2_bprime_linear_h10_delta_ic,RQ2 B-prime linear h10 delta IC,+0.008,,,,,missing_artifact
rq2_bprime_linear_h30_delta_ic,RQ2 B-prime linear h30 delta IC,+0.010,,,,,missing_artifact
direct_h10_ic,Direct gap model h10 IC,0.354,,,,,missing_artifact
direct_h30_ic,Direct gap model h30 IC,0.438,,,,,missing_artifact
```

- [ ] **Step 3: Correct `NOTES.md` without deleting history**

Add a new section immediately after `## 테스트 기간 사용 이력 (공개용)`:

```markdown
## 2026-11-05 증거 상태 정정

- 9/21~9/30은 과거 FV·선행후행·이상일 분석에 사용돼 완전한 미개봉 테스트가 아니다.
- 이 기간의 향후 모델 점수는 "제한적 내부 표본외"로만 표현한다.
- 최초의 깨끗한 외부 확증은 아직 확보하지 않은 10월 연속 거래일로 한다.
- 대화에서 보고된 B′·직접학습·group ablation 수치를 재현하는 코드/산출물은 현재 `stage1-baselines` 브랜치에서 확인되지 않았다. Phase 1에서 재현하거나 출처를 복구한다.
```

- [ ] **Step 4: Verify the disclosure is searchable**

Run:

```powershell
rg -n "완전한 미개봉|제한적 내부 표본외|missing_artifact" NOTES.md docs/research
```

Expected: matches in all three files and seven `missing_artifact` registry rows.

- [ ] **Step 5: Commit**

```powershell
git add NOTES.md docs/research/test-access-log.md docs/research/evidence-registry.csv
git commit -m "docs: reconcile evaluation access and evidence provenance"
```

---

### Task 2: Enforce Research-stage Data Access

**Files:**
- Create: `research_protocol.py`
- Modify: `dataset.py`
- Create: `tests/test_research_protocol.py`
- Modify: `tests/test_dataset_split.py`

**Interfaces:**
- Produces: `research_protocol.assert_stage_dates(stage: str, dates: Sequence[str]) -> None`
- Produces: `research_protocol.inner_split(train_dates: Sequence[str], n_val: int = 2) -> tuple[list[str], list[str]]`
- Changes: `dataset.load_days(dates, columns=None, stage="development") -> dict[str, DataFrame]`

- [ ] **Step 1: Write failing access tests**

Create `tests/test_research_protocol.py`:

```python
import pytest

import dataset as D
from research_protocol import assert_stage_dates, inner_split


def test_development_stage_rejects_september_evaluation_dates():
    with pytest.raises(PermissionError, match="development stage"):
        assert_stage_dates("development", [D.TEST[0]])


def test_september_evaluation_requires_explicit_environment_gate(monkeypatch):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(PermissionError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_stage_dates("september_evaluation", D.TEST)
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    assert_stage_dates("september_evaluation", D.TEST)


def test_inner_split_uses_only_the_end_of_outer_training_window():
    train, val = inner_split(list("abcdefgh"), n_val=2)
    assert train == list("abcdef")
    assert val == list("gh")
    assert not set(train) & set(val)
```

Add to `tests/test_dataset_split.py`:

```python
def test_load_days_guards_before_file_io():
    import pytest
    import dataset as D
    with pytest.raises(PermissionError):
        D.load_days([D.TEST[0]])
```

- [ ] **Step 2: Verify failure**

Run:

```powershell
python -m pytest tests/test_research_protocol.py tests/test_dataset_split.py -q
```

Expected: collection fails because `research_protocol` does not exist or `load_days` does not guard.

- [ ] **Step 3: Implement the protocol module**

Create `research_protocol.py`:

```python
"""Research-stage date access and nested anchored split rules."""
import os


def inner_split(train_dates, n_val=2):
    dates = list(train_dates)
    if len(dates) <= n_val:
        raise ValueError("inner split needs more training dates than validation dates")
    return dates[:-n_val], dates[-n_val:]


def assert_stage_dates(stage, dates):
    import dataset as D

    dates = list(dates)
    allowed = {
        "development": set(D.DEV),
        "september_evaluation": set(D.TEST),
    }
    if stage not in allowed:
        raise ValueError(f"unknown research stage: {stage}")
    bad = set(dates) - allowed[stage]
    if bad:
        raise PermissionError(f"{stage} stage cannot read dates: {sorted(bad)}")
    if stage == "september_evaluation" and os.environ.get("QU_ALLOW_SEPTEMBER_EVAL") != "1":
        raise PermissionError("set QU_ALLOW_SEPTEMBER_EVAL=1 only after freeze review")
```

Import `research_protocol` inside `dataset.load_days`, not at module import time, to avoid a circular import.

- [ ] **Step 4: Guard `dataset.load_days`**

Replace the function with:

```python
def load_days(dates, columns=None, stage="development"):
    from research_protocol import assert_stage_dates
    assert_stage_dates(stage, dates)
    return {d: pd.read_parquet(SRC / f"{d}.parquet", columns=columns) for d in dates}
```

- [ ] **Step 5: Run focused and full tests**

```powershell
python -m pytest tests/test_research_protocol.py tests/test_dataset_split.py -q
python -m pytest tests -q
```

Expected: all tests pass; existing scripts that read `DEV` remain compatible.

- [ ] **Step 6: Commit**

```powershell
git add research_protocol.py dataset.py tests/test_research_protocol.py tests/test_dataset_split.py
git commit -m "feat: guard research data by evaluation stage"
```

---

### Task 3: Audit Processed Development Data

**Files:**
- Create: `data_audit.py`
- Create: `tests/test_data_audit.py`

**Interfaces:**
- Produces: `data_audit.audit_day(date: str, df: DataFrame) -> dict[str, object]`
- Produces: `data_audit.audit_development() -> DataFrame`
- Produces: `analysis/phase1/data_audit.csv` and `analysis/phase1/data_audit_summary.json`

- [ ] **Step 1: Write failing synthetic audit tests**

Create `tests/test_data_audit.py`:

```python
import pandas as pd
import pytest

from data_audit import audit_day


def _day(n=20):
    idx = pd.date_range("2026-09-01 09:05:00", periods=n, freq="s")
    return pd.DataFrame({
        "etf_mid_last": 10_000.0,
        "nav_mid": 10_000.0,
        "005930_w": 0.4,
        "000660_w": 0.5,
        "005930_qi": 0.0,
        "000660_qi": 0.0,
    }, index=idx)


def test_audit_accepts_monotone_unique_positive_prices():
    out = audit_day("20260901", _day())
    assert out["rows"] == 20
    assert out["duplicate_timestamps"] == 0
    assert out["nonpositive_prices"] == 0
    assert out["active_stocks"] == 2


def test_audit_rejects_duplicate_timestamp():
    d = _day()
    d.index = list(d.index[:-1]) + [d.index[-2]]
    with pytest.raises(ValueError, match="unique"):
        audit_day("20260901", d)
```

- [ ] **Step 2: Verify failure**

```powershell
python -m pytest tests/test_data_audit.py -q
```

Expected: FAIL because `data_audit.py` does not exist.

- [ ] **Step 3: Implement day and development audits**

Implementation requirements for `data_audit.py`:

```python
REQUIRED = {"etf_mid_last", "nav_mid"}


def audit_day(date, df):
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if not df.index.is_monotonic_increasing:
        raise ValueError("index must be monotone")
    if not df.index.is_unique:
        raise ValueError("index must be unique")
    weight_cols = [c for c in df if c.endswith("_w")]
    active = [c for c in weight_cols if (df[c] > 0).any()]
    nonpositive = int(((df.etf_mid_last <= 0) | (df.nav_mid <= 0)).sum())
    return {
        "date": date,
        "rows": len(df),
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "nonpositive_prices": nonpositive,
        "active_stocks": len(active),
        "weight_sum_min": float(df[weight_cols].sum(axis=1).min()),
        "weight_sum_max": float(df[weight_cols].sum(axis=1).max()),
    }
```

`audit_development()` must use `D.load_days(D.DEV, columns=..., stage="development")`, confirm 22,501 rows per full day, verify 35 active stocks before 9/11 and 21 from 9/11 onward, and write outputs under `analysis/phase1/`. If a day differs, fail and print the observed count rather than silently excluding it.

- [ ] **Step 4: Run tests and real development audit**

```powershell
python -m pytest tests/test_data_audit.py -q
python data_audit.py
```

Expected: tests pass; output lists all 14 development dates and creates both audit files without reading `dataset.TEST`.

- [ ] **Step 5: Commit**

```powershell
git add data_audit.py tests/test_data_audit.py
git commit -m "feat: audit processed development data"
```

---

### Task 4: Implement Continuous Targets and Dependent-data Metrics

**Files:**
- Create: `path_targets.py`
- Create: `continuous_metrics.py`
- Create: `tests/test_path_targets.py`
- Create: `tests/test_continuous_metrics.py`

**Interfaces:**
- Produces: `path_targets.future_targets(df: DataFrame, h: int) -> DataFrame[r_etf, r_nav, delta_gap]`
- Produces: `path_targets.closure_components(gap_bps, r_etf, r_nav) -> DataFrame[closure, etf_contrib, nav_contrib]`
- Produces: `continuous_metrics.point_metrics(y, pred) -> dict[mae, rmse, ic]`
- Produces: `continuous_metrics.paired_block_ci(frame, y, pred_full, pred_base, metric, block="30min", n_boot=5000, seed=0) -> dict`

- [ ] **Step 1: Write failing target identity tests**

Create `tests/test_path_targets.py`:

```python
import numpy as np
import pandas as pd
import pytest

from path_targets import closure_components, future_targets


def test_gap_change_is_etf_return_minus_nav_return():
    idx = pd.date_range("2026-09-01 09:05", periods=4, freq="s")
    d = pd.DataFrame({"etf_mid_last": [100, 101, 102, 103], "nav_mid": [100, 100, 101, 101]}, index=idx)
    y = future_targets(d, 1).dropna()
    np.testing.assert_allclose(y.delta_gap, y.r_etf - y.r_nav)


def test_closure_components_add_up():
    c = closure_components([5.0, -4.0], [-2.0, 1.0], [1.0, -2.0])
    np.testing.assert_allclose(c.closure, c.etf_contrib + c.nav_contrib)
    assert (c.closure > 0).all()
```

- [ ] **Step 2: Write failing metric tests**

Create `tests/test_continuous_metrics.py`:

```python
import numpy as np
import pandas as pd

from continuous_metrics import paired_block_ci, point_metrics


def test_point_metrics_reward_perfect_prediction():
    y = np.arange(20.0)
    m = point_metrics(y, y)
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["ic"] == pytest.approx(1.0)


def test_paired_block_ci_is_reproducible_and_positive_for_better_model():
    idx = pd.date_range("2026-09-01 09:05", periods=7200, freq="s")
    y = np.sin(np.arange(len(idx)) / 100)
    f = pd.DataFrame({"y": y, "full": y, "base": np.zeros_like(y)}, index=idx)
    a = paired_block_ci(f, "y", "full", "base", "mae", n_boot=200, seed=7)
    b = paired_block_ci(f, "y", "full", "base", "mae", n_boot=200, seed=7)
    assert a == b
    assert a["estimate"] > 0 and a["low"] > 0
```

- [ ] **Step 3: Verify failure**

```powershell
python -m pytest tests/test_path_targets.py tests/test_continuous_metrics.py -q
```

Expected: FAIL because the modules do not exist.

- [ ] **Step 4: Implement targets**

Use log returns in bp:

```python
def future_targets(df, h):
    r_etf = 1e4 * (np.log(df.etf_mid_last.shift(-h)) - np.log(df.etf_mid_last))
    r_nav = 1e4 * (np.log(df.nav_mid.shift(-h)) - np.log(df.nav_mid))
    return pd.DataFrame({"r_etf": r_etf, "r_nav": r_nav, "delta_gap": r_etf - r_nav}, index=df.index)


def closure_components(gap_bps, r_etf, r_nav):
    gap_bps, r_etf, r_nav = map(lambda x: np.asarray(x, float), (gap_bps, r_etf, r_nav))
    sign = np.sign(gap_bps)
    etf = -sign * r_etf
    nav = sign * r_nav
    return pd.DataFrame({"closure": etf + nav, "etf_contrib": etf, "nav_contrib": nav})
```

- [ ] **Step 5: Implement metrics and block bootstrap**

`point_metrics` drops non-finite pairs, uses `scipy.stats.spearmanr`, and returns finite floats. `paired_block_ci` defines improvement as `base loss - full loss` for MAE/RMSE and `full IC - base IC` for IC. For `block="30min"`, assign `index.floor("30min")`; resample whole blocks with replacement and recompute the metric. Also support `block="date"` by resampling date labels. Return `estimate`, `low`, `high`, `n_blocks`, and `n_boot`.

- [ ] **Step 6: Run tests and commit**

```powershell
python -m pytest tests/test_path_targets.py tests/test_continuous_metrics.py -q
git add path_targets.py continuous_metrics.py tests/test_path_targets.py tests/test_continuous_metrics.py
git commit -m "feat: add continuous path targets and paired metrics"
```

---

### Task 5: Build Semantic Research Feature Blocks

**Files:**
- Create: `research_features.py`
- Create: `tests/test_research_features.py`

**Interfaces:**
- Consumes: processed day after `dataset.add_features`, deviation Series, `dataset.STOCKS`
- Produces: `research_features.build_day(df, dev) -> DataFrame` with `HIST__`, `ETF__`, `COFI__`, `CQI__`, `CTRADE__` prefixes
- Produces: `research_features.select_blocks(X, names: Sequence[str]) -> DataFrame`

- [ ] **Step 1: Write failing no-lookahead and block tests**

Create `tests/test_research_features.py` by reusing the synthetic pattern from `tests/test_features.py`. Require:

```python
assert set(c.split("__")[0] for c in x.columns) == {"HIST", "ETF", "COFI", "CQI", "CTRADE"}
assert "CQI__micro_mid_bps" in x
assert f"COFI__{STOCKS[0]}_ofi_1_r30" in x
assert f"CTRADE__{STOCKS[0]}_trade_imb_r30" in x
pd.testing.assert_frame_equal(x1.iloc[:100], x2.iloc[:100])
```

The last assertion perturbs all source data after row 99 and proves features through row 99 are unchanged.

- [ ] **Step 2: Verify failure**

```powershell
python -m pytest tests/test_research_features.py -q
```

- [ ] **Step 3: Implement blocks without modifying `features.py`**

Use these exact responsibilities:

- `HIST`: `dev`, rolling 3-second dev, dev changes at 5 and 30 seconds.
- `ETF`: ETF QI, spread, LP share, OFI 1-5 rolling sums at 5/30 seconds, ETF trade imbalance rolling sums at 5/30 seconds.
- `COFI`: each constituent OFI 1-5 rolling sums at 5/30 seconds plus `wsum_ofi_1` rolling sums.
- `CQI`: each constituent QI, `wsum_qi`, `micro_mid_bps`, and 5-second micro-mid change.
- `CTRADE`: each constituent trade imbalance rolling sums at 5/30 seconds plus `wsum_trade_imb` rolling sums.

Use only trailing or contemporaneous values and end with `.fillna(0).astype("float32")`.

- [ ] **Step 4: Run tests and commit**

```powershell
python -m pytest tests/test_research_features.py tests/test_features.py -q
git add research_features.py tests/test_research_features.py
git commit -m "feat: separate research features by information block"
```

---

### Task 6: Implement Training-only Clipping and Nested Model Selection

**Files:**
- Create: `research_models.py`
- Create: `nested_cv.py`
- Create: `tests/test_research_models.py`
- Create: `tests/test_nested_cv.py`

**Interfaces:**
- Produces: `research_models.TrainQuantileClipper(lower=0.001, upper=0.999)` with `fit`, `transform`, `fit_transform`
- Produces: `research_models.LGBM_CANDIDATES: tuple[dict, ...]` of length 12
- Produces: `research_models.make_regressor(name, params) -> estimator`
- Produces: `nested_cv.select_candidate(...) -> dict`
- Produces: `nested_cv.fit_outer_fold(...) -> DataFrame[time, y, pred, target, h, model, feature_set, fold, candidate_id]`

- [ ] **Step 1: Write failing model tests**

Create `tests/test_research_models.py`:

```python
import numpy as np

from research_models import LGBM_CANDIDATES, TrainQuantileClipper, make_regressor


def test_clipper_uses_training_quantiles_only():
    train = np.arange(1000.0).reshape(-1, 1)
    clip = TrainQuantileClipper().fit(train)
    transformed = clip.transform([[1e9]])
    assert transformed[0, 0] == clip.upper_[0]
    assert clip.upper_[0] < 1000


def test_lgbm_grid_is_fixed_at_twelve_candidates():
    assert len(LGBM_CANDIDATES) == 12
    assert {p["num_leaves"] for p in LGBM_CANDIDATES} == {7, 15, 31}


def test_factories_create_regressors():
    assert hasattr(make_regressor("ridge", {"alpha": 1.0}), "fit")
    assert hasattr(make_regressor("lgbm", LGBM_CANDIDATES[0]), "fit")
```

- [ ] **Step 2: Write failing nested-selection tests**

Create `tests/test_nested_cv.py` with a synthetic relation where the simplest candidate and a complex candidate fall within one standard error. Assert that `select_candidate` returns the simpler one. Add a spy estimator or monkeypatch to assert that outer validation rows are never passed to `fit` or clipper `fit`.

- [ ] **Step 3: Verify failure**

```powershell
python -m pytest tests/test_research_models.py tests/test_nested_cv.py -q
```

- [ ] **Step 4: Implement the fixed candidate grid**

Generate twelve LightGBM candidates from:

```python
COMPLEXITY = (
    {"num_leaves": 7, "min_child_samples": 2000, "reg_lambda": 10.0},
    {"num_leaves": 15, "min_child_samples": 1000, "reg_lambda": 1.0},
    {"num_leaves": 31, "min_child_samples": 500, "reg_lambda": 1.0},
)
LEARNING_RATES = (0.03, 0.05)
FEATURE_FRACTIONS = (0.8, 1.0)
```

Every candidate also fixes `n_estimators=2000`, `subsample=0.8`, `subsample_freq=1`, `random_state=0`, `n_jobs=8`, and `verbose=-1`. Ridge candidates use `alpha=(0.01, 0.1, 1, 10, 100, 1000)` inside a `StandardScaler` pipeline.

- [ ] **Step 5: Implement nested anchored selection**

For each outer fold:

1. Split the outer training dates with `inner_split(..., n_val=2)`.
2. Fit stock scales, features, clipping, and estimator on inner training dates only.
3. Score every candidate on the inner validation dates.
4. Choose maximum IC for `delta_gap`; choose minimum MAE for `r_etf` and `r_nav`.
5. Apply a one-standard-error rule and choose the candidate with lower `num_leaves`, larger `min_child_samples`, or larger Ridge regularization.
6. Refit the chosen candidate on the full outer training dates and predict the outer validation date.

Perform this selection independently for each target, model family, and feature set so both `no_qi` and `with_qi` receive a fair inner-validation search. Select candidates using h10 only. Reuse that target/model/feature-set candidate ID in h30 fitting. Because the feature-set comparison is evaluated only on untouched outer-fold predictions, inner tuning does not contaminate the QI increment estimate.

- [ ] **Step 6: Run tests and commit**

```powershell
python -m pytest tests/test_research_models.py tests/test_nested_cv.py -q
git add research_models.py nested_cv.py tests/test_research_models.py tests/test_nested_cv.py
git commit -m "feat: add nested anchored model selection"
```

---

### Task 7: Run the Development-only Hybrid Prediction Experiment

**Files:**
- Create: `run_research_models.py`
- Create: `tests/test_run_research_models.py`
- Modify: `NOTES.md`

**Interfaces:**
- Consumes: Tasks 2-6 APIs
- Produces: `analysis/phase1/oof_predictions.parquet`
- Produces: `analysis/phase1/metrics_by_fold.csv`
- Produces: `analysis/phase1/selected_candidates.csv`
- Produces: `analysis/phase1/qi_increment.csv`
- Produces: `analysis/phase1/consistency.csv`

- [ ] **Step 1: Write a failing OOF-schema test**

Expose a pure `assemble_outputs(predictions: list[DataFrame]) -> tuple[DataFrame, DataFrame]` function and test that its prediction output contains:

```python
EXPECTED = {
    "time", "date", "fold", "h", "model", "feature_set", "target",
    "y", "pred", "candidate_id",
}
assert EXPECTED <= set(oof.columns)
assert set(oof.target) == {"delta_gap", "r_etf", "r_nav"}
```

Test `consistency` by supplying three exact predictions and asserting:

```python
consistency_error == pred_delta_gap - (pred_r_etf - pred_r_nav)
```

- [ ] **Step 2: Verify failure**

```powershell
python -m pytest tests/test_run_research_models.py -q
```

- [ ] **Step 3: Implement the runner**

Required CLI:

```text
python run_research_models.py --stage development --models ridge lgbm --horizons 10 30 --stride 2
```

Required feature sets:

- `no_qi = HIST + ETF + COFI + CTRADE`
- `with_qi = HIST + ETF + COFI + CTRADE + CQI`

Required behavior:

1. Reject any stage other than `development` in Phase 1.
2. Load `D.DEV` only through guarded `D.load_days`.
3. Build each outer fold from `D.WALK_FORWARD`.
4. Select h10 hyperparameters through Task 6 and reuse them for h30.
5. Fit three targets separately: direct `delta_gap`, `r_etf`, and `r_nav`.
6. Score every outer validation second; train using stride 2.
7. Save OOF predictions before computing summaries.
8. Compare `with_qi` against `no_qi` using paired 30-minute and date block CIs.
9. Compute consistency error from predictions made by the same model, fold, horizon, feature set, and timestamp.
10. Never import or call `rq2_gate.py`; the old 5/6 event gate is legacy only.

- [ ] **Step 4: Pass unit tests and run a one-fold smoke test**

Add `--folds` and `--candidate-limit` CLI arguments for smoke tests only. Run:

```powershell
python -m pytest tests/test_run_research_models.py -q
python run_research_models.py --stage development --models ridge --horizons 10 --folds 0 --candidate-limit 1 --stride 20 --out analysis/phase1/smoke
```

Expected: one outer fold completes; smoke outputs contain all three targets and both feature sets. Delete only the `analysis/phase1/smoke*` outputs after inspection.

- [ ] **Step 5: Run the full development experiment**

```powershell
python run_research_models.py --stage development --models ridge lgbm --horizons 10 30 --stride 2
```

Expected: six outer folds complete, every output file is written, and no access-log entry for September evaluation is added.

- [ ] **Step 6: Record results without interpreting missing external evidence as confirmation**

Append to `NOTES.md`:

```markdown
## Phase 1 연속형 모델 (개발 14일 OOF)

- 프로토콜: nested anchored walk-forward, h10 튜닝 후 h30 재사용, 학습 stride 2.
- 출력: analysis/phase1/oof_predictions.parquet 및 요약 CSV.
- 결과 지위: 개발자료 내 표본외 탐색 결과. 9월 제한적 평가와 10월 외부검증 전에는 확증으로 표현하지 않는다.
```

Then insert actual selected candidate IDs and metric values from the generated CSV; do not copy numbers from chat.

- [ ] **Step 7: Commit**

```powershell
git add run_research_models.py tests/test_run_research_models.py NOTES.md
git commit -m "feat: run development-only hybrid prediction models"
```

---

### Task 8: Freeze and Verify Phase 1

**Files:**
- Create: `freeze_manifest.py`
- Create: `tests/test_freeze_manifest.py`
- Modify: `docs/research/evidence-registry.csv`

**Interfaces:**
- Produces: `freeze_manifest.build_manifest(root: Path, paths: Sequence[Path]) -> dict`
- Produces: `freeze_manifest.verify_manifest(path: Path) -> list[str]`
- Produces: `analysis/phase1/freeze_manifest.json`

- [ ] **Step 1: Write failing hash tests**

Create `tests/test_freeze_manifest.py`:

```python
from pathlib import Path

from freeze_manifest import build_manifest, verify_manifest, write_manifest


def test_manifest_detects_changed_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, build_manifest(tmp_path, [f]))
    assert verify_manifest(manifest) == []
    f.write_text("two", encoding="utf-8")
    assert verify_manifest(manifest) == ["a.txt"]
```

- [ ] **Step 2: Implement stable SHA-256 manifests**

The manifest must include:

- current Git commit and branch
- dirty-worktree flag
- SHA-256 for every Phase 1 Python file and test
- SHA-256 for `processed/meta.json`, `processed/pdf_weights.csv`, and generated Phase 1 outputs
- file size and modification time for the two large input ZIPs, but not full ZIP hashing
- selected candidate IDs, horizons, stride, quantile bounds, and random seed
- creation timestamp in Asia/Seoul

`verify_manifest` must return relative paths whose current hashes differ.

- [ ] **Step 3: Run tests and full verification**

```powershell
python -m pytest tests/test_freeze_manifest.py -q
python -m pytest tests -q
python freeze_manifest.py --out analysis/phase1/freeze_manifest.json
python freeze_manifest.py --verify analysis/phase1/freeze_manifest.json
git status --short
```

Expected: all tests pass, verification reports no changed files, and Git status is clean except intentionally ignored `analysis/` artifacts.

- [ ] **Step 4: Update only verifiable evidence records**

For each reported claim reproduced exactly by Phase 1, fill `code_path`, `artifact_path`, `git_commit`, `artifact_sha256`, and set `status=verified`. If the definition differs, add a new row with a new claim ID and leave the old row `missing_artifact`; never overwrite a historical claim with a different metric.

- [ ] **Step 5: Final Phase 1 commit**

```powershell
git add freeze_manifest.py tests/test_freeze_manifest.py docs/research/evidence-registry.csv
git commit -m "chore: freeze phase1 research provenance"
```

- [ ] **Step 6: Stop before evaluation-period access**

Do not set `QU_ALLOW_SEPTEMBER_EVAL=1`. Review the manifest, OOF predictions, QI increment CIs, daily signs, and consistency error before writing the Phase 2 implementation plan.

