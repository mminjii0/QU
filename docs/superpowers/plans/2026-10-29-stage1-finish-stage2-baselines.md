# 1단계 마무리 + 2단계 기준선 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** RQ1 관문을 walk-forward 로 판정하고, OFI 계산 방식을 정한 뒤, 선형·LightGBM 기준선으로 과제 A(논문 과제)·과제 B(괴리 이벤트)를 입력 묶음 G0 / G0+G1 / G0+G1+G2 별로 평가해 RQ2 관문을 판정한다.

**Architecture:** 기존 전처리(`preprocess.py`)와 분할·기준값(`dataset.py`) 위에 작은 모듈을 얹는다. `metrics.py`(지표), `rq1_gate.py`(RQ1 관문), `features.py`(1초 feature 묶음), `taskb.py`(과제 B 정답·라벨 도출), `baselines.py`(모델 생성), `run_baselines.py`(fold 루프), `rq2_gate.py`, `ofi_decision.py`. 모든 기준값은 fold 학습 날짜로만 계산하고 개발 14일만 읽는다.

**Tech Stack:** Python 3.12, pandas, numpy, scikit-learn 1.8, lightgbm(설치 필요), scipy, pytest 9

**설계 문서:** `docs/superpowers/specs/2026-10-29-research-structure-design.md`

## Global Constraints

- 작업 폴더: `${REPO_ROOT}` (git 저장소, 작업 브랜치 `stage1-baselines`). 각 과제 끝 "체크포인트"에서 테스트 통과를 확인하고 그 과제의 변경 파일만 `git add` 후 커밋한다. 데이터(zip, processed*, analysis/)는 .gitignore 로 제외돼 있다.
- 개발 날짜(`dataset.DEV`, 9/1~9/18 14일)만 읽는다. 테스트 날짜(`dataset.TEST`, 9/21~9/30)는 이 계획에서 절대 읽지 않는다.
- walk-forward fold = `dataset.WALK_FORWARD` (6개, 앞 k일 학습 → 다음 1일 검증, k = 8..13)
- 정규화·σ·β·클래스 가중치·종목 스케일은 각 fold 의 학습 날짜로만 계산한다.
- 괴리·라벨 기준 NAV = `nav_mid`. micro NAV(`nav_micro`, `micro_mid_bps`)는 입력으로만 쓴다.
- ETF 가격: 과제 A 라벨은 1초 평균 mid(`label_{h}`, 이미 전처리됨), 과제 B·RQ1 은 구간 끝 mid(`etf_mid_last`).
- 예측 구간 h = 10, 30초.
- 관문: RQ1 = 6개 fold 중 5개 이상에서 micro 오차 감소율 > max(0, 체결가 nav 오차 감소율), h 별로 판정. RQ2 = 6개 fold 중 5개 이상에서 G0+G1+G2 > G0+G1, 라벨① AUC 와 라벨② macro F1 각각 충족, 모델·h 별로 판정.
- OFI 방식 결정: LightGBM·G0+G1·과제 A·h=30 의 fold 별 macro F1 에서 Cont 방식이 6개 중 5개 이상 이기면 "cont", 아니면 "paper" 유지 (관문과 같은 기준, 결정 2026-10-29).
- 방향 적중률은 실제 값이 0 이거나 NaN 인 시점을 제외한다 (예측 0 은 오답).
- 시장가 백테스트는 이 계획 범위 밖이다.

## File Structure

| 파일 | 상태 | 책임 |
|---|---|---|
| `metrics.py` | 생성 | `hit_rate`, `class_weights` |
| `rq1_gate.py` | 생성 | fold 별 β 추정·오차 감소율, RQ1 관문 판정 |
| `features.py` | 생성 | 하루치 데이터 → G0/G1/G2 1초 feature, 묶음 선택 |
| `taskb.py` | 생성 | 과제 B 회귀 정답, fold σ, fold 이벤트, 예측값 → 라벨①점수·라벨② |
| `baselines.py` | 생성 | 선형·LightGBM 모델 생성과 학습(클래스 가중치 포함) |
| `run_baselines.py` | 생성 | fold × 묶음 × 모델 × 과제 루프, 결과 CSV |
| `rq2_gate.py` | 생성 | RQ2 관문 판정 |
| `ofi_decision.py` | 생성 | 두 OFI 방식 결과 비교 |
| `dataset.py` | 수정 | 처리 데이터 폴더를 환경변수로 바꿀 수 있게 |
| `preprocess.py` | 수정 | OFI 방식·출력 폴더를 환경변수로 |
| `fv_analysis.py` | 수정 | `SRC` 를 dataset 에서 가져오기, 적중률을 `hit_rate` 로 |
| `rq1_nav_forecast.py` | 수정 | 적중률을 `hit_rate` 로 |
| `tests/conftest.py`, `tests/test_*.py` | 생성 | 단위 테스트 |
| `NOTES.md` | 수정 | 결정·관문 결과 기록 |

---

### Task 1: 테스트 환경, 공통 지표, 적중률 정의 수정

**Files:**
- Create: `tests/conftest.py`, `metrics.py`, `tests/test_metrics.py`
- Modify: `fv_analysis.py` (`fv_metrics` 의 hit 계산), `rq1_nav_forecast.py` (hit 계산)

**Interfaces:**
- Produces: `metrics.hit_rate(pred, actual) -> float`, `metrics.class_weights(y) -> dict[class, float]`

- [ ] **Step 1: lightgbm 설치와 테스트 경로 설정**

Run: `pip install lightgbm`
Expected: `Successfully installed lightgbm-...`

`tests/conftest.py`:
```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

- [ ] **Step 2: 실패하는 테스트 작성**

`tests/test_metrics.py`:
```python
import math

from metrics import class_weights, hit_rate


def test_hit_rate_excludes_zero_actual_and_counts_zero_pred_as_miss():
    # 3번째는 실제 0 → 제외, 4번째는 예측 0 vs 실제 5 → 오답
    assert hit_rate([1, -1, 1, 0], [2, -3, 0, 5]) == 2 / 3


def test_hit_rate_ignores_nan_and_returns_nan_when_empty():
    assert hit_rate([1, float("nan")], [1, 1]) == 1.0
    assert math.isnan(hit_rate([1, 2], [0, 0]))


def test_class_weights_inverse_sqrt_sum_to_n_classes():
    w = class_weights([0] * 100 + [1] * 25)
    assert abs(w[0] - 2 / 3) < 1e-9
    assert abs(w[1] - 4 / 3) < 1e-9
    assert abs(sum(w.values()) - 2) < 1e-9
```

- [ ] **Step 3: 실패 확인**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'metrics'`)

- [ ] **Step 4: 구현**

`metrics.py`:
```python
"""공통 지표."""
import numpy as np


def hit_rate(pred, actual):
    """방향 적중률. 실제 값이 0 이거나 NaN 인 시점은 제외한다 (예측 0 은 오답)."""
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    k = np.isfinite(pred) & np.isfinite(actual) & (actual != 0)
    if not k.any():
        return float("nan")
    return float((np.sign(pred[k]) == np.sign(actual[k])).mean())


def class_weights(y):
    """논문 4.1: w_c = (C / √N_c) / Σ_i 1/√N_i. 합이 클래스 수 C 가 된다."""
    vals, counts = np.unique(np.asarray(y), return_counts=True)
    inv = 1 / np.sqrt(counts)
    w = len(vals) * inv / inv.sum()
    return dict(zip(vals.tolist(), w.tolist()))
```

- [ ] **Step 5: 통과 확인**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: `3 passed`

- [ ] **Step 6: 기존 분석의 적중률을 새 정의로 교체**

`fv_analysis.py` 상단 import 에 추가:
```python
from metrics import hit_rate
```
`fv_metrics` 안의 다음 네 줄
```python
                ok = r_fv.notna() & r_etf.notna()
                both_zero = (r_fv == 0) & (r_etf == 0)
                k = ok & ~both_zero
                row = {"date": date, "anomaly_day": int(d.anomaly_day.iloc[0]), "fv": name, "h": h,
                       "corr": r_fv[ok].corr(r_etf[ok]),
                       "hit": (np.sign(r_fv[k]) == np.sign(r_etf[k])).mean()}
```
를 다음으로 교체:
```python
                ok = r_fv.notna() & r_etf.notna()
                row = {"date": date, "anomaly_day": int(d.anomaly_day.iloc[0]), "fv": name, "h": h,
                       "corr": r_fv[ok].corr(r_etf[ok]),
                       "hit": hit_rate(r_fv[ok], r_etf[ok])}
```
docstring 의 `   - 적중률: 위 두 수익률의 부호 일치 비율 (둘 다 0 인 시점 제외)` 를 `   - 적중률: 위 두 수익률의 부호 일치 비율 (ETF 수익률이 0 인 시점 제외, metrics.hit_rate)` 로 바꾼다.

`rq1_nav_forecast.py` 상단 import 에 `from metrics import hit_rate` 를 추가하고, `main` 의
```python
                k = ~((x == 0) & (y == 0))
```
줄을 지우고
```python
                             "hit": (np.sign(x[k]) == np.sign(y[k])).mean(),
```
를
```python
                             "hit": hit_rate(x, y),
```
로 바꾼다. docstring 의 `  - 방향 적중률: sign(x) = sign(y), 둘 다 0 인 시점 제외` 를 `  - 방향 적중률: sign(x) = sign(y), 실제 y 가 0 인 시점 제외 (metrics.hit_rate)` 로 바꾼다.

- [ ] **Step 7: 다시 돌려 확인**

Run: `PYTHONIOENCODING=utf-8 python fv_analysis.py | head -20 && PYTHONIOENCODING=utf-8 python rq1_nav_forecast.py | sed -n '/\[hit\]/,/\[err_cut_raw\]/p'`
Expected: 에러 없이 표 출력. `[①] hit` 값이 이전 실행(실제 0 을 오답으로 세던 정의)과 달라진다. 수치 자체에 대한 기대값은 두지 않는다.

- [ ] **Step 8: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `3 passed`. 변경 파일: `metrics.py`, `tests/conftest.py`, `tests/test_metrics.py`, `fv_analysis.py`, `rq1_nav_forecast.py`

---

### Task 2: RQ1 walk-forward 관문

**Files:**
- Create: `rq1_gate.py`, `tests/test_rq1_gate.py`

**Interfaces:**
- Consumes: `rq1_nav_forecast.SIGNALS` (`{"micro": "nav_micro", "last": "nav", "koscom": "nav_koscom"}`), `rq1_nav_forecast.load() -> dict[str, DataFrame]`, `rq1_nav_forecast.xy(d, col, h) -> (x ndarray, y ndarray)`, `dataset.WALK_FORWARD`
- Produces: `rq1_gate.err_cut(days, train_dates, val_dates, col, h) -> float`, `rq1_gate.evaluate_folds(days, folds, horizons) -> DataFrame[fold, val_date, h, signal, err_cut]`, `rq1_gate.gate(df, min_wins=5) -> dict[int, dict(wins, n_folds, pass)]`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_rq1_gate.py`:
```python
import numpy as np
import pandas as pd

from rq1_gate import err_cut, gate


def _day(seed, n=500, h=10):
    rng = np.random.default_rng(seed)
    mid = pd.Series(100_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, n))))
    micro = mid.shift(-h)                     # 완벽한 예측: micro_t = mid_{t+h}
    return pd.DataFrame({"nav_mid": mid, "nav_micro": micro, "nav": mid, "nav_koscom": mid})


def test_err_cut_is_one_for_perfect_signal():
    days = {"d1": _day(1), "d2": _day(2)}
    assert abs(err_cut(days, ["d1"], ["d2"], "nav_micro", 10) - 1.0) < 1e-9


def test_gate_counts_micro_beating_last_and_zero():
    rows = []
    for fold, (m, l) in enumerate([(0.03, 0.01), (0.02, 0.03), (-0.01, -0.02),
                                   (0.04, 0.0), (0.05, 0.01), (0.02, 0.01)]):
        rows += [{"fold": fold, "h": 10, "signal": "micro", "err_cut": m},
                 {"fold": fold, "h": 10, "signal": "last", "err_cut": l},
                 {"fold": fold, "h": 10, "signal": "koscom", "err_cut": 0.0}]
    res = gate(pd.DataFrame(rows))
    assert res[10]["wins"] == 4        # fold1 은 체결가에 짐, fold2 는 0 보다 낮음
    assert res[10]["n_folds"] == 6
    assert res[10]["pass"] is False
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_rq1_gate.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'rq1_gate'`)

- [ ] **Step 3: 구현**

`rq1_gate.py`:
```python
"""RQ1 관문: walk-forward fold 마다 β 를 fold 학습 날짜로 추정하고, 검증일의 오차 감소율을 비교.

오차 감소율 = 1 − E[(y − βx)²] / E[y²]. x = (FV_t / midNAV_t − 1)bp, y = h초 뒤 mid NAV 수익률(bp).
mid NAV 자신은 x = 0 이라 오차 감소율 0 이 기준선이다.
관문: fold 6개 중 5개 이상에서 micro > max(0, 체결가 nav), h 별로 판정.

사용: python rq1_gate.py  → analysis/rq1_gate_folds.csv, analysis/rq1_gate_verdict.csv
"""
import numpy as np
import pandas as pd

from dataset import WALK_FORWARD
from fv_analysis import OUT
from rq1_nav_forecast import SIGNALS, load, xy

HORIZONS = (10, 30)
MIN_WINS = 5


def pooled_xy(days, dates, col, h):
    x, y = zip(*[xy(days[d], col, h) for d in dates])
    return np.concatenate(x), np.concatenate(y)


def err_cut(days, train_dates, val_dates, col, h):
    x, y = pooled_xy(days, train_dates, col, h)
    beta = (x @ y) / (x @ x)
    xv, yv = pooled_xy(days, val_dates, col, h)
    return float(1 - np.mean((yv - beta * xv) ** 2) / np.mean(yv ** 2))


def evaluate_folds(days, folds, horizons=HORIZONS):
    rows = []
    for i, f in enumerate(folds):
        for h in horizons:
            for name, col in SIGNALS.items():
                rows.append({"fold": i, "val_date": f["val"][0], "h": h, "signal": name,
                             "err_cut": err_cut(days, f["train"], f["val"], col, h)})
    return pd.DataFrame(rows)


def gate(df, min_wins=MIN_WINS):
    out = {}
    for h, g in df.groupby("h"):
        p = g.pivot(index="fold", columns="signal", values="err_cut")
        wins = int((p["micro"] > np.maximum(0.0, p["last"])).sum())
        out[int(h)] = {"wins": wins, "n_folds": int(len(p)), "pass": wins >= min_wins}
    return out


def main():
    days = load()
    df = evaluate_folds(days, WALK_FORWARD)
    df.to_csv(OUT / "rq1_gate_folds.csv", index=False)
    verdict = gate(df)
    pd.DataFrame(verdict).T.to_csv(OUT / "rq1_gate_verdict.csv")
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["h", "fold", "val_date"], columns="signal", values="err_cut").round(4).to_string())
    print("RQ1 관문:", verdict)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest tests/test_rq1_gate.py -q`
Expected: `2 passed`

- [ ] **Step 5: 실제 데이터로 관문 판정**

Run: `PYTHONIOENCODING=utf-8 python rq1_gate.py`
Expected: fold 6개 × h 2개 표와 `RQ1 관문: {10: {...}, 30: {...}}` 출력. `analysis/rq1_gate_folds.csv`, `analysis/rq1_gate_verdict.csv` 생성. 결과(통과/실패와 wins)를 Task 8 에서 기록하기 위해 그대로 둔다.

- [ ] **Step 6: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `5 passed`. 변경 파일: `rq1_gate.py`, `tests/test_rq1_gate.py`

---

### Task 3: 처리 데이터 폴더·OFI 방식을 환경변수로

**Files:**
- Modify: `dataset.py` (`SRC` 정의), `preprocess.py` (`OUT`, `OFI_VARIANT` 정의), `fv_analysis.py` (`SRC` 정의)
- Create: `tests/test_config.py`

**Interfaces:**
- Produces: 환경변수 `QU_PROCESSED_DIR`(처리 데이터 폴더, 기본 `<QU>/processed`), `QU_OFI_VARIANT`(`paper` 기본 / `cont`). `fv_analysis.SRC is dataset.SRC`.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_config.py`:
```python
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code, env_extra):
    env = {**os.environ, **env_extra}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_preprocess_reads_env():
    code = "import preprocess as P; print(P.OUT.name, P.OFI_VARIANT)"
    assert _run(code, {"QU_PROCESSED_DIR": str(ROOT / "processed_x"), "QU_OFI_VARIANT": "cont"}) == "processed_x cont"


def test_fv_analysis_uses_dataset_src():
    code = "import dataset, fv_analysis; print(fv_analysis.SRC == dataset.SRC)"
    assert _run(code, {}) == "True"
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_config.py -q`
Expected: FAIL (첫 테스트: 출력이 `processed paper`)

- [ ] **Step 3: 구현**

`preprocess.py`: `import io` 위에 `import os` 를 추가하고,
```python
OUT = ROOT / "processed"
```
를
```python
OUT = Path(os.environ.get("QU_PROCESSED_DIR", ROOT / "processed"))
```
로,
```python
OFI_VARIANT = "paper"
```
를
```python
OFI_VARIANT = os.environ.get("QU_OFI_VARIANT", "paper")
```
로 바꾼다.

`dataset.py`: `import json` 아래에 `import os` 를 추가하고,
```python
SRC = ROOT / "processed"
```
를
```python
SRC = Path(os.environ.get("QU_PROCESSED_DIR", ROOT / "processed"))
```
로 바꾼다.

`fv_analysis.py`:
```python
from dataset import DEV, TRAIN, VAL
```
를
```python
from dataset import DEV, SRC, TRAIN, VAL
```
로 바꾸고,
```python
SRC = ROOT / "processed"
```
줄을 지운다.

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest tests/test_config.py -q`
Expected: `2 passed`

- [ ] **Step 5: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `7 passed`. 변경 파일: `preprocess.py`, `dataset.py`, `fv_analysis.py`, `tests/test_config.py`

---

### Task 4: 1초 feature 묶음 (G0 / G1 / G2)

**Files:**
- Create: `features.py`, `tests/test_features.py`

**Interfaces:**
- Consumes: `dataset.STOCKS` (6자리 종목코드 리스트), `dataset.add_features(df, scales)` 를 거친 하루치 DataFrame (컬럼 `etf_ofi_1..5`, `etf_qi`, `etf_spread_bps`, `etf_trade_imb`, `etf_lp_share`, `{tk}_ofi_1..5`, `{tk}_qi`, `wsum_ofi_1`, `wsum_qi`, `micro_mid_bps`), 같은 날의 평소 대비 괴리 Series `dev`(`fv_analysis.all_deviations(...)[date]`)
- Produces: `features.build_day(df, dev) -> DataFrame(float32, 컬럼 접두어 "G0__", "G1__", "G2__")` (LightGBM 은 feature 이름의 `:` 등 JSON 특수문자를 거부하므로 `__` 사용), `features.select(X, groups: str) -> DataFrame` (`groups` 는 `"G0"`, `"G0+G1"`, `"G0+G1+G2"`)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_features.py`:
```python
import numpy as np
import pandas as pd

from dataset import STOCKS
from features import build_day, select


def _fake_day(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"etf_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
    cols |= {"etf_qi": rng.uniform(-1, 1, n), "etf_spread_bps": rng.uniform(1, 5, n),
             "etf_trade_imb": rng.normal(size=n), "etf_lp_share": rng.uniform(0, 1, n),
             "wsum_ofi_1": rng.normal(size=n), "wsum_qi": rng.normal(size=n),
             "micro_mid_bps": rng.normal(size=n)}
    for tk in STOCKS:
        cols |= {f"{tk}_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
        cols[f"{tk}_qi"] = rng.uniform(-1, 1, n)
    idx = pd.date_range("2026-09-01 09:05", periods=n, freq="s")
    return pd.DataFrame(cols, index=idx), pd.Series(rng.normal(size=n), index=idx)


def test_no_lookahead():
    df, dev = _fake_day()
    x1 = build_day(df, dev)
    df2, dev2 = df.copy(), dev.copy()
    df2.iloc[100:] = 999.0
    dev2.iloc[100:] = 999.0
    x2 = build_day(df2, dev2)
    pd.testing.assert_frame_equal(x1.iloc[:100], x2.iloc[:100])


def test_groups_and_select():
    df, dev = _fake_day()
    x = build_day(df, dev)
    assert x.dtypes.eq("float32").all() and not x.isna().any().any()
    assert set(c.split("__")[0] for c in x.columns) == {"G0", "G1", "G2"}
    g01 = select(x, "G0+G1")
    assert all(c.startswith(("G0__", "G1__")) for c in g01.columns)
    assert "G2__micro_mid_bps" in select(x, "G0+G1+G2").columns
    assert f"G1__{STOCKS[0]}_ofi_1_r30" in g01.columns
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_features.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'features'`)

- [ ] **Step 3: 구현**

`features.py`:
```python
"""기준선 모델용 1초 feature. 모든 값은 t 시점까지의 과거만 사용한다.

G0 기본: ETF 평소 대비 괴리 이력, ETF OFI·QI·스프레드·체결 불균형·LP 비중
G1 구성종목 OFI: 종목별 OFI 1~5 (최근 5·30초 합), 비중 가중 합
G2 QI: 종목별 QI, 비중 가중 QI, micro − mid NAV 차이
입력 df 는 dataset.add_features 를 거쳐 그날 PDF 밖 종목이 0 으로 가려져 있어야 한다.
"""
import pandas as pd

from dataset import STOCKS

WINDOWS = (5, 30)
LEVELS = range(1, 6)


def _rsum(s, w):
    return s.rolling(w, min_periods=1).sum()


def group_g0(df, dev):
    f = {"dev": dev, "dev_s3": dev.rolling(3, min_periods=1).mean(),
         "dev_d5": dev - dev.shift(5), "dev_d30": dev - dev.shift(30),
         "etf_qi": df.etf_qi, "etf_spread_bps": df.etf_spread_bps, "etf_lp_share": df.etf_lp_share}
    for w in WINDOWS:
        for i in LEVELS:
            f[f"etf_ofi_{i}_r{w}"] = _rsum(df[f"etf_ofi_{i}"], w)
        f[f"etf_trade_imb_r{w}"] = _rsum(df.etf_trade_imb, w)
    return pd.DataFrame(f)


def group_g1(df):
    f = {}
    for w in WINDOWS:
        for tk in STOCKS:
            for i in LEVELS:
                f[f"{tk}_ofi_{i}_r{w}"] = _rsum(df[f"{tk}_ofi_{i}"], w)
        f[f"wsum_ofi_1_r{w}"] = _rsum(df.wsum_ofi_1, w)
    return pd.DataFrame(f)


def group_g2(df):
    f = {f"{tk}_qi": df[f"{tk}_qi"] for tk in STOCKS}
    f["wsum_qi"] = df.wsum_qi
    f["micro_mid_bps"] = df.micro_mid_bps
    f["micro_mid_bps_d5"] = df.micro_mid_bps - df.micro_mid_bps.shift(5)
    return pd.DataFrame(f)


def build_day(df, dev):
    parts = [group_g0(df, dev).add_prefix("G0__"), group_g1(df).add_prefix("G1__"), group_g2(df).add_prefix("G2__")]
    return pd.concat(parts, axis=1).fillna(0.0).astype("float32")


def select(X, groups):
    keep = tuple(g + "__" for g in groups.split("+"))
    return X.loc[:, [c for c in X.columns if c.startswith(keep)]]
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest tests/test_features.py -q`
Expected: `2 passed`

- [ ] **Step 5: 실제 하루치로 확인**

Run:
```bash
PYTHONIOENCODING=utf-8 python -c "
import dataset as D, features as F
from fv_analysis import all_deviations
raw = D.load_days(D.TRAIN[:2]); devs = all_deviations(raw, 'nav_mid')
X = F.build_day(D.add_features(raw[D.TRAIN[1]], D.stock_scales(D.TRAIN[:1])), devs[D.TRAIN[1]])
print(X.shape, {g: F.select(X, g).shape[1] for g in ['G0','G0+G1','G0+G1+G2']})"
```
Expected: `(22501, N)` 과 묶음별 컬럼 수(G0 < G0+G1 < G0+G1+G2) 출력, 에러 없음.

- [ ] **Step 6: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `9 passed`. 변경 파일: `features.py`, `tests/test_features.py`

---

### Task 5: 과제 B 정답·이벤트·라벨 도출

**Files:**
- Create: `taskb.py`, `tests/test_taskb.py`

**Interfaces:**
- Consumes: `event_labels.label_events(days, devs, sigma, fv_col)` (반환 컬럼 `date, time, anomaly_day, sign, smooth_bps, dev_bps, label1_{h}, label2_{h}, etf_contrib_{h}, nav_contrib_{h}`, h ∈ 5·10·30), `event_labels.SMOOTH`, `event_labels.L2`, `fv_analysis.all_deviations(days, fv_col)`
- Produces: `taskb.REF = "nav_mid"`, `taskb.ETF = "etf_mid_last"`, `taskb.targets(df, h) -> (r_etf_bp Series, r_nav_bp Series)`, `taskb.fold_sigma(devs, train_dates) -> float`, `taskb.fold_events(days, devs, sigma, dates) -> DataFrame`, `taskb.derive(dev_t, sign, r_etf, r_nav) -> (score1 ndarray, label2 ndarray[str])`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_taskb.py`:
```python
import numpy as np
import pandas as pd

from fv_analysis import all_deviations
from taskb import derive, fold_events, fold_sigma, targets


def _day(seed, n=4000):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-09-01 09:05", periods=n, freq="s")
    nav = 100_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    gap = np.convolve(rng.normal(0, 4e-4, n), np.ones(20) / 20, mode="same")   # 느리게 움직이는 괴리
    etf = nav * (1 + gap)
    return pd.DataFrame({"etf_mid_last": etf, "nav_mid": nav, "anomaly_day": 0}, index=idx)


def test_derive_reproduces_event_labels_with_true_returns():
    days = {"d1": _day(1), "d2": _day(2)}
    devs = all_deviations(days, "nav_mid")
    sigma = fold_sigma(devs, ["d1"])
    ev = fold_events(days, devs, sigma, ["d2"])
    assert len(ev) > 5
    for h in (10, 30):
        evh = ev.dropna(subset=[f"label2_{h}"])
        r_etf, r_nav = targets(days["d2"], h)
        pos = days["d2"].index.get_indexer(pd.to_datetime(evh.time))
        _, lab2 = derive(evh.dev_bps, evh.sign, r_etf.iloc[pos], r_nav.iloc[pos])
        assert (lab2 == evh[f"label2_{h}"].to_numpy()).all()


def test_derive_score_prefers_smaller_remaining_gap():
    s1, lab = derive([8.0, 8.0], [1, 1], [-8.0, 0.0], [0.0, 0.0])   # 첫 번째: ETF 가 괴리를 다 닫음
    assert s1[0] > s1[1]
    assert list(lab) == ["ETF 이동", "안 닫힘"]
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_taskb.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'taskb'`)

- [ ] **Step 3: 구현**

`taskb.py`:
```python
"""과제 B: 괴리 이벤트에서 라벨①(붙음)·라벨②(누가 닫나)를 두 수익률 예측으로부터 도출.

학습: 매 1초 시점에서 h초 뒤 ETF 수익률(r_etf)과 mid NAV 수익률(r_nav)을 bp 로 회귀.
평가: fold 검증일의 2σ 이벤트 시점에서 예측값으로
  라벨① 점수 = −|dev_t + r_etf − r_nav|  (남을 괴리가 작을수록 붙을 가능성 큼)
  라벨②       = event_labels.label_events 와 같은 규칙 (e = −s·r_etf, n = s·r_nav, C = e + n)
"""
import numpy as np
import pandas as pd

from event_labels import L2, SMOOTH, label_events

REF = "nav_mid"
ETF = "etf_mid_last"
__all__ = ["L2", "REF", "ETF", "targets", "fold_sigma", "fold_events", "derive"]


def targets(df, h):
    r_etf = (df[ETF].shift(-h) / df[ETF] - 1) * 1e4
    r_nav = (df[REF].shift(-h) / df[REF] - 1) * 1e4
    return r_etf, r_nav


def fold_sigma(devs, train_dates):
    return float(pd.concat([devs[d].rolling(SMOOTH, min_periods=1).mean() for d in train_dates]).std())


def fold_events(days, devs, sigma, dates):
    return label_events({d: days[d] for d in dates}, devs, sigma, fv_col=REF)


def derive(dev_t, sign, r_etf, r_nav):
    dev_t, sign, r_etf, r_nav = (np.asarray(a, float) for a in (dev_t, sign, r_etf, r_nav))
    score1 = -np.abs(dev_t + r_etf - r_nav)
    e, n = -sign * r_etf, sign * r_nav
    c = e + n
    label2 = np.where(c < np.abs(dev_t) / 2, "안 닫힘",
                      np.where(e >= 2 / 3 * c, "ETF 이동",
                               np.where(n >= 2 / 3 * c, "NAV 이동", "둘 다")))
    return score1, label2
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest tests/test_taskb.py -q`
Expected: `2 passed`

- [ ] **Step 5: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `11 passed`. 변경 파일: `taskb.py`, `tests/test_taskb.py`

---

### Task 6: 기준선 모델과 fold 루프

**Files:**
- Create: `baselines.py`, `run_baselines.py`, `rq2_gate.py`, `tests/test_baselines.py`, `tests/test_rq2_gate.py`

**Interfaces:**
- Consumes: `metrics.class_weights`, `features.build_day`, `features.select`, `taskb.*`, `dataset.DEV`, `dataset.WALK_FORWARD`, `dataset.load_days`, `dataset.stock_scales`, `dataset.add_features`, `fv_analysis.all_deviations`, `fv_analysis.OUT`
- Produces: `baselines.make_model(name: "linear"|"lgbm", kind: "clf"|"reg")`, `baselines.fit(model, X, y, kind) -> model`; `run_baselines.main(argv) -> DataFrame[fold, val_date, task, h, group, model, metric, value, n]` 와 `analysis/{out}_folds.csv`, `analysis/{out}_summary.csv`; `rq2_gate.gate(res, model, h, min_wins=5) -> dict(wins_auc, wins_f1, n_folds, pass)`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_baselines.py`:
```python
import numpy as np

from baselines import fit, make_model


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype("float32")
    y_clf = np.digitize(X[:, 0], [-0.5, 0.5])          # 0/1/2, 첫 feature 로 결정
    y_reg = 3 * X[:, 1] + rng.normal(0, 0.1, n)
    return X, y_clf, y_reg


def test_classifiers_learn_simple_rule():
    X, y, _ = _data()
    for name in ("linear", "lgbm"):
        m = fit(make_model(name, "clf"), X[:2000], y[:2000], "clf")
        assert (m.predict(X[2000:]) == y[2000:]).mean() > 0.85, name


def test_regressors_learn_simple_rule():
    X, _, y = _data()
    for name in ("linear", "lgbm"):
        m = fit(make_model(name, "reg"), X[:2000], y[:2000], "reg")
        assert np.corrcoef(m.predict(X[2000:]), y[2000:])[0, 1] > 0.95, name
```

`tests/test_rq2_gate.py`:
```python
import pandas as pd

from rq2_gate import gate


def test_gate_requires_both_metrics():
    rows = []
    for fold in range(6):
        for metric, (base, qi) in {"label1_auc": (0.60, 0.62), "label2_macro_f1": (0.30, 0.29 if fold < 2 else 0.31)}.items():
            rows += [{"task": "B", "model": "lgbm", "h": 30, "fold": fold, "metric": metric, "group": "G0+G1", "value": base},
                     {"task": "B", "model": "lgbm", "h": 30, "fold": fold, "metric": metric, "group": "G0+G1+G2", "value": qi}]
    res = gate(pd.DataFrame(rows), "lgbm", 30)
    assert res == {"wins_auc": 6, "wins_f1": 4, "n_folds": 6, "pass": False}
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_baselines.py tests/test_rq2_gate.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'baselines'` / `'rq2_gate'`)

- [ ] **Step 3: 모델 모듈 구현**

`baselines.py`:
```python
"""기준선 모델: 선형(분류 = 로지스틱, 회귀 = Ridge) 과 LightGBM. 분류는 논문 4.1 클래스 가중치."""
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import class_weights

LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.5,
                   subsample=0.8, subsample_freq=1, min_child_samples=200, random_state=0, n_jobs=8, verbose=-1)


def make_model(name, kind):
    if name == "linear":
        est = LogisticRegression(max_iter=2000) if kind == "clf" else Ridge(alpha=1.0)
        return make_pipeline(StandardScaler(), est)     # 스케일러는 fold 학습 데이터로만 fit
    if name == "lgbm":
        return (LGBMClassifier if kind == "clf" else LGBMRegressor)(**LGBM_PARAMS)
    raise ValueError(f"unknown model {name}")


def fit(model, X, y, kind):
    if kind != "clf":
        return model.fit(X, y)
    w = class_weights(y)
    sw = np.array([w[v] for v in np.asarray(y).tolist()])
    if hasattr(model, "named_steps"):
        return model.fit(X, y, logisticregression__sample_weight=sw)
    return model.fit(X, y, sample_weight=sw)
```

- [ ] **Step 4: RQ2 관문 모듈 구현**

`rq2_gate.py`:
```python
"""RQ2 관문: 과제 B 에서 G0+G1+G2 가 G0+G1 보다 fold 6개 중 5개 이상 우위 (라벨① AUC, 라벨② macro F1 각각).

사용: python rq2_gate.py [out 이름, 기본 baselines]  → analysis/{out}_rq2_verdict.csv
"""
import sys

import pandas as pd

from fv_analysis import OUT

MIN_WINS = 5


def gate(res, model, h, min_wins=MIN_WINS):
    sub = res[(res.task == "B") & (res.model == model) & (res.h == h)]
    wins = {}
    for metric in ("label1_auc", "label2_macro_f1"):
        p = sub[sub.metric == metric].pivot(index="fold", columns="group", values="value")
        wins[metric] = int((p["G0+G1+G2"] > p["G0+G1"]).sum())   # NaN 비교는 우위 아님
    return {"wins_auc": wins["label1_auc"], "wins_f1": wins["label2_macro_f1"], "n_folds": int(len(p)),
            "pass": wins["label1_auc"] >= min_wins and wins["label2_macro_f1"] >= min_wins}


def main(out="baselines"):
    res = pd.read_csv(OUT / f"{out}_folds.csv")
    rows = [{"model": m, "h": h, **gate(res, m, h)}
            for m in sorted(res.model.unique()) for h in sorted(res[res.task == "B"].h.unique())]
    verdict = pd.DataFrame(rows)
    verdict.to_csv(OUT / f"{out}_rq2_verdict.csv", index=False)
    print(verdict.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
```

- [ ] **Step 5: 단위 테스트 통과 확인**

Run: `python -m pytest tests/test_baselines.py tests/test_rq2_gate.py -q`
Expected: `3 passed`

- [ ] **Step 6: fold 루프 구현**

`run_baselines.py`:
```python
"""기준선(선형·LightGBM) × 입력 묶음(G0 / G0+G1 / G0+G1+G2) × 과제 A·B, walk-forward fold.

과제 A: 매 1초, label_{h} (1초 평균 mid, δ=2bp) 3분류 → 검증일 전체 macro F1
과제 B: 매 1초, h초 뒤 ETF·mid NAV 수익률 회귀 → 검증일 2σ 이벤트에서 라벨① AUC, 라벨② macro F1
fold 마다 종목 스케일·σ·정규화(파이프라인)는 그 fold 의 학습 날짜로만 계산. 개발 14일만 읽는다.

사용 예: python run_baselines.py --out baselines
        python run_baselines.py --folds 0 --models linear --horizons 10 --stride 20 --out smoke
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import dataset as D
from baselines import fit, make_model
from features import build_day, select
from fv_analysis import OUT, all_deviations
from taskb import L2, REF, derive, fold_events, fold_sigma, targets

GROUPS = ("G0", "G0+G1", "G0+G1+G2")


def run_task_a(X, raw, train, val, groups, models, horizons, stride):
    rows = []
    for h in horizons:
        lab = f"label_{h}"
        ytr = pd.concat([raw[d][lab] for d in train])
        idx = np.flatnonzero(ytr.notna().to_numpy())[::stride]
        Xtr_all = pd.concat([X[d] for d in train])
        yv = raw[val][lab]
        mv = yv.notna().to_numpy()
        for g in groups:
            Xtr, Xv = select(Xtr_all, g).iloc[idx], select(X[val], g)[mv]
            for name in models:
                model = fit(make_model(name, "clf"), Xtr, ytr.iloc[idx].astype(int).to_numpy(), "clf")
                f1 = f1_score(yv[mv].astype(int), model.predict(Xv), average="macro")
                rows.append({"task": "A", "h": h, "group": g, "model": name, "metric": "macro_f1",
                             "value": f1, "n": int(mv.sum())})
    return rows


def run_task_b(X, raw, devs, train, val, groups, models, horizons, stride):
    sigma = fold_sigma(devs, train)
    ev = fold_events(raw, devs, sigma, [val])
    rows = []
    for h in horizons:
        tr = [targets(raw[d], h) for d in train]
        r_etf, r_nav = pd.concat([t[0] for t in tr]), pd.concat([t[1] for t in tr])
        idx = np.flatnonzero((r_etf.notna() & r_nav.notna()).to_numpy())[::stride]
        evh = ev.dropna(subset=[f"label2_{h}"]) if len(ev) else ev
        if len(evh) == 0:          # 검증일에 이벤트가 없으면 이 h 는 건너뜀
            continue
        pos = raw[val].index.get_indexer(pd.to_datetime(evh.time))
        y1 = evh[f"label1_{h}"].astype(int).to_numpy()
        y2 = evh[f"label2_{h}"].to_numpy()
        Xtr_all = pd.concat([X[d] for d in train])
        for g in groups:
            Xtr, Xev = select(Xtr_all, g).iloc[idx], select(X[val], g).iloc[pos]
            for name in models:
                pe = fit(make_model(name, "reg"), Xtr, r_etf.iloc[idx].to_numpy(), "reg").predict(Xev)
                pn = fit(make_model(name, "reg"), Xtr, r_nav.iloc[idx].to_numpy(), "reg").predict(Xev)
                s1, l2 = derive(evh.dev_bps, evh.sign, pe, pn)
                auc = roc_auc_score(y1, s1) if len(set(y1)) == 2 else np.nan
                f1 = f1_score(y2, l2, labels=L2, average="macro", zero_division=0)
                base = {"task": "B", "h": h, "group": g, "model": name, "n": len(evh), "sigma": sigma}
                rows += [base | {"metric": "label1_auc", "value": auc},
                         base | {"metric": "label2_macro_f1", "value": f1}]
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["A", "B"])
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--models", nargs="+", default=["linear", "lgbm"])
    p.add_argument("--horizons", nargs="+", type=int, default=[10, 30])
    p.add_argument("--folds", nargs="*", type=int, default=None, help="walk-forward fold 번호 (기본 전체)")
    p.add_argument("--stride", type=int, default=2, help="학습 표본을 몇 초마다 쓸지 (검증은 전부)")
    p.add_argument("--out", default="baselines")
    a = p.parse_args(argv)

    raw = D.load_days(D.DEV)
    devs = all_deviations(raw, REF)
    folds = list(enumerate(D.WALK_FORWARD))
    if a.folds is not None:
        folds = [folds[i] for i in a.folds]

    rows = []
    for i, f in folds:
        train, val = f["train"], f["val"][0]
        scales = D.stock_scales(train)
        X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
        tag = {"fold": i, "val_date": val}
        if "A" in a.tasks:
            rows += [r | tag for r in run_task_a(X, raw, train, val, a.groups, a.models, a.horizons, a.stride)]
        if "B" in a.tasks:
            rows += [r | tag for r in run_task_b(X, raw, devs, train, val, a.groups, a.models, a.horizons, a.stride)]
        print(f"fold {i} (검증 {val}) 완료", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"{a.out}_folds.csv", index=False)
    summary = res.groupby(["task", "h", "metric", "model", "group"]).value.agg(["mean", "std", "count"])
    summary.to_csv(OUT / f"{a.out}_summary.csv")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    return res


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: 작은 설정으로 실데이터 스모크 실행**

Run: `PYTHONIOENCODING=utf-8 python run_baselines.py --folds 0 --models linear --horizons 10 --stride 20 --out smoke`
Expected: `fold 0 (검증 20260911) 완료` 와 summary 표 출력. `analysis/smoke_folds.csv` 에 과제 A 3행(묶음별 macro_f1) + 과제 B 6행(묶음별 label1_auc·label2_macro_f1) = 9행. macro_f1·label2_macro_f1 은 숫자여야 한다. label1_auc 는 검증일 이벤트에 붙음/안 붙음이 모두 있을 때만 계산되고, 한 클래스뿐이면 NaN 이다.

Run: `PYTHONIOENCODING=utf-8 python -c "import pandas as pd; d=pd.read_csv('analysis/smoke_folds.csv'); print(len(d)); print(d[['task','group','metric','value']])"`
Expected: `9` 와 표.

- [ ] **Step 8: 스모크 결과 정리와 체크포인트**

Run: `rm analysis/smoke_folds.csv analysis/smoke_summary.csv && python -m pytest tests -q`
Expected: `14 passed`. 변경 파일: `baselines.py`, `run_baselines.py`, `rq2_gate.py`, `tests/test_baselines.py`, `tests/test_rq2_gate.py`

---

### Task 7: OFI 방식 결정 (논문 vs Cont)

**Files:**
- Create: `ofi_decision.py`, `tests/test_ofi_decision.py`
- Modify (조건부): `preprocess.py` 의 `OFI_VARIANT` 기본값

**Interfaces:**
- Consumes: Task 3 의 환경변수, `run_baselines.py` CLI
- Produces: `ofi_decision.decide(paper: DataFrame, cont: DataFrame, min_wins=5) -> dict(cont_wins, n_folds, choice)`, `analysis/ofi_decision.csv`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_ofi_decision.py`:
```python
import pandas as pd

from ofi_decision import decide


def _res(values):
    return pd.DataFrame({"fold": range(len(values)), "task": "A", "metric": "macro_f1", "value": values})


def test_decide_cont_needs_five_wins():
    paper = _res([0.40] * 6)
    assert decide(paper, _res([0.41, 0.41, 0.41, 0.41, 0.41, 0.39]))["choice"] == "cont"
    assert decide(paper, _res([0.41, 0.41, 0.41, 0.41, 0.39, 0.39]))["choice"] == "paper"
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_ofi_decision.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'ofi_decision'`)

- [ ] **Step 3: 구현**

`ofi_decision.py`:
```python
"""OFI 방식 결정: LightGBM·G0+G1·과제 A·h=30 의 fold 별 macro F1 비교. Cont 가 6개 중 5개 이상 이기면 cont.

사용: python ofi_decision.py  (analysis/ofi_paper_folds.csv, analysis/ofi_cont_folds.csv 필요)
"""
import pandas as pd

from fv_analysis import OUT

MIN_WINS = 5


def _f1(res):
    return res[(res.task == "A") & (res.metric == "macro_f1")].set_index("fold").value.sort_index()


def decide(paper, cont, min_wins=MIN_WINS):
    a, b = _f1(paper), _f1(cont)
    wins = int((b > a).sum())
    return {"cont_wins": wins, "n_folds": int(len(a)), "choice": "cont" if wins >= min_wins else "paper"}


def main():
    paper = pd.read_csv(OUT / "ofi_paper_folds.csv")
    cont = pd.read_csv(OUT / "ofi_cont_folds.csv")
    d = decide(paper, cont)
    pd.DataFrame([d | {"paper_mean_f1": _f1(paper).mean(), "cont_mean_f1": _f1(cont).mean()}]).to_csv(
        OUT / "ofi_decision.csv", index=False)
    print(d)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest tests/test_ofi_decision.py -q`
Expected: `1 passed`

- [ ] **Step 5: Cont 방식으로 전처리 (별도 폴더)**

Run (QU 폴더에서, 상대경로 사용 — Git Bash 의 절대경로 변환을 피함): `QU_PROCESSED_DIR=processed_cont QU_OFI_VARIANT=cont PYTHONIOENCODING=utf-8 python preprocess.py | tail -3`
Expected: 약 2분 뒤 표 출력, `processed_cont/` 에 20개 parquet 생성. (기본 `processed/` 는 건드리지 않음)

- [ ] **Step 6: 두 방식으로 같은 비교 실행**

Run:
```bash
PYTHONIOENCODING=utf-8 python run_baselines.py --tasks A --groups G0+G1 --models lgbm --horizons 30 --out ofi_paper
QU_PROCESSED_DIR=processed_cont PYTHONIOENCODING=utf-8 python run_baselines.py --tasks A --groups G0+G1 --models lgbm --horizons 30 --out ofi_cont
PYTHONIOENCODING=utf-8 python ofi_decision.py
```
Expected: 각각 fold 6개 완료 로그, 마지막에 `{'cont_wins': k, 'n_folds': 6, 'choice': 'paper' 또는 'cont'}`.

- [ ] **Step 7: 결정 반영**

`choice == "paper"` 이면: 코드 변경 없음. `rm -r processed_cont` 로 임시 폴더를 지운다.

`choice == "cont"` 이면: `preprocess.py` 의
```python
OFI_VARIANT = os.environ.get("QU_OFI_VARIANT", "paper")
```
를
```python
OFI_VARIANT = os.environ.get("QU_OFI_VARIANT", "cont")   # walk-forward 결정 (analysis/ofi_decision.csv)
```
로 바꾸고, 다음을 실행한다:
```bash
rm -r processed_cont
PYTHONIOENCODING=utf-8 python preprocess.py | tail -3
PYTHONIOENCODING=utf-8 python dataset.py
```
Expected: 에러 없이 완료, `processed/meta.json` 의 `"ofi_variant"` 가 `"cont"`.

- [ ] **Step 8: 체크포인트**

Run: `python -m pytest tests -q`
Expected: `15 passed`. 변경 파일: `ofi_decision.py`, `tests/test_ofi_decision.py`, (cont 선택 시) `preprocess.py`

---

### Task 8: 기준선 전체 실행, 관문 판정, 기록

**Files:**
- Modify: `NOTES.md` (결과 기록 절 추가)

**Interfaces:**
- Consumes: Task 2 의 `analysis/rq1_gate_verdict.csv`, Task 6 의 `run_baselines.py`·`rq2_gate.py`, Task 7 의 `analysis/ofi_decision.csv`

- [ ] **Step 1: 전체 기준선 실행 (백그라운드, 1~2시간 예상)**

Run: `PYTHONIOENCODING=utf-8 python run_baselines.py --out baselines > analysis/baselines_log.txt 2>&1`
Expected: `analysis/baselines_log.txt` 에 `fold 0 … fold 5 완료`, `analysis/baselines_folds.csv` 가 6 fold × (과제 A 2h×3묶음×2모델 = 12행 + 과제 B 2h×3묶음×2모델×2지표 = 24행) = 216행.

Run: `PYTHONIOENCODING=utf-8 python -c "import pandas as pd; print(len(pd.read_csv('analysis/baselines_folds.csv')))"`
Expected: `216`

- [ ] **Step 2: RQ2 관문 판정**

Run: `PYTHONIOENCODING=utf-8 python rq2_gate.py baselines`
Expected: model(linear, lgbm) × h(10, 30) 4행 표 (`wins_auc, wins_f1, n_folds, pass`), `analysis/baselines_rq2_verdict.csv` 생성.

- [ ] **Step 3: 결과 표 뽑기**

Run:
```bash
PYTHONIOENCODING=utf-8 python -c "
import pandas as pd
s = pd.read_csv('analysis/baselines_summary.csv')
print(s.pivot_table(index=['task','metric','h','model'], columns='group', values='mean').round(4).to_string())
print(pd.read_csv('analysis/rq1_gate_verdict.csv').to_string())
print(pd.read_csv('analysis/ofi_decision.csv').to_string())"
```
Expected: 과제·지표·h·모델별로 G0 / G0+G1 / G0+G1+G2 평균 표, RQ1 관문, OFI 결정 출력.

- [ ] **Step 4: NOTES.md 에 기록**

`NOTES.md` 맨 끝에 아래 절을 추가하고, `<...>` 자리에 Step 2·3 출력의 실제 값을 옮겨 적는다 (각 항목은 위 명령 출력에 그대로 있는 숫자다):
```markdown
## 1단계·2단계 기준선 결과 (개발 14일 walk-forward 6 fold, 테스트 미사용)

- OFI 방식: <ofi_decision.csv 의 choice> (Cont 승 <cont_wins>/6, 평균 macro F1 paper <paper_mean_f1> / cont <cont_mean_f1>)
- RQ1 관문 (micro 오차 감소율 > max(0, 체결가)): h=10 <wins>/6 <통과|실패>, h=30 <wins>/6 <통과|실패>
- RQ2 관문 (G0+G1+G2 > G0+G1, AUC·F1 각각 5/6 이상):
  - linear h=10 AUC <wins_auc>/6, F1 <wins_f1>/6 → <통과|실패>
  - linear h=30 AUC <wins_auc>/6, F1 <wins_f1>/6 → <통과|실패>
  - lgbm h=10 AUC <wins_auc>/6, F1 <wins_f1>/6 → <통과|실패>
  - lgbm h=30 AUC <wins_auc>/6, F1 <wins_f1>/6 → <통과|실패>
- 원자료: analysis/rq1_gate_folds.csv, analysis/baselines_folds.csv, analysis/baselines_summary.csv
```
`## 미정` 절의 `- OFI 방식 ... walk-forward 로 결정 예정` 줄은 지운다 (위에서 확정).

- [ ] **Step 5: 최종 체크포인트**

Run: `python -m pytest tests -q`
Expected: `15 passed`. 변경 파일: `NOTES.md`. 산출물: `analysis/rq1_gate_*.csv`, `analysis/ofi_*.csv`, `analysis/baselines_*.csv`, `analysis/baselines_log.txt`
