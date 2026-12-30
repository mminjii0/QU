"""100ms 입력과 기존 1초 입력(processed/)이 같은 정의인지 정수초 지점에서 확인한다.

상태 변수(가격·NAV·괴리·QI·호가 폭 등): 정수초 격자점의 값이 1초 판의 같은 시각 값과 같아야 한다.
흐름 변수(OFI·체결 불균형·거래량·호가 수): 정수초 t 에서 끝나는 10개 구간 (t-1, t] 의 합이 1초 판 값과 같아야 한다.
첫 1초(09:05:00)는 1초 판이 격자 이전 이벤트까지 한 구간으로 묶고 있어 비교에서 뺀다.
사용: python d1/validate_fine_grid.py <100ms 폴더> <날짜> [<날짜> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINE = Path(sys.argv[1])
DATES = sys.argv[2:]
assert all(d <= "20260918" for d in DATES), "평가 구간 접근 금지"
STATE_SUFFIX = ("qi", "spread_bps", "mid_last", "micro", "last")
FLOW_SUFFIX = ("ofi_1", "ofi_2", "ofi_3", "ofi_4", "ofi_5", "n_quote", "trade_imb", "volume")
GLOBAL_STATE = ("nav", "nav_mid", "nav_micro", "nav_koscom", "premium_bps", "micro_mid_bps")

bad = False
for date in DATES:
    f = pd.read_parquet(FINE / f"{date}.parquet")
    s = pd.read_parquet(ROOT / "processed" / f"{date}.parquet")
    steps = int(round(pd.Timedelta("1s") / (f.index[1] - f.index[0])))
    whole = f.iloc[::steps]                                  # 09:05:00, 09:05:01, ... (격자가 정수초에서 시작)
    assert whole.index.equals(s.index), f"{date}: 정수초 격자가 1초 판과 다름"
    rows = whole.index[1:]                                   # 첫 1초 제외
    res = []
    cols_state = [c for c in f.columns if c.endswith(STATE_SUFFIX) and c in s.columns] + [c for c in GLOBAL_STATE if c in f.columns]
    for c in cols_state:
        a, b = whole.loc[rows, c].to_numpy(float), s.loc[rows, c].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
        diff = np.abs(a[both] - b[both])
        res.append((c, "상태", float(diff.max()) if len(diff) else 0.0, nan_mismatch))
    flow_cols = [c for c in f.columns if c.endswith(FLOW_SUFFIX) and c in s.columns]
    csum = f[flow_cols].astype("float64").rolling(steps).sum().iloc[::steps]
    csum = csum.loc[rows]
    for c in flow_cols:
        diff = np.abs(csum[c].to_numpy() - s.loc[rows, c].to_numpy(float))
        res.append((c, "흐름", float(np.nanmax(diff)), 0))
    r = pd.DataFrame(res, columns=["col", "kind", "max_abs_diff", "nan_mismatch"])
    # float64 로 저장한 열(가격·NAV·괴리)은 거의 정확히, float32 열(QI·호가 폭 등)은 float32 반올림 오차(≈1e-4 이하)까지 허용
    tol = np.where(r.col.map(lambda c: str(f[c].dtype) == "float64"), 1e-6, 1e-4)
    tol = np.where(r.kind == "흐름", 1e-3, tol)
    r["over_tol"] = r.max_abs_diff > tol
    worst_state = r[r.kind == "상태"].max_abs_diff.max()
    worst_flow = r[r.kind == "흐름"].max_abs_diff.max()
    nan_mm = int(r.nan_mismatch.sum())
    ok = (not r.over_tol.any()) and nan_mm == 0
    bad |= not ok
    print(f"{date}: 100ms {f.shape} / 1초 {s.shape} | 상태 열 {len(cols_state)}개 최대차 {worst_state:.3g}, 흐름 열 {len(flow_cols)}개 최대차 {worst_flow:.3g}, NaN 불일치 {nan_mm} -> {'일치' if ok else '불일치'}")
    if not ok:
        print(r.sort_values("max_abs_diff", ascending=False).head(10).to_string(index=False))
sys.exit(1 if bad else 0)
