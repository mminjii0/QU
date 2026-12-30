"""Phase 2 수렴 기여량과 원인 라벨 (설계 5절).

수렴 방향은 Phase 1/B′ 의 평활 괴리 z (taskb_sec 의 z 열) 의 부호: C_ETF = −sign(z)·r_etf, C_NAV = sign(z)·r_nav, C = C_ETF + C_NAV
(= taskb_sec 의 수렴 점수 c = −sign(z)·Δ). C > 0 이면 괴리 축소. 원인: C > 0 이고 C_ETF ≥ C_NAV 이면 ETF, C_NAV > C_ETF 이면 NAV,
C ≤ 0 이면 NO_CLOSE, z = 0 이면 UNDEFINED. 연속형 C·C_ETF·C_NAV 가 주 분석, 3분류는 보조.
"""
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
