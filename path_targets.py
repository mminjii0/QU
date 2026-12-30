"""Phase 1 연속형 목표: h초 뒤 ETF 수익률 r_etf, mid NAV 수익률 r_nav, 괴리 변화 delta_gap = r_etf − r_nav (bp).

ETF 는 구간 끝 mid (etf_mid_last), NAV 는 mid NAV (nav_mid, QI 없음). micro NAV 는 입력으로만 쓴다.
kind="simple" (기본) 은 기존 과제 B′ (taskb.targets) 와 같은 (p_{t+h}/p_t − 1)·1e4 로, 확증 비교(M10 − M00)를 기존 결과와
그대로 잇기 위해 주 분석에 쓴다. kind="log" 는 설계안 4절의 10⁴·(log p_{t+h} − log p_t) (보조).
shift(-h) 는 하루 안에서만 계산되므로 장 마감을 넘는 마지막 h초는 NaN 이다.
"""
import numpy as np
import pandas as pd

ETF, NAV = "etf_mid_last", "nav_mid"


def _ret(p, h, kind):
    if kind == "simple":
        return (p.shift(-h) / p - 1) * 1e4
    if kind == "log":
        return 1e4 * (np.log(p.shift(-h)) - np.log(p))
    raise ValueError(f"unknown return kind: {kind}")


def future_targets(df, h, kind="simple"):
    r_etf, r_nav = _ret(df[ETF], h, kind), _ret(df[NAV], h, kind)
    return pd.DataFrame({"r_etf": r_etf, "r_nav": r_nav, "delta_gap": r_etf - r_nav}, index=df.index)


def closure_components(gap_bps, r_etf, r_nav):
    """수렴 점수 C = −sign(g)·Δ = ETF 기여 (−sign(g)·r_etf) + NAV 기여 (sign(g)·r_nav)."""
    gap_bps, r_etf, r_nav = (np.asarray(x, float) for x in (gap_bps, r_etf, r_nav))
    sign = np.sign(gap_bps)
    etf = -sign * r_etf
    nav = sign * r_nav
    return pd.DataFrame({"closure": etf + nav, "etf_contrib": etf, "nav_contrib": nav})
