import numpy as np
import pandas as pd

import taskb
from path_targets import closure_components, future_targets


def _d():
    idx = pd.date_range("2026-09-01 09:05", periods=4, freq="s")
    return pd.DataFrame({"etf_mid_last": [100, 101, 102, 103], "nav_mid": [100, 100, 101, 101]}, index=idx, dtype=float)


def test_gap_change_is_etf_return_minus_nav_return():
    for kind in ("simple", "log"):
        y = future_targets(_d(), 1, kind=kind).dropna()
        np.testing.assert_allclose(y.delta_gap, y.r_etf - y.r_nav)


def test_simple_targets_match_legacy_bprime():
    y = future_targets(_d(), 2)
    r_etf, r_nav = taskb.targets(_d(), 2)
    pd.testing.assert_series_equal(y.r_etf, r_etf, check_names=False)
    pd.testing.assert_series_equal(y.r_nav, r_nav, check_names=False)
    assert y.iloc[-2:].isna().all().all()            # 장 마감을 넘는 목표는 없음


def test_closure_components_add_up():
    c = closure_components([5.0, -4.0], [-2.0, 1.0], [1.0, -2.0])
    np.testing.assert_allclose(c.closure, c.etf_contrib + c.nav_contrib)
    assert (c.closure > 0).all()
