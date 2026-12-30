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
