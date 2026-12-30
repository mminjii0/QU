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
