import numpy as np
import pandas as pd

from model3_eval import choose
from taskb_sec import block_sums, metrics_from


def test_direct_group_uses_pd_column():
    rng = np.random.default_rng(0)
    n = 3600
    r_etf, r_nav = rng.normal(size=n), rng.normal(size=n)
    sec = pd.DataFrame({"fold": 0, "h": 10, "time": pd.date_range("2026-09-16 09:00", periods=n, freq="s"),
                        "r_etf": r_etf, "r_nav": r_nav, "z": 0.0,
                        "pe|m|G": rng.normal(size=n), "pn|m|G": rng.normal(size=n), "pd|m|G": r_etf - r_nav})
    m = metrics_from(block_sums(sec, "m", "G@직접", 0)[0].sum(0))
    assert np.isclose(m["ic"], 1) and np.isclose(m["err_red"], 1) and np.isnan(m["ic_etf"])
    assert metrics_from(block_sums(sec, "m", "G", 0)[0].sum(0))["ic"] < 0.1


def _t(rows):
    return pd.DataFrame([{"h": 10, "구간": "전체"} | r for r in rows])


def test_choose_prefers_fewer_features_then_ic_then_direct():
    t = _t([{"후보": "C5", "방식": "직접", "n_feat": 30, "ic": 0.40, "diff": 0.02, "pass": True},
            {"후보": "C4", "방식": "분해", "n_feat": 12, "ic": 0.34, "diff": 0.006, "pass": True},
            {"후보": "C4", "방식": "직접", "n_feat": 12, "ic": 0.34, "diff": 0.006, "pass": True},
            {"후보": "C2", "방식": "분해", "n_feat": 5, "ic": 0.33, "diff": 0.004, "pass": False}])
    c = choose(t, 10)
    assert (c["후보"], c["방식"]) == ("C4", "직접")


def test_choose_falls_back_to_base():
    t = _t([{"후보": "C2", "방식": "분해", "n_feat": 5, "ic": 0.33, "diff": 0.004, "pass": False}])
    assert choose(t, 10)["후보"] == "C1 Base"


def test_target_is_gap_change_from_t_to_t_plus_h():
    from taskb import targets
    rng = np.random.default_rng(1)
    n, h = 500, 10
    nav = 1e5 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    etf = nav * (1 + rng.normal(0, 5e-4, n))
    df = pd.DataFrame({"etf_mid_last": etf, "nav_mid": nav})
    r_etf, r_nav = targets(df, h)
    d = (r_etf - r_nav).to_numpy()
    prem = (etf / nav - 1) * 1e4
    gap = np.r_[prem[h:] - prem[:-h], [np.nan] * h]
    ok = ~np.isnan(d)
    assert np.isnan(d[-h:]).all() and ok.sum() == n - h          # 하루 끝 h초는 목표 없음 (날을 넘지 않음)
    assert np.corrcoef(d[ok], gap[ok])[0, 1] > 0.999            # r_etf − r_nav ≈ 괴리 변화 (1차 근사)
    df2 = df.copy()
    df2.iloc[h + 1:] *= 1.01                                      # t+h 이후 값만 바꾸면 t=0 목표는 그대로
    assert np.isclose((targets(df2, h)[0] - targets(df2, h)[1]).iloc[0], d[0])
