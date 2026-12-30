import numpy as np
import pandas as pd

from interaction_ci import evaluate


def _sec(n=3600, days=3):
    rng = np.random.default_rng(0)
    parts = []
    for d in range(days):
        t = pd.DataFrame({"h": 10, "time": pd.date_range(f"2026-09-1{d + 1} 09:05", periods=n, freq="s"),
                          "r_etf": rng.normal(size=n), "r_nav": 0.0, "z": 0.0, "fold": d})
        y = t.r_etf.to_numpy()
        for g, noise in (("M00", 3.0), ("M10", 2.0), ("M01", 3.0), ("M11", 1.0)):
            t[f"pe|lgbm|{g}"] = y + rng.normal(scale=noise, size=n)
            t[f"pn|lgbm|{g}"] = 0.0
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def test_interaction_is_difference_of_differences_and_positive_when_built_in():
    r = evaluate(_sec(), n_boot=200).iloc[0]
    np.testing.assert_allclose(r.interaction, r.dIC_qi_with_ctrade - r.dIC_qi_no_ctrade)
    assert r.interaction > 0 and r.lo_block > 0
