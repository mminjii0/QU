import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from taskb_sec import block_sums, metrics_from, paired, resample_weights


def _sec(seed=0, days=3, n=7200):
    rng = np.random.default_rng(seed)
    parts = []
    for f in range(days):
        time = pd.date_range(f"2026-09-{16 + f} 09:00", periods=n, freq="s")
        r_etf, r_nav = rng.normal(size=n), rng.normal(size=n)
        parts.append(pd.DataFrame({"fold": f, "h": 10, "time": time, "r_etf": r_etf, "r_nav": r_nav,
                                   "z": rng.normal(size=n) * 1.5,
                                   "pe|m|A": r_etf + rng.normal(size=n), "pn|m|A": r_nav + rng.normal(size=n),
                                   "pe|m|B": rng.normal(size=n), "pn|m|B": rng.normal(size=n),
                                   "pe|m|P": r_etf, "pn|m|P": r_nav}))
    return pd.concat(parts, ignore_index=True)


def test_perfect_prediction_scores_one():
    s, _ = block_sums(_sec(), "m", "P", 0)
    m = metrics_from(s.sum(0))
    assert all(np.isclose(m[k], 1) for k in ("ic", "err_red", "ic_etf", "ic_nav"))


def test_ic_matches_spearman_on_one_day_and_subset():
    sec = _sec(days=1)
    for zmin in (0, 1):
        t = sec[sec.z.abs() >= zmin]
        s, _ = block_sums(sec, "m", "A", zmin)
        ic = metrics_from(s.sum(0))["ic"]
        assert np.isclose(ic, spearmanr(t["pe|m|A"] - t["pn|m|A"], t.r_etf - t.r_nav)[0])


def test_resample_weights_keep_size():
    folds = np.repeat([0, 1, 2], [4, 4, 4])
    assert (resample_weights(folds, "block", 50).sum(1) == 12).all()
    w = resample_weights(folds, "day", 50)
    assert (w.sum(1) == 12).all() and np.isin(w, [0, 1, 2, 3]).all()


def test_paired_identical_is_zero_and_better_group_is_positive():
    sec = _sec()
    a, folds = block_sums(sec, "m", "A", 0)
    b, _ = block_sums(sec, "m", "B", 0)
    for unit in ("day", "block"):
        same = paired(a, a.copy(), folds, unit, n_boot=100)
        assert all(np.allclose(v[:3], 0, atol=1e-12) for v in same.values())
        r = paired(a, b, folds, unit, n_boot=200)
        assert r["ic"][0] > 0 and r["ic"][1] > 0 and r["ic"][3] == 1.0


def test_convergence_score_and_by_day():
    from taskb_sec import by_day
    sec = _sec()
    sec["z"] = np.where(np.arange(len(sec)) % 2, 2.0, -2.0)
    s, folds = block_sums(sec, "m", "P", 1)
    m = metrics_from(s.sum(0))
    assert np.isclose(m["ic_conv"], 1) and np.isclose(m["hit_conv"], 1)
    a, _ = block_sums(sec, "m", "A", 0)
    b, _ = block_sums(sec, "m", "B", 0)
    one, lodo = by_day(a, b, folds)
    assert len(one) == len(lodo) == 3 and all(v > 0 for v in one.values()) and all(v > 0 for v in lodo.values())
