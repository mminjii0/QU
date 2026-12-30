import numpy as np
import pandas as pd

from rq1_gate import err_cut, evaluate_folds
from rq1_table import collect, group_table


def _days(n_days=4, n=3600, seed=0):
    rng = np.random.default_rng(seed)
    days = {}
    for k in range(n_days):
        idx = pd.date_range(f"2026-09-{10 + k} 09:00", periods=n, freq="s")
        mid = 1e5 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
        fut = np.roll(mid, -10)                                       # 10초 뒤 값을 미리 아는 신호
        days[f"d{k}"] = pd.DataFrame({"nav_mid": mid, "nav_micro": fut, "nav": mid * (1 + rng.normal(0, 1e-5, n)),
                                      "nav_koscom": mid * (1 + rng.normal(0, 1e-5, n)), "anomaly_day": int(k == 3)}, index=idx)
    return days


def test_fold_err_cut_matches_rq1_gate():
    days = _days()
    folds = [{"train": ["d0", "d1"], "val": ["d2"]}, {"train": ["d0", "d1", "d2"], "val": ["d3"]}]
    t, _ = collect(days, folds, horizons=(10,))
    g = evaluate_folds(days, folds, horizons=(10,))
    m = t.merge(g, on=["fold", "h", "signal"])
    assert np.allclose(m.err_cut_x, m.err_cut_y)


def test_group_table_splits_days_and_ranks_signals():
    days = _days()
    folds = [{"train": ["d0", "d1"], "val": ["d2"]}, {"train": ["d0", "d1", "d2"], "val": ["d3"]}]
    _, blocks = collect(days, folds, horizons=(10,))
    g = group_table(blocks, n_boot=200)
    r = g[(g["날"] == "평소") & (g["비교"] == "micro − last")].iloc[0]
    assert r.days == 1 and r["diff"] > 0.5 and r.ci_lo > 0
    assert np.isclose(r.err_cut_micro, err_cut(days, ["d0", "d1"], ["d2"], "nav_micro", 10))
