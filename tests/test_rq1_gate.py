import numpy as np
import pandas as pd

from rq1_gate import err_cut, gate


def _day(seed, n=500, h=10):
    rng = np.random.default_rng(seed)
    mid = pd.Series(100_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, n))))
    micro = mid.shift(-h)                     # 완벽한 예측: micro_t = mid_{t+h}
    return pd.DataFrame({"nav_mid": mid, "nav_micro": micro, "nav": mid, "nav_koscom": mid})


def test_err_cut_is_one_for_perfect_signal():
    days = {"d1": _day(1), "d2": _day(2)}
    assert abs(err_cut(days, ["d1"], ["d2"], "nav_micro", 10) - 1.0) < 1e-9


def test_gate_counts_micro_beating_last_and_zero():
    rows = []
    for fold, (m, l) in enumerate([(0.03, 0.01), (0.02, 0.03), (-0.01, -0.02),
                                   (0.04, 0.0), (0.05, 0.01), (0.02, 0.01)]):
        rows += [{"fold": fold, "h": 10, "signal": "micro", "err_cut": m},
                 {"fold": fold, "h": 10, "signal": "last", "err_cut": l},
                 {"fold": fold, "h": 10, "signal": "koscom", "err_cut": 0.0}]
    res = gate(pd.DataFrame(rows))
    assert res[10]["wins"] == 4        # fold1 은 체결가에 짐, fold2 는 0 보다 낮음
    assert res[10]["n_folds"] == 6
    assert res[10]["pass"] is False
