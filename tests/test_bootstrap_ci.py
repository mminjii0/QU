import numpy as np
import pandas as pd

from bootstrap_ci import paired_bootstrap


def _events(score1, seed=0):
    rng = np.random.default_rng(seed)
    n = len(score1)
    return pd.DataFrame({"fold": np.repeat([0, 1], n // 2), "time": np.arange(n), "y1": rng.integers(0, 2, n),
                         "score1": score1, "y2": "안 닫힘", "pred2": "안 닫힘"})


def test_identical_predictions_give_zero_difference():
    e = _events(np.random.default_rng(1).normal(size=40))
    d, lo, hi, _ = paired_bootstrap(e, e.copy(), "label1_auc", "event", n_boot=50)
    assert d == lo == hi == 0


def test_perfect_vs_random_is_positive_both_units():
    base = _events(np.random.default_rng(2).normal(size=60))
    new = base.copy()
    new["score1"] = new.y1 + 0.01 * np.arange(60) / 60       # 완벽한 순위
    for unit in ("event", "day"):
        d, lo, hi, p = paired_bootstrap(new, base, "label1_auc", unit, n_boot=200)
        assert d > 0 and lo > 0 and p == 1.0
