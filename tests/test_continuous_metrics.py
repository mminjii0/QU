import numpy as np
import pandas as pd
import pytest

import taskb_sec
from continuous_metrics import paired_block_ci, point_metrics


def test_point_metrics_reward_perfect_prediction():
    y = np.arange(20.0)
    m = point_metrics(y, y)
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["ic"] == pytest.approx(1.0)


def test_paired_block_ci_is_reproducible_and_positive_for_better_model():
    idx = pd.date_range("2026-09-01 09:05", periods=7200, freq="s")
    y = np.sin(np.arange(len(idx)) / 100)
    f = pd.DataFrame({"y": y, "full": y, "base": np.zeros_like(y)}, index=idx)
    a = paired_block_ci(f, "y", "full", "base", "mae", n_boot=200, seed=7)
    b = paired_block_ci(f, "y", "full", "base", "mae", n_boot=200, seed=7)
    assert a == b
    assert a["estimate"] > 0 and a["low"] > 0


def test_ic_matches_confirmatory_definition_across_days():
    """주 지표: 날짜 안 백분위 순위 → 이어 붙여 한 번 상관 (확인 계획 3.2, taskb_sec.metrics_from 과 같음)."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-09-01 09:05", periods=3000, freq="s").append(
        pd.date_range("2026-09-02 09:05", periods=3000, freq="s"))
    y = rng.normal(size=6000) + np.r_[np.zeros(3000), np.full(3000, 5.0)]
    p = 0.3 * y + rng.normal(size=6000)
    sec = pd.DataFrame({"h": 10, "time": idx, "fold": np.r_[np.zeros(3000), np.ones(3000)].astype(int),
                        "r_etf": y, "r_nav": 0.0, "z": 0.0, "pd|m|g": p})
    legacy = taskb_sec.metrics_from(taskb_sec.block_sums(sec, "m", "g@직접", 0)[0].sum(0))["ic"]
    assert point_metrics(y, p, dates=idx.normalize())["ic"] == pytest.approx(float(legacy), abs=1e-12)
