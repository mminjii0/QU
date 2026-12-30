import numpy as np
import pandas as pd
import pytest
from scipy import stats

import dataset as D
from phase2_inference import (BootstrapFailure, BootstrapResult, clear_index_cache, date_indices, index_cache_stats,
                              paired_stationary_interval, replicates_from_indices, stationary_indices)


def make_autocorrelated_prediction_fixture(*, seed, n_days, n_per_day):
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(n_days):
        y = np.empty(n_per_day)
        y[0] = rng.normal()
        for i in range(1, n_per_day):
            y[i] = 0.8 * y[i - 1] + rng.normal(scale=0.6)
        for i in range(n_per_day):
            rows.append({
                "date": f"2026-09-{day + 1:02d}",
                "timestamp": i,
                "y_true": y[i],
                "pred_m00": y[i] + rng.normal(scale=1.0),
                "pred_m10": y[i] + rng.normal(scale=0.3),
            })
    return pd.DataFrame(rows)


def pooled_within_day_rank_ic_difference(frame):
    from continuous_metrics import point_metrics
    ic0 = point_metrics(frame["y_true"], frame["pred_m00"], dates=frame["date"])["ic"]
    ic1 = point_metrics(frame["y_true"], frame["pred_m10"], dates=frame["date"])["ic"]
    return float(ic1 - ic0)


def slow_stationary_indices(n, mean_block, rng):
    """원소마다 도는 Politis–Romano 참조 구현 (테스트 전용)."""
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < 1.0 / mean_block else (idx[i - 1] + 1) % n
    return idx


def rank_ic_by_hand(frame, pred):
    """날짜마다 평균 동률순위(백분위)를 새로 매기고 이어 붙여 한 번 계산한 Pearson 상관."""
    ry, rp = [], []
    for _, g in frame.groupby("date", sort=False):
        ry.append(stats.rankdata(g["y_true"]) / len(g))
        rp.append(stats.rankdata(g[pred]) / len(g))
    return float(np.corrcoef(np.concatenate(ry), np.concatenate(rp))[0, 1])


def per_date_draws(frame, b, *, mean_block, n_boot, seed):
    """b 번째 재표본: 날짜마다 같은 index 를 모든 열에 적용해 이어 붙인 원자료 행."""
    parts = []
    for d, g in frame.groupby("date", sort=True):
        g = g.sort_values("timestamp")
        parts.append(g.iloc[date_indices(d, len(g), mean_block=mean_block, n_boot=n_boot, seed=seed)[b]])
    return pd.concat(parts)


def test_stationary_indices_are_deterministic_and_in_range():
    a = stationary_indices(100, mean_block=10, rng=np.random.default_rng(0))
    b = stationary_indices(100, mean_block=10, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)
    assert len(a) == 100
    assert a.min() >= 0 and a.max() < 100


def test_stationary_indices_preserve_local_runs():
    idx = stationary_indices(1000, mean_block=100, rng=np.random.default_rng(0))
    continuation_rate = np.mean(idx[1:] == (idx[:-1] + 1) % 1000)
    assert continuation_rate > 0.95


def test_batch_restart_and_continuation_rates():
    n, mean_block = 1000, 20
    idx = stationary_indices(n, mean_block=mean_block, rng=np.random.default_rng(1), n_boot=400)
    assert idx.shape == (400, n)
    cont = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % n)
    # 재시작이 우연히 다음 칸에 떨어질 확률 1/n 만큼 이어짐이 늘어난다
    expected = 1 - 1 / mean_block + (1 / mean_block) / n
    assert abs(cont - expected) < 0.003
    assert abs((1 - cont) - 1 / mean_block) < 0.003


def test_batch_index_marginal_is_uniform():
    n = 50
    idx = stationary_indices(n, mean_block=5, rng=np.random.default_rng(2), n_boot=5000)
    for j in (0, n // 2, n - 1):                      # 같은 위치의 draw 끼리는 서로 독립
        counts = np.bincount(idx[:, j], minlength=n)
        assert stats.chisquare(counts).pvalue > 1e-3


def test_batch_is_identical_for_same_seed():
    a = stationary_indices(3000, mean_block=60, rng=np.random.default_rng(5), n_boot=700)
    b = stationary_indices(3000, mean_block=60, rng=np.random.default_rng(5), n_boot=700)
    np.testing.assert_array_equal(a, b)
    c = stationary_indices(3000, mean_block=60, rng=np.random.default_rng(6), n_boot=700)
    assert (a != c).any()


def test_date_indices_are_cached_and_read_only():
    a = date_indices("2026-09-01", 500, mean_block=30, n_boot=50, seed=0)
    b = date_indices("20260901", 500, mean_block=30, n_boot=50, seed=0)
    assert a is b
    assert not a.flags.writeable
    c = date_indices("2026-09-02", 500, mean_block=30, n_boot=50, seed=0)
    assert (a != c).any()


def test_vectorized_matches_slow_reference_distribution_and_interval():
    n, mean_block, n_boot = 60, 6, 4000
    fast = stationary_indices(n, mean_block=mean_block, rng=np.random.default_rng(3), n_boot=n_boot)
    rng = np.random.default_rng(4)
    slow = np.stack([slow_stationary_indices(n, mean_block, rng) for _ in range(n_boot)])
    cont = lambda x: np.mean(x[:, 1:] == (x[:, :-1] + 1) % n)
    assert abs(cont(fast) - cont(slow)) < 0.01
    assert stats.ks_2samp(fast[:, 0], slow[:, 0]).pvalue > 1e-3
    assert stats.ks_2samp(fast[:, -1], slow[:, -1]).pvalue > 1e-3

    frame = make_autocorrelated_prediction_fixture(seed=11, n_days=1, n_per_day=n)
    diff = lambda f: float((f["pred_m10"] - f["pred_m00"]).mean())
    date = frame["date"].iloc[0]
    rep_fast = replicates_from_indices(frame, statistic=diff, indices={date: fast})
    rep_slow = replicates_from_indices(frame, statistic=diff, indices={date: slow})
    sd = rep_fast.std()
    for q in (2.5, 97.5):
        assert abs(np.percentile(rep_fast, q) - np.percentile(rep_slow, q)) < 0.15 * sd


def test_paired_interval_detects_known_improvement():
    frame = make_autocorrelated_prediction_fixture(seed=7, n_days=6, n_per_day=600)
    result = paired_stationary_interval(
        frame,
        statistic=pooled_within_day_rank_ic_difference,
        mean_block=60,
        n_boot=500,
        seed=0,
    )
    assert isinstance(result, BootstrapResult)
    assert result.estimate > 0
    assert result.lower > 0
    assert (result.n_boot, result.seed, result.mean_block) == (500, 0, 60)
    assert (result.n_boot_requested, result.n_boot_valid, result.n_boot_dropped) == (500, 500, 0)


def test_paired_interval_is_deterministic_and_input_order_free():
    frame = make_autocorrelated_prediction_fixture(seed=8, n_days=3, n_per_day=200)
    kw = dict(statistic=pooled_within_day_rank_ic_difference, mean_block=20, n_boot=200, seed=0)
    a = paired_stationary_interval(frame, **kw)
    b = paired_stationary_interval(frame.sample(frac=1, random_state=0), **kw)
    assert a == b


def test_resampling_preserves_dates_and_pairs_rows():
    frame = make_autocorrelated_prediction_fixture(seed=9, n_days=3, n_per_day=100)
    frame["row_id"] = np.arange(len(frame))
    seen = []

    def spy(f):
        seen.append(f)
        return 0.0

    paired_stationary_interval(frame, statistic=spy, mean_block=10, n_boot=5, seed=0)
    original, boots = seen[0], seen[1:]
    assert len(boots) == 5
    for f in boots:
        np.testing.assert_array_equal(f["date"].to_numpy(), original["date"].to_numpy())
        back = frame.set_index("row_id").loc[f["row_id"]]
        for c in ("date", "timestamp", "y_true", "pred_m00", "pred_m10"):   # 세 열이 같은 index 로 함께 움직인다
            np.testing.assert_array_equal(back[c].to_numpy(), f[c].to_numpy())
        assert f["row_id"].duplicated().any()


def nan_on_replicates(bad):
    """원표본(호출 0번) 다음 replicate 호출 번호가 bad 에 들면 NaN 을 돌려주는 statistic."""
    calls = []

    def stat(f):
        calls.append(None)
        return np.nan if len(calls) - 1 in bad else float(f["pred_m10"].mean() - f["pred_m00"].mean())
    return stat


def test_few_nonfinite_replicates_are_counted_and_interval_computed():
    frame = make_autocorrelated_prediction_fixture(seed=2, n_days=2, n_per_day=50)
    r = paired_stationary_interval(frame, statistic=nan_on_replicates({3, 77}), mean_block=5, n_boot=200, seed=0)
    assert (r.n_boot_requested, r.n_boot_valid, r.n_boot_dropped) == (200, 198, 2)
    assert np.isfinite(r.lower) and np.isfinite(r.upper) and r.lower <= r.upper
    full = paired_stationary_interval(frame, statistic=nan_on_replicates(set()), mean_block=5, n_boot=200, seed=0)
    assert (full.n_boot_valid, full.n_boot_dropped) == (200, 0)


def test_more_than_one_percent_nonfinite_replicates_fail():
    frame = make_autocorrelated_prediction_fixture(seed=2, n_days=2, n_per_day=50)
    with pytest.raises(BootstrapFailure):
        paired_stationary_interval(frame, statistic=nan_on_replicates({1, 2, 3}), mean_block=5, n_boot=200, seed=0)


def test_index_cache_reuse_stats_and_clear():
    clear_index_cache()
    frame = make_autocorrelated_prediction_fixture(seed=5, n_days=2, n_per_day=100)
    kw = dict(mean_block=10, n_boot=40, seed=0)
    paired_stationary_interval(frame, statistic=pooled_within_day_rank_ic_difference, **kw)
    a = date_indices("2026-09-01", 100, **kw)
    paired_stationary_interval(frame, statistic=nan_on_replicates(set()), **kw)    # 다른 비교도 같은 index
    assert date_indices("2026-09-01", 100, **kw) is a
    assert not a.flags.writeable
    stats_ = index_cache_stats()
    assert stats_ == {"entries": 2, "bytes": 2 * 40 * 100 * 4}
    assert clear_index_cache() == stats_
    assert index_cache_stats() == {"entries": 0, "bytes": 0}
    assert date_indices("2026-09-01", 100, **kw) is not a
    np.testing.assert_array_equal(date_indices("2026-09-01", 100, **kw), a)   # 다시 만들어도 같은 값


def test_duplicate_keys_are_rejected():
    frame = make_autocorrelated_prediction_fixture(seed=1, n_days=1, n_per_day=20)
    with pytest.raises(ValueError):
        paired_stationary_interval(pd.concat([frame, frame.iloc[:1]]), statistic=pooled_within_day_rank_ic_difference,
                                   mean_block=5, n_boot=10)


def test_h2_stationary_bootstrap_reranks_within_each_resample():
    frame = make_autocorrelated_prediction_fixture(seed=3, n_days=2, n_per_day=40)
    kw = dict(mean_block=8, n_boot=30, seed=0)
    reps = []
    paired_stationary_interval(frame, statistic=lambda f: reps.append(pooled_within_day_rank_ic_difference(f)) or reps[-1],
                               **kw)
    boots = reps[1:]
    for b in range(kw["n_boot"]):
        raw = per_date_draws(frame, b, **kw)
        assert raw.duplicated(["date", "timestamp"]).any()         # 중복 행 포함 → 평균 동률순위
        by_hand = rank_ic_by_hand(raw, "pred_m10") - rank_ic_by_hand(raw, "pred_m00")
        assert abs(boots[b] - by_hand) < 1e-12
        assert abs(boots[b] - pooled_within_day_rank_ic_difference(raw)) < 1e-12


def test_h2_path_differs_from_resampling_preranked_rows():
    """원표본 순위를 재표본하는 H1 방식과 H2 방식이 섞이지 않았는지: 작은 예제에서 일부러 값이 달라야 한다."""
    frame = make_autocorrelated_prediction_fixture(seed=4, n_days=2, n_per_day=30)
    kw = dict(mean_block=5, n_boot=1, seed=0)
    ranked = frame.copy()
    for c in ("y_true", "pred_m00", "pred_m10"):
        ranked[c] = ranked.groupby("date")[c].rank(pct=True)

    def pearson_on_given_ranks(f):
        r = lambda p: np.corrcoef(f["y_true"], f[p])[0, 1]
        return float(r("pred_m10") - r("pred_m00"))

    assert abs(pearson_on_given_ranks(ranked) - pooled_within_day_rank_ic_difference(frame)) < 1e-12   # 원표본은 같다
    h2 = per_date_draws(frame, 0, **kw)
    pre = per_date_draws(ranked, 0, **kw)
    np.testing.assert_array_equal(h2["timestamp"].to_numpy(), pre["timestamp"].to_numpy())
    assert abs(pooled_within_day_rank_ic_difference(h2) - pearson_on_given_ranks(pre)) > 1e-4


B3 = [D.ROOT / f"analysis/b3_f{i}_sec.parquet" for i in range(6)]


@pytest.mark.skipif(not all(p.exists() for p in B3), reason="Phase 1 B′ 초 단위 예측 없음")
def test_h1_legacy_bootstrap_still_matches_taskb_sec():
    import taskb_sec
    sec = pd.concat([pd.read_parquet(p) for p in B3])
    scores, boot, _ = taskb_sec.score(sec)
    art = D.ROOT / "docs/research/artifacts/sept_dev"
    for new, name in ((scores, "b3_sec_scores.csv"), (boot, "b3_sec_bootstrap.csv")):
        old = pd.read_csv(art / name)
        pd.testing.assert_frame_equal(new.reset_index(drop=True), old, check_dtype=False, rtol=0, atol=1e-12)
