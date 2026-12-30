import json

import numpy as np
import pandas as pd
import pytest

from phase2_trade_eval import (QUANTILES, align_signals_to_trades, align_signals_with_exclusions,
                               assign_signal_deciles, coverage_markout_curve, fit_signal_breakpoints, make_signals,
                               mid_return_grid, qi_decile_spread_interval, role_tags, spread_by_signal_decile,
                               weighted_mean, write_breakpoints)

BASE = pd.Timestamp("2026-09-21 09:05:00")


def test_trade_uses_last_completed_second_signal():
    base = pd.Timestamp("2026-09-21 09:05:00")
    trades = pd.DataFrame({
        "date": [base.date(), base.date()],
        "f_time": [base + pd.Timedelta(seconds=2, microseconds=100), base + pd.Timedelta(seconds=2)],
    })
    signals = pd.DataFrame({
        "date": [base.date(), base.date()],
        "timestamp": [base + pd.Timedelta(seconds=1), base + pd.Timedelta(seconds=2)],
        "y_pred": [0.25, 0.5],
    })
    out = align_signals_to_trades(trades, signals)
    assert (out["signal_time"] < out["f_time"]).all()
    # 09:05:02.000100 -> 09:05:02 signal; 09:05:02.000000 -> 09:05:01 signal
    assert out["signal_time"].tolist() == [base + pd.Timedelta(seconds=2), base + pd.Timedelta(seconds=1)]


def test_trades_outside_signal_grid_are_counted_inside_missing_is_error():
    signals = pd.DataFrame({"timestamp": BASE + pd.to_timedelta(np.arange(5), unit="s"), "y_pred": np.arange(5.0)})
    trades = pd.DataFrame({"f_time": [BASE - pd.Timedelta(seconds=3), BASE + pd.Timedelta(seconds=1, milliseconds=1),
                                      BASE + pd.Timedelta(seconds=7, milliseconds=1)]})
    out, ex = align_signals_with_exclusions(trades, signals)
    assert out.y_pred.tolist() == [1.0]
    assert ex.set_index("reason").n.to_dict() == {"before_signal_grid": 1, "after_signal_grid": 1, "eligible": 1}
    with pytest.raises(ValueError, match="missing pre-trade signal"):
        align_signals_with_exclusions(trades, signals.drop(index=1))
    with pytest.raises(ValueError, match="one signal per second"):
        align_signals_with_exclusions(trades, pd.concat([signals, signals.iloc[:1]]))


def canonical(rows_per_day=40, dates=("20260911", "20260914"), seed=0, protocol="expanding"):
    rng = np.random.default_rng(seed)
    parts = []
    for date in dates:
        t = pd.Timestamp(date) + pd.Timedelta("09:05:00") + pd.to_timedelta(np.arange(rows_per_day), unit="s")
        for h in (10, 30):
            for mk in ("lightgbm", "ridge"):
                for fs in ("M00", "M10", "M01", "M11"):
                    for target in ("r_etf", "r_nav", "delta_gap"):
                        parts.append(pd.DataFrame({"date": date, "timestamp": t, "origin": date, "protocol": protocol,
                                                   "model_kind": mk, "feature_set": fs, "target": target, "horizon": h,
                                                   "y_true": 0.0, "y_pred": rng.normal(size=rows_per_day),
                                                   "z": 1.0, "row_id": [f"{date}T{x:%H%M%S}" for x in t]}))
    return pd.concat(parts, ignore_index=True)


def test_make_signals_builds_primary_and_hybrid():
    pred = canonical()
    sig = make_signals(pred)
    assert set(sig.signal_name) == {"r_etf_hat", "hybrid_nav_plus_direct_delta"}
    assert set(sig.feature_set) == {"M00", "M10"}
    k = dict(protocol="expanding", model_kind="lightgbm", feature_set="M10", horizon=10)
    sel = lambda g: g[(g.protocol == k["protocol"]) & (g.model_kind == k["model_kind"])
                      & (g.feature_set == k["feature_set"]) & (g.horizon == k["horizon"])]
    p, s = sel(pred), sel(sig)
    etf = p[p.target == "r_etf"].y_pred.to_numpy()
    hyb = p[p.target == "r_nav"].y_pred.to_numpy() + p[p.target == "delta_gap"].y_pred.to_numpy()
    np.testing.assert_array_equal(s[s.signal_name == "r_etf_hat"].y_pred.to_numpy(), etf)
    np.testing.assert_allclose(s[s.signal_name == "hybrid_nav_plus_direct_delta"].y_pred.to_numpy(), hyb)


@pytest.fixture
def dev_signals():
    return make_signals(canonical(seed=1, protocol="phase1_dev_oof"))


@pytest.fixture
def extreme_test_signals(dev_signals):
    out = dev_signals.copy()
    out["y_pred"] = out["y_pred"] * 1e6 + 1e9
    return out


def test_breakpoints_depend_only_on_dev_oof(dev_signals, extreme_test_signals):
    before = fit_signal_breakpoints(dev_signals)
    _ = assign_signal_deciles(extreme_test_signals, before)
    after = fit_signal_breakpoints(dev_signals)
    assert before == after


def test_breakpoint_records_and_decile_boundaries(dev_signals, tmp_path):
    bp = fit_signal_breakpoints(dev_signals)
    keys = {(r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"]) for r in bp}
    assert len(keys) == 2 * 2 * 2 * 2 and len(bp) == len(keys) * 2 * 9
    g = dev_signals[(dev_signals.model_kind == "lightgbm") & (dev_signals.feature_set == "M10")
                    & (dev_signals.horizon == 10) & (dev_signals.signal_name == "r_etf_hat")]
    signed = [r["value"] for r in bp if (r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"],
                                         r["breakpoint_type"]) == ("lightgbm", "M10", 10, "r_etf_hat", "signed")]
    np.testing.assert_allclose(signed, g.y_pred.quantile(QUANTILES).to_numpy())
    probe = g.head(3).copy()
    probe["y_pred"] = [signed[0] - 1e-9, signed[0], signed[-1] + 1.0]        # 경계값은 위 구간
    assert assign_signal_deciles(probe, bp).tolist() == [1, 2, 10]
    path = tmp_path / "signal-breakpoints.json"
    write_breakpoints(bp, path)
    assert json.loads(path.read_text()) == bp


def test_extreme_test_values_fall_in_outer_deciles(dev_signals, extreme_test_signals):
    bp = fit_signal_breakpoints(dev_signals)
    d = assign_signal_deciles(extreme_test_signals, bp)
    assert set(d) == {10}                                                     # 평가기간 분위수로 다시 나누지 않음
    with pytest.raises(KeyError):
        assign_signal_deciles(extreme_test_signals.assign(feature_set="M99"), bp)


def test_weighted_mean_and_weight_validation():
    assert weighted_mean([1.0, 3.0, np.nan], [1.0, 3.0, 5.0]) == 2.5
    assert np.isnan(weighted_mean([np.nan], [1.0]))


def trade_panel(n=400, seed=3, signal_shift=0.0):
    """신호가 미래 mid 수익률을 예측하도록 만든 합성 체결 (M10 이 M00 보다 정보가 많음)."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in ("20260921", "20260922"):
        t = pd.Timestamp(date) + pd.Timedelta("09:05:00.5") + pd.to_timedelta(np.arange(n) * 3, unit="s")
        ret = rng.normal(size=n)
        q = rng.choice([-1, 1], size=n)
        mid = 100.0
        for fs, noise in (("M00", 2.0), ("M10", 0.3)):
            rows.append(pd.DataFrame({
                "date": date, "f_time": t, "signal_time": t.ceil("s") - pd.Timedelta(seconds=1),
                "protocol": "expanding", "model_kind": "lightgbm", "feature_set": fs, "horizon": 10,
                "signal_name": "r_etf_hat", "y_pred": ret + rng.normal(scale=noise, size=n) + signal_shift,
                "f_side": np.where(q > 0, "2", "1"), "fill_quantity": rng.integers(1, 50, size=n),
                "trade_price": mid + q * 0.05, "mid_pre": mid, "mid_10": mid * (1 + ret / 1e4),
                "effective_half_spread_bp": 5.0, "price_impact_10_bp": q * ret, "realized_half_spread_10_bp": 5.0 - q * ret}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def trade_bp():
    pan = trade_panel(seed=4)
    sig = pan.rename(columns={"signal_time": "timestamp"})
    return fit_signal_breakpoints(sig)


def test_decile_table_weights_and_counts(trade_bp):
    pan = trade_panel()
    for weight in ("equal", "quantity"):
        t = spread_by_signal_decile(pan, trade_bp, weight)
        assert set(t.decile) <= set(range(1, 11)) and (t.weight == weight).all()
        assert t.groupby(["feature_set"]).n_trades.sum().tolist() == [800, 800]
        assert (t.groupby("feature_set").volume.sum() == pan.groupby("feature_set").fill_quantity.sum()).all()
        m10 = t[t.feature_set == "M10"].set_index("decile").future_mid_return_10_bp
        assert m10.loc[10] > 0 > m10.loc[1]
    with pytest.raises(ValueError):
        spread_by_signal_decile(pan, trade_bp, "notional")
    with pytest.raises(ValueError):
        spread_by_signal_decile(pan.assign(fill_quantity=0), trade_bp, "quantity")


def test_coverage_curve_reports_every_breakpoint_and_sides_without_choosing(trade_bp):
    pan = trade_panel()
    c = coverage_markout_curve(pan, trade_bp, "quantity")
    one = c[(c.feature_set == "M10") & (c.side == "all")]
    assert len(one) == 9 and np.all(np.diff(one.n_selected.to_numpy()) <= 0)
    assert one.fraction_of_eligible.iloc[0] == pytest.approx(
        (np.abs(pan[pan.feature_set == "M10"].y_pred) >= one.cutoff.iloc[0]).mean())
    sides = c[(c.feature_set == "M10") & (c["quantile"] == QUANTILES[0])].set_index("side").n_selected
    assert sides["favorable"] + sides["adverse"] + sides["zero"] == sides["all"]
    assert not any("best" in col for col in c.columns)
    pan2 = pan.copy()
    pan2["alignment"] = np.where(pan2.f_side == "2", -1, 1) * pan2.y_pred
    fav = pan2[(pan2.feature_set == "M10") & (pan2.y_pred.abs() >= one.cutoff.iloc[0]) & (pan2.alignment > 0)]
    assert sides["favorable"] == len(fav)


def test_roles_and_tags(trade_bp):
    pan = pd.concat([trade_panel(), trade_panel().assign(signal_name="hybrid_nav_plus_direct_delta"),
                     trade_panel().assign(protocol="fixed", horizon=30, model_kind="ridge")], ignore_index=True)
    pan.loc[pan.horizon == 30, ["mid_30", "price_impact_30_bp", "realized_half_spread_30_bp"]] = (
        pan.loc[pan.horizon == 30, ["mid_10", "price_impact_10_bp", "realized_half_spread_10_bp"]].to_numpy())
    sig = pan.rename(columns={"signal_time": "timestamp"})
    t = spread_by_signal_decile(pan, fit_signal_breakpoints(sig), "equal")
    tags = t.drop_duplicates(["protocol", "model_kind", "horizon", "signal_name"]).set_index(
        ["protocol", "signal_name"])[["analysis_role", "variation_tags"]]
    assert tuple(tags.loc[("expanding", "r_etf_hat")]) == ("secondary", "trade_primary|descriptive_frontier")
    assert tuple(tags.loc[("expanding", "hybrid_nav_plus_direct_delta")]) == (
        "exploratory", "exploratory_signal|descriptive_frontier")
    assert tuple(tags.loc[("fixed", "r_etf_hat")]) == (
        "secondary", "trade_primary|robustness_protocol|secondary_horizon|robustness_model|descriptive_frontier")
    assert not t.confirmatory_eligible.any()
    for c in ("decision_pass", "gate_hypothesis", "gate_passed"):
        assert t[c].isna().all()


def test_role_tag_vocabulary():
    tag = lambda **k: role_tags(**({"protocol": "expanding", "model_kind": "lightgbm", "horizon": 10,
                                     "signal_name": "r_etf_hat"} | k))["variation_tags"]
    assert tag() == "trade_primary"
    assert tag(horizon=30) == "trade_primary|secondary_horizon"
    assert tag(weight="quantity") == "trade_primary|robustness_weighting"
    assert tag(weight="equal") == "trade_primary"
    assert tag(signal_name="hybrid_nav_plus_direct_delta") == "exploratory_signal"
    assert tag(block_seconds=600) == "trade_primary|sensitivity_block"
    assert tag(table="coverage") == "trade_primary|descriptive_frontier"
    r = role_tags("expanding", "lightgbm", 10, "r_etf_hat")
    assert r["analysis_role"] == "secondary" and r["confirmatory_eligible"] is False and pd.isna(r["decision_pass"])


def qi_grid(pan, seed=9):
    """신호 격자의 모든 초와 초당 하나인 r_mid (체결 초는 그 체결의 미래 수익률, 나머지 초는 잡음)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in ("20260921", "20260922"):
        ts = pd.Timestamp(d) + pd.Timedelta("09:05:00") + pd.to_timedelta(np.arange(1300), unit="s")
        rows.append(pd.DataFrame({"date": d, "timestamp": ts, "r_mid": rng.normal(size=len(ts))}))
    grid = pd.concat(rows, ignore_index=True).set_index("timestamp")
    first = pan[pan.feature_set == "M10"].drop_duplicates("signal_time").set_index("signal_time")
    grid.loc[first.index, "r_mid"] = ((first.mid_10 - first.mid_pre) / first.mid_pre * 1e4).to_numpy()
    return grid.reset_index()


def test_qi_interval_detects_more_informative_m10(trade_bp):
    pan = trade_panel()
    grid = qi_grid(pan)
    t = qi_decile_spread_interval(pan, trade_bp, grid, n_boot=100, seed=0)
    assert len(t) == 1
    r = t.iloc[0]
    assert r.estimate > 0 and r.lower > 0
    assert (r.n_boot_requested, r.n_boot_valid + r.n_boot_dropped) == (100, 100)
    assert r.mean_block_seconds == 1800 and r.variation_tags == "trade_primary" and r.weight == "per_second"
    assert r.n_seconds == 2600 and r.n_trade_seconds == 800
    assert not r.confirmatory_eligible and pd.isna(r.decision_pass)
    with pytest.raises(ValueError):                                           # 체결 초가 격자 밖이면 멈춤
        qi_decile_spread_interval(pan, trade_bp, grid.iloc[:100], n_boot=10)


def test_qi_interval_counts_each_second_once(trade_bp):
    """같은 신호 초의 체결을 여러 번 복제해도 (초당 최대 한 번) 통계량과 구간이 바뀌지 않는다."""
    pan = trade_panel()
    grid = qi_grid(pan)
    dup = pd.concat([pan] + [pan[pan.signal_time.dt.second % 2 == 0].assign(fill_quantity=999)] * 3,
                    ignore_index=True)
    a = qi_decile_spread_interval(pan, trade_bp, grid, n_boot=50, seed=1)
    b = qi_decile_spread_interval(dup, trade_bp, grid, n_boot=50, seed=1)
    cols = ["estimate", "lower", "upper", "n_d10_M10", "n_d1_M10", "n_d10_M00", "n_d1_M00", "n_trade_seconds"]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_qi_interval_uses_grid_r_mid_not_trade_markout(trade_bp):
    pan = trade_panel()
    grid = qi_grid(pan)
    a = qi_decile_spread_interval(pan, trade_bp, grid, n_boot=20)
    b = qi_decile_spread_interval(pan.assign(mid_10=np.nan), trade_bp, grid, n_boot=20)   # 체결 markout 은 쓰지 않음
    assert a.estimate.iloc[0] == b.estimate.iloc[0]
    c = qi_decile_spread_interval(pan, trade_bp, grid.assign(r_mid=grid.r_mid * 2), n_boot=20)
    assert c.estimate.iloc[0] == pytest.approx(2 * a.estimate.iloc[0])


def test_mid_return_grid_takes_one_r_etf_truth_per_second():
    pred = canonical()
    pred.loc[pred.target == "r_etf", "y_true"] = np.arange((pred.target == "r_etf").sum()) % 7
    g = mid_return_grid(pred)
    ref = pred[(pred.protocol == "expanding") & (pred.model_kind == "lightgbm") & (pred.horizon == 10)
               & (pred.target == "r_etf") & (pred.feature_set == "M00")].sort_values("timestamp")
    assert len(g) == 80 and list(g.columns) == ["date", "timestamp", "r_mid"]
    np.testing.assert_array_equal(g.r_mid.to_numpy(), ref.y_true.to_numpy())
