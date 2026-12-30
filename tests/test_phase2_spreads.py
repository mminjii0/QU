import numpy as np
import pandas as pd
import pytest

from phase2_spreads import (add_spread_components, align_trades_to_quotes_and_future_mid, align_with_exclusions,
                            trade_spread_table)

BASE = pd.Timestamp("2026-09-21 09:05:00")
us = lambda n: pd.Timedelta(microseconds=n)
sec = lambda n: pd.Timedelta(seconds=n)


def test_spread_components_use_actual_trade_and_future_mid():
    trades = pd.DataFrame({
        "trade_price": [101.0, 99.0],
        "mid_pre": [100.0, 100.0],
        "mid_10": [100.5, 99.5],
        "f_side": ["2", "1"],
    })
    out = add_spread_components(trades, horizon=10)
    np.testing.assert_allclose(
        out["effective_half_spread_bp"],
        out["price_impact_10_bp"] + out["realized_half_spread_10_bp"],
        atol=1e-12,
    )
    assert (out["effective_half_spread_bp"] > 0).all()


def test_spread_signs_follow_trade_direction():
    trades = pd.DataFrame({"trade_price": [101.0, 99.0], "mid_pre": [100.0, 100.0], "mid_10": [100.5, 99.5],
                           "f_side": ["2", "1"]})
    out = add_spread_components(trades, horizon=10)
    np.testing.assert_allclose(out["effective_half_spread_bp"], [100.0, 100.0])
    np.testing.assert_allclose(out["price_impact_10_bp"], [50.0, 50.0])        # 매수 뒤 상승, 매도 뒤 하락 = 양의 충격
    np.testing.assert_allclose(out["realized_half_spread_10_bp"], [50.0, 50.0])
    with pytest.raises(ValueError, match="unknown f_side"):
        add_spread_components(trades.assign(f_side=["2", ""]), horizon=10)
    with pytest.raises(ValueError):
        add_spread_components(trades, horizon=5)


def test_alignment_never_uses_same_time_or_future_quote():
    base = pd.Timestamp("2026-09-21 09:05:00")
    trades = pd.DataFrame({
        "f_time": [base + pd.Timedelta(microseconds=500)],
        "trade_price": [101.0],
        "fill_quantity": [10],
        "f_side": ["2"],
    })
    quotes = pd.DataFrame({
        "q_time": [
            base + pd.Timedelta(microseconds=400),
            base + pd.Timedelta(microseconds=500),
            base + pd.Timedelta(seconds=10, microseconds=500),
        ],
        "bid1": [99.0, 100.0, 100.0],
        "ask1": [101.0, 102.0, 102.0],
    })
    aligned = align_trades_to_quotes_and_future_mid(
        trades, quotes, horizons=(10,)
    )
    assert (aligned["q_time_pre"] < aligned["f_time"]).all()
    assert (aligned["q_time_future_10"] >= aligned["f_time"] + pd.Timedelta(seconds=10)).all()
    assert aligned["mid_pre"].iloc[0] == 100.0                                  # 400µs 호가 (500µs 동시 호가가 아님)
    assert aligned["mid_10"].iloc[0] == 101.0


def quotes_frame(rows):
    return pd.DataFrame(rows, columns=["q_time", "bid1", "ask1", "board_id", "session_id"])


def trades_frame(rows):
    return pd.DataFrame(rows, columns=["f_time", "trade_price", "fill_quantity", "f_side", "board_id", "session_id"])


def test_invalid_pre_quote_excludes_trade_without_searching_further_back():
    quotes = quotes_frame([
        (BASE, 99.0, 101.0, "G1", "40"),
        (BASE + sec(1), 100.0, 100.0, "G1", "40"),                  # 잠김
        (BASE + sec(3), 99.0, 101.0, "G1", "50"),                   # VI 단일가 (비연속)
        (BASE + sec(5), 99.0, 101.0, "G1", "40"),
        (BASE + sec(60), 99.0, 101.0, "G1", "40"),
    ])
    trades = trades_frame([
        (BASE + sec(2), 100.0, 1, "2", "G1", "40"),
        (BASE + sec(4), 100.0, 1, "2", "G1", "40"),
        (BASE + sec(6), 101.0, 1, "2", "G1", "40"),
        (BASE + sec(6), 99.0, 3, "1", "G1", "40"),                  # 같은 초의 두 번째 체결도 그대로
        (BASE + sec(7), 100.0, 1, "", "G1", "50"),                  # 비연속 체결
        (BASE + sec(8), 100.0, 1, "2", "G4", "40"),
    ])
    aligned, ex = align_with_exclusions(trades, quotes, horizons=(10,))
    assert len(aligned) == 2 and list(aligned.fill_quantity) == [1, 3]
    allx = ex[ex.horizon == "all"].set_index("reason").n.to_dict()
    assert allx == {"pre_quote_locked_crossed_or_nonpositive": 1, "pre_quote_not_continuous": 1,
                    "non_continuous_trade": 2, "eligible": 2}


def test_future_quote_rules_set_only_that_horizon_to_na():
    day = pd.Timestamp("2026-09-21")
    quotes = quotes_frame([
        (day + pd.Timedelta("15:19:00"), 99.0, 101.0, "G1", "40"),
        (day + pd.Timedelta("15:19:55"), 99.0, 101.0, "G1", "40"),
        (day + pd.Timedelta("15:20:00.5"), 99.0, 101.0, "G1", "30"),
    ])
    trades = trades_frame([
        (day + pd.Timedelta("15:19:40"), 101.0, 1, "2", "G1", "40"),   # h10 → 15:19:50 OK, h30 → 15:20:10 cutoff 초과
        (day + pd.Timedelta("15:19:50"), 101.0, 1, "2", "G1", "40"),   # h10 → 15:20:00 (경계, 미래 호가 비연속)
    ])
    aligned, ex = align_with_exclusions(trades, quotes)
    assert aligned.mid_10.notna().tolist() == [True, False]
    assert aligned.mid_30.isna().all()
    assert aligned.exclusion_10.tolist()[1] == "future_quote_not_continuous"
    assert set(aligned.exclusion_30) == {"target_beyond_cutoff"}
    h30 = ex[ex.horizon == "30"].set_index("reason").n.to_dict()
    assert h30 == {"target_beyond_cutoff": 2, "eligible": 0}
    late = trades_frame([(day + pd.Timedelta("15:19:59"), 101.0, 1, "2", "G1", "40")])
    al, _ = align_with_exclusions(late, quotes.iloc[:2], horizons=(10,))
    assert al.exclusion_10.iloc[0] == "target_beyond_cutoff"


def test_no_quote_cases():
    trades = trades_frame([(BASE, 101.0, 1, "2", "G1", "40")])
    _, ex = align_with_exclusions(trades, quotes_frame([]), horizons=(10,))
    assert ex.set_index(["horizon", "reason"]).n.to_dict()[("all", "no_pre_quote")] == 1
    quotes = quotes_frame([(BASE - sec(1), 99.0, 101.0, "G1", "40")])
    al, _ = align_with_exclusions(trades, quotes, horizons=(10,))
    assert al.exclusion_10.iloc[0] == "no_future_quote" and np.isnan(al.mid_10.iloc[0])


def test_alignment_uses_exchange_time_order_and_ignores_other_boards():
    quotes = quotes_frame([
        (BASE + sec(11), 100.0, 102.0, "G1", "40"),
        (BASE, 99.0, 101.0, "G1", "40"),
        (BASE + us(10), 50.0, 51.0, "G4", "40"),                    # 다른 board 호가는 쓰지 않음
    ])
    trades = trades_frame([(BASE + sec(1), 101.0, 1, "2", "G1", "40"), (BASE + us(20), 99.0, 2, "1", "G1", "40")])
    al = align_trades_to_quotes_and_future_mid(trades, quotes, horizons=(10,))
    assert list(al.fill_quantity) == [2, 1]                          # 거래소 시각 순
    assert list(al.mid_pre) == [100.0, 100.0] and list(al.mid_10) == [101.0, 101.0]


def test_trade_spread_table_checks_identity_and_keeps_all_horizons():
    quotes = quotes_frame([(BASE, 99.0, 101.0, "G1", "40"), (BASE + sec(12), 100.0, 102.0, "G1", "40"),
                           (BASE + sec(40), 98.0, 100.0, "G1", "40")])
    trades = trades_frame([(BASE + sec(1), 101.0, 5, "2", "G1", "40"), (BASE + sec(1), 99.0, 1, "1", "G1", "40")])
    out, ex = trade_spread_table(trades, quotes)
    for h in (10, 30):
        np.testing.assert_allclose(out.effective_half_spread_bp,
                                   out[f"price_impact_{h}_bp"] + out[f"realized_half_spread_{h}_bp"], atol=1e-12)
    np.testing.assert_allclose(out.price_impact_10_bp, [100.0, -100.0])
    np.testing.assert_allclose(out.price_impact_30_bp, [-100.0, 100.0])
    assert {"q_time_pre", "q_time_future_10", "q_time_future_30", "fill_quantity"} <= set(out.columns)
