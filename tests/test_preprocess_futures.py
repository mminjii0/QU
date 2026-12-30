import numpy as np
import pandas as pd

from preprocess_futures import build_features, expiry_and_roll, prefix


def _quotes(times, sessions, bid1, ask1, qb1=10, qa1=10):
    n = len(times)
    d = {"timestamp": pd.to_datetime(times), "board_id": "G1", "session_id": sessions,
         "o_ask_1": 1, "o_bid_1": 3}
    for i in range(1, 6):
        d[f"p_bid_{i}"] = np.array(bid1, float) - (i - 1)
        d[f"p_ask_{i}"] = np.array(ask1, float) + (i - 1)
        d[f"q_bid_{i}"] = qb1 if i > 1 else np.array(qb1 if np.ndim(qb1) else [qb1] * n)
        d[f"q_ask_{i}"] = qa1 if i > 1 else np.array(qa1 if np.ndim(qa1) else [qa1] * n)
    return pd.DataFrame(d)


def _no_trades():
    return pd.DataFrame({"timestamp": pd.to_datetime([]), "board_id": [], "session_id": [],
                         "f_price": [], "f_quantity": [], "f_side": []})


GRID = pd.date_range("2026-09-01 09:05:00", periods=6, freq="s")


def test_ofi_resume_zero_and_fill_rules():
    times = ["2026-09-01 09:05:00.2", "2026-09-01 09:05:00.5",       # 09:05:01 칸
             "2026-09-01 09:05:01.5",                                  # VI(50) → 09:05:02 칸
             "2026-09-01 09:05:03.5"]                                  # 재개 첫 이벤트 → 09:05:04 칸
    q = _quotes(times, ["40", "40", "50", "40"], [100, 101, 101, 105], [102, 103, 103, 107],
                qb1=[10, 20, 20, 50])
    x = build_features(q, _no_trades(), GRID)
    # 09:05:01: 매수1호가 상승(100→101) → +새 잔량 20, 매도1 상승 → 0 (논문 식) ⇒ ofi_1 = 20
    assert x.loc["2026-09-01 09:05:01", "ofi_1"] == 20
    assert x.loc["2026-09-01 09:05:04", "ofi_1"] == 0            # VI 뒤 재개 첫 이벤트는 0
    assert x.loc["2026-09-01 09:05:03", "ofi_1"] == 0            # 이벤트 없는 초의 흐름은 0
    assert x.loc["2026-09-01 09:05:02", "halted"] == 1           # VI 중
    assert np.isnan(x.loc["2026-09-01 09:05:02", "mid_last"])
    assert abs(x.loc["2026-09-01 09:05:01", "mid"] - ((100 + 102) / 2 + (101 + 103) / 2) / 2) < 1e-9   # 1초 평균
    assert x.loc["2026-09-01 09:05:05", "mid_last"] == 106                                          # 직전 값 유지
    assert abs(x.loc["2026-09-01 09:05:01", "oqi"] - 0.5) < 1e-9                                     # (3-1)/(3+1)


def test_no_lookahead():
    times = [f"2026-09-01 09:05:0{s}.5" for s in range(5)]
    q = _quotes(times, ["40"] * 5, [100, 101, 102, 103, 104], [102, 103, 104, 105, 106])
    x1 = build_features(q, _no_trades(), GRID)
    q2 = q.copy()
    q2.loc[3:, ["p_bid_1", "p_ask_1"]] = [[1, 3], [1, 3]]
    x2 = build_features(q2, _no_trades(), GRID)
    pd.testing.assert_frame_equal(x1.iloc[:4], x2.iloc[:4])


def test_expiry_and_roll_and_prefix():
    dates = ["20260909", "20260910", "20260911", "20260914"]
    expiry, roll = expiry_and_roll(dates)
    assert expiry == {"20260910"} and roll == {"20260911"}
    assert prefix("KS005930F") == "005930F_" and prefix("KS200F") == "k200f_"
