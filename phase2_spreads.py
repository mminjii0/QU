"""Phase 2 체결 단위 스프레드 분해 (설계 9.1·9.2절, 구현계획 Task 7). DataFrame 을 받는 순수 함수이며 ZIP 을 직접 열지 않는다.

입력 (phase2_raw_io.load_fill_frame / load_quote_frame 형식, 시각은 거래소 시각):
  trades: f_time, trade_price, fill_quantity, f_side [, board_id, session_id 또는 continuous]
  quotes: q_time, bid1, ask1 [, board_id, session_id]
규칙:
  - 연속매매 체결만 (board_id = G1, session_id = 40). 그 밖은 non_continuous_trade.
  - 체결 직전 호가: G1 호가 중 q_time < f_time 인 마지막 하나 (같은 시각·이후 호가는 쓰지 않음). 그 호가가 session 40 이 아니거나
    잠김·교차·0 이하이면 더 이전 호가를 찾지 않고 체결을 제외한다. mid_pre = (bid1 + ask1) / 2.
  - 미래 호가: q_time ≥ f_time + h 인 첫 G1 호가. f_time + h 가 15:20:00 을 넘거나, 없거나, 유효하지 않으면 그 시계만 NA (체결 행은 남김).
  - 같은 초의 체결을 합치지 않는다. 제외 사유는 (시계, 사유)별 개수로 집계한다.
지표 (bp, q = +1 매수 주도 / −1 매도 주도, M = mid):
  effective_half_spread = q (P − M_pre) / M_pre, price_impact_h = q (M_h − M_pre) / M_pre, realized_half_spread_h = q (P − M_h) / M_pre
  effective = price_impact + realized 항등식을 검사한다.
"""
import numpy as np
import pandas as pd

from phase2_raw_io import CONTINUOUS_BOARD, CONTINUOUS_SESSION, normalize_f_side
from preprocess import GRID_END

HORIZONS = (10, 30)
TARGET_CUTOFF = pd.Timedelta(GRID_END)          # 15:20:00
IDENTITY_TOL_BP = 1e-9


def add_spread_components(trades, *, horizon: int):
    if horizon not in {10, 30}:
        raise ValueError("horizon must be 10 or 30")
    out = trades.copy()
    q = normalize_f_side(out["f_side"])
    denom = out["mid_pre"].to_numpy(dtype=float)
    trade = out["trade_price"].to_numpy(dtype=float)
    future = out[f"mid_{horizon}"].to_numpy(dtype=float)
    out["effective_half_spread_bp"] = q * (trade - denom) / denom * 1e4
    out[f"price_impact_{horizon}_bp"] = q * (future - denom) / denom * 1e4
    out[f"realized_half_spread_{horizon}_bp"] = q * (trade - future) / denom * 1e4
    return out


def _continuous_trades(t):
    if "continuous" in t:
        return t["continuous"].to_numpy(bool)
    if {"board_id", "session_id"} <= set(t.columns):
        return ((t.board_id == CONTINUOUS_BOARD) & (t.session_id == CONTINUOUS_SESSION)).to_numpy()
    return np.ones(len(t), bool)


def _quote_book(quotes):
    q = quotes
    if "board_id" in q:
        q = q[q.board_id == CONTINUOUS_BOARD]
    q = q.sort_values("q_time", kind="stable").reset_index(drop=True)
    bid, ask = q.bid1.to_numpy(float), q.ask1.to_numpy(float)
    priced = (bid > 0) & (ask > 0) & (ask > bid)
    cont = (q.session_id == CONTINUOUS_SESSION).to_numpy() if "session_id" in q else np.ones(len(q), bool)
    return q, q.q_time.to_numpy().astype("datetime64[us]"), bid, ask, priced, cont


def align_with_exclusions(trades, quotes, *, horizons=HORIZONS):
    """(정렬된 적격 체결, 제외 사유표 [horizon, reason, n]). horizon 이 'all' 인 행은 체결 단위 제외, 나머지는 시계별 NA."""
    t = trades.sort_values("f_time", kind="stable").reset_index(drop=True)
    q, qt, bid, ask, priced, qcont = _quote_book(quotes)
    ft = t.f_time.to_numpy().astype("datetime64[us]")
    reason = np.full(len(t), "", dtype=object)
    reason[~_continuous_trades(t)] = "non_continuous_trade"
    i = np.searchsorted(qt, ft, side="left") - 1                 # q_time < f_time 인 마지막 호가
    ii = np.clip(i, 0, None)
    reason[(reason == "") & (i < 0)] = "no_pre_quote"
    if len(q):
        reason[(reason == "") & ~qcont[ii]] = "pre_quote_not_continuous"
        reason[(reason == "") & ~priced[ii]] = "pre_quote_locked_crossed_or_nonpositive"
    keep = reason == ""
    rows = [{"horizon": "all", "reason": r, "n": int(n)} for r, n in pd.Series(reason[~keep]).value_counts().items()]
    rows.append({"horizon": "all", "reason": "eligible", "n": int(keep.sum())})

    out = t[keep].reset_index(drop=True)
    ft, ii = ft[keep], ii[keep]
    out["q_time_pre"] = qt[ii] if len(q) else np.array([], "datetime64[us]")
    out["bid_pre"], out["ask_pre"] = bid[ii], ask[ii]
    out["mid_pre"] = (out.bid_pre + out.ask_pre) / 2
    day = ft.astype("datetime64[D]").astype("datetime64[us]")
    cutoff = day + np.timedelta64(int(TARGET_CUTOFF / pd.Timedelta(microseconds=1)), "us")
    for h in horizons:
        target = ft + np.timedelta64(h, "s")
        j = np.searchsorted(qt, target, side="left")             # q_time ≥ f_time + h 인 첫 호가
        jj = np.clip(j, 0, max(len(q) - 1, 0))
        why = np.full(len(out), "", dtype=object)
        why[target > cutoff] = "target_beyond_cutoff"
        why[(why == "") & (j >= len(q))] = "no_future_quote"
        if len(q):
            why[(why == "") & ~qcont[jj]] = "future_quote_not_continuous"
            why[(why == "") & ~priced[jj]] = "future_quote_locked_crossed_or_nonpositive"
        ok = why == ""
        out[f"q_time_future_{h}"] = pd.Series(np.where(ok, qt[jj] if len(q) else target, np.datetime64("NaT", "us")),
                                              dtype="datetime64[us]")
        out[f"mid_{h}"] = np.where(ok, (bid[jj] + ask[jj]) / 2 if len(q) else np.nan, np.nan)
        out[f"exclusion_{h}"] = pd.array(np.where(ok, None, why), dtype="string")
        rows += [{"horizon": str(h), "reason": r, "n": int(n)} for r, n in pd.Series(why[~ok]).value_counts().items()]
        rows.append({"horizon": str(h), "reason": "eligible", "n": int(ok.sum())})
    return out, pd.DataFrame(rows, columns=["horizon", "reason", "n"])


def align_trades_to_quotes_and_future_mid(trades, quotes, *, horizons=HORIZONS):
    """Use the latest quote strictly before each f_time and first quote at/after f_time+h."""
    return align_with_exclusions(trades, quotes, horizons=horizons)[0]


def trade_spread_table(trades, quotes, *, horizons=HORIZONS):
    """체결마다 직전 호가, effective_half_spread_bp, price_impact_{h}_bp, realized_half_spread_{h}_bp 와 제외 사유표."""
    out, exclusions = align_with_exclusions(trades, quotes, horizons=horizons)
    for h in horizons:
        out = add_spread_components(out, horizon=h)
        ok = out[f"mid_{h}"].notna().to_numpy()
        gap = (out.effective_half_spread_bp - out[f"price_impact_{h}_bp"] - out[f"realized_half_spread_{h}_bp"]).abs()
        if (gap[ok] > IDENTITY_TOL_BP).any():
            raise AssertionError(f"effective = impact + realized identity violated at h{h}: max {gap[ok].max()}")
    return out, exclusions
