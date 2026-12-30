"""Phase 2 체결 신호 평가 (설계 9.3·9.4절, 구현계획 Task 8). canonical 초 단위 예측과 Task 7 체결 행(phase2_spreads)을 받는다.

신호: r_etf_hat = target r_etf 예측 (주), hybrid_nav_plus_direct_delta = r_nav 예측 + 직접 delta_gap 예측 (탐색). M00·M10 만.
주 셀: expanding-origin · LightGBM · r_etf_hat · h10 (variation_tags = trade_primary). 체결 분석 전체가 실무 보조분석이므로
analysis_role 은 hybrid 만 exploratory, 나머지는 secondary.
시각: signal_time = ceil(거래소 f_time) − 1초 (끝난 마지막 (t−1, t] 구간). 신호 격자 밖 체결은 before/after_signal_grid 로 제외·집계,
격자 안인데 신호가 없으면 ValueError.
breakpoint: Phase 1 개발 OOF 로 (model_kind, feature_set, horizon, signal_name)별 signed·absolute 분위수. decile 은
searchsorted(side="right") + 1 (경계값은 위 구간), coverage 는 |신호| ≥ absolute breakpoint. 평가기간 분위수는 쓰지 않는다.
미래 mid 수익률 = (mid_h − mid_pre) / mid_pre × 10⁴ bp. alignment_score = −q · 신호 (maker_side = −q). 최적 임계값은 고르지 않는다.
QI 포함·제외 구간: 체결이 있는 신호 초마다 최대 한 번, 초당 하나인 r_mid (Phase 1 r_etf 실제값) 로
  [D10 조건부 평균 − D1 조건부 평균]의 M10 − M00 차이 → 격자 모든 초 → paired stationary bootstrap.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_inference import paired_stationary_interval
from phase2_raw_io import normalize_f_side

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SIGNAL_SETS = ("M00", "M10")
PRIMARY_SIGNAL, HYBRID_SIGNAL = "r_etf_hat", "hybrid_nav_plus_direct_delta"
BP_KEYS = ["model_kind", "feature_set", "horizon", "signal_name"]
GROUP = ["protocol", "model_kind", "horizon", "signal_name", "feature_set"]
WEIGHTS = ("equal", "quantity")
PRIMARY_CELL = {"protocol": "expanding", "model_kind": "lightgbm", "horizon": 10, "signal_name": PRIMARY_SIGNAL}
MEAN_BLOCK_SECONDS = 1800


# ---------------------------------------------------------------- 신호

def make_signals(predictions: pd.DataFrame) -> pd.DataFrame:
    """canonical 예측 → 신호 긴 표 [date, timestamp, protocol, model_kind, feature_set, horizon, signal_name, y_pred]."""
    p = predictions[predictions.feature_set.isin(SIGNAL_SETS)]
    keys = ["protocol", "model_kind", "feature_set", "horizon"]
    parts = []
    for k, g in p.groupby(keys, sort=True):
        w = g.pivot(index=["date", "timestamp", "row_id"], columns="target", values="y_pred")
        missing = {"r_etf", "r_nav", "delta_gap"} - set(w.columns)
        if missing or w[["r_etf", "r_nav", "delta_gap"]].isna().any().any():
            raise ValueError(f"signals need aligned r_etf, r_nav, delta_gap predictions: {k}")
        w = w.reset_index().sort_values("timestamp", kind="stable")
        base = w[["date", "timestamp"]].assign(**dict(zip(keys, k)))
        parts.append(base.assign(signal_name=PRIMARY_SIGNAL, y_pred=w["r_etf"].to_numpy()))
        parts.append(base.assign(signal_name=HYBRID_SIGNAL, y_pred=(w["r_nav"] + w["delta_gap"]).to_numpy()))
    cols = ["date", "timestamp", "protocol", "model_kind", "feature_set", "horizon", "signal_name", "y_pred"]
    return pd.concat(parts, ignore_index=True)[cols]


def align_signals_with_exclusions(trades, signals):
    """(신호를 붙인 격자 안 체결, 제외 사유표 [reason, n]). signals 는 한 신호 계열 (초마다 하나)."""
    sig = signals.drop(columns=[c for c in ("date",) if c in signals]).rename(columns={"timestamp": "signal_time"})
    if sig.signal_time.duplicated().any():
        raise ValueError("signals must have exactly one signal per second")
    out = trades.copy()
    out["signal_time"] = out["f_time"].dt.ceil("s") - pd.Timedelta(seconds=1)   # last fully completed (t-1, t] interval
    day = sig.signal_time.dt.normalize()
    span = sig.groupby(day).signal_time.agg(["min", "max"])
    tday = out.signal_time.dt.normalize()
    if not tday.isin(span.index).all():
        raise ValueError(f"no signals for trade dates: {sorted(set(tday[~tday.isin(span.index)].dt.strftime('%Y%m%d')))}")
    lo, hi = tday.map(span["min"]), tday.map(span["max"])
    reason = np.where(out.signal_time < lo, "before_signal_grid", np.where(out.signal_time > hi, "after_signal_grid", ""))
    keep = reason == ""
    extra = [c for c in sig.columns if c == "signal_time" or c not in out.columns]
    merged = out[keep].merge(sig[extra], on="signal_time", how="left", validate="many_to_one")
    if merged["y_pred"].isna().any():
        raise ValueError("missing pre-trade signal")
    counts = [{"reason": r, "n": int(n)} for r, n in pd.Series(reason[~keep]).value_counts().items()]
    counts.append({"reason": "eligible", "n": int(keep.sum())})
    return merged, pd.DataFrame(counts, columns=["reason", "n"])


def align_signals_to_trades(trades, signals):
    return align_signals_with_exclusions(trades, signals)[0]


# ---------------------------------------------------------------- breakpoint

def fit_signal_breakpoints(dev_oof, *, quantiles=QUANTILES):
    records = []
    for key, group in dev_oof.groupby(BP_KEYS, sort=True):
        for breakpoint_type, series in (("signed", group["y_pred"]), ("absolute", group["y_pred"].abs())):
            values = series.quantile(list(quantiles))
            for quantile, value in values.items():
                records.append({"model_kind": key[0], "feature_set": key[1], "horizon": int(key[2]),
                                "signal_name": key[3], "breakpoint_type": breakpoint_type,
                                "quantile": float(quantile), "value": float(value)})
    return records


def write_breakpoints(records, path):
    Path(path).write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _lookup(breakpoints, key, breakpoint_type):
    vals = sorted((r["quantile"], r["value"]) for r in breakpoints
                  if (r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"], r["breakpoint_type"])
                  == (*key, breakpoint_type))
    if len(vals) != len(QUANTILES):
        raise KeyError(f"no frozen {breakpoint_type} breakpoints for {key}")
    return np.array([v for _, v in vals])


def assign_signal_deciles(frame, breakpoints) -> pd.Series:
    out = pd.Series(0, index=frame.index, dtype=int)
    for key, g in frame.groupby(BP_KEYS, sort=False):
        key = (key[0], key[1], int(key[2]), key[3])
        bp = _lookup(breakpoints, key, "signed")
        out.loc[g.index] = np.searchsorted(bp, g["y_pred"].to_numpy(float), side="right") + 1
    return out


# ---------------------------------------------------------------- 요약

def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.nan
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))


def _weights(g, weight):
    if weight not in WEIGHTS:
        raise ValueError(f"weight must be one of {WEIGHTS}")
    if weight == "equal":
        return np.ones(len(g))
    w = g["fill_quantity"].to_numpy(float)
    if not (w > 0).all():
        raise ValueError("quantity weighting needs strictly positive fill_quantity")
    return w


def role_tags(protocol, model_kind, horizon, signal_name, *, weight=None, table=None, block_seconds=None):
    """체결 분석은 실무 보조분석: 확증 대상이 아니다 (confirmatory_eligible=False, decision_pass·gate 열 NA).
    tag 순서 고정: trade_primary | exploratory_signal, robustness_protocol, secondary_horizon, robustness_model,
    robustness_weighting, sensitivity_block, descriptive_frontier."""
    tags = ["exploratory_signal" if signal_name == HYBRID_SIGNAL else "trade_primary"]
    if protocol != PRIMARY_CELL["protocol"]:
        tags.append("robustness_protocol")
    if int(horizon) != PRIMARY_CELL["horizon"]:
        tags.append("secondary_horizon")
    if model_kind != PRIMARY_CELL["model_kind"]:
        tags.append("robustness_model")
    if weight == "quantity":
        tags.append("robustness_weighting")
    if block_seconds is not None and int(block_seconds) != MEAN_BLOCK_SECONDS:
        tags.append("sensitivity_block")
    if table in ("decile", "coverage"):
        tags.append("descriptive_frontier")
    return {"analysis_role": "exploratory" if signal_name == HYBRID_SIGNAL else "secondary",
            "variation_tags": "|".join(tags), "confirmatory_eligible": False, "decision_pass": pd.NA,
            "gate_hypothesis": pd.NA, "gate_passed": pd.NA}


def _metrics(g, h):
    fut = (g[f"mid_{h}"].to_numpy(float) - g["mid_pre"].to_numpy(float)) / g["mid_pre"].to_numpy(float) * 1e4
    return {"effective_half_spread_bp": g["effective_half_spread_bp"].to_numpy(float),
            f"price_impact_{h}_bp": g[f"price_impact_{h}_bp"].to_numpy(float),
            f"realized_half_spread_{h}_bp": g[f"realized_half_spread_{h}_bp"].to_numpy(float),
            f"future_mid_return_{h}_bp": fut}


def _summary(sel, metrics, w, h):
    return {"n_trades": int(sel.sum()), "volume": float(w["volume"][sel].sum()),
            "n_markout": int((sel & np.isfinite(metrics[f"future_mid_return_{h}_bp"])).sum()),
            **{k: weighted_mean(v[sel], w["w"][sel]) for k, v in metrics.items()}}


def spread_by_signal_decile(aligned, breakpoints, weight):
    rows = []
    for key, g in aligned.groupby(GROUP, sort=True):
        h = int(key[2])
        w = {"w": _weights(g, weight), "volume": g["fill_quantity"].to_numpy(float)}
        dec = assign_signal_deciles(g, breakpoints).to_numpy()
        m = _metrics(g, h)
        for d in range(1, 11):
            rows.append(dict(zip(GROUP, key)) | {"weight": weight, "decile": d} | _summary(dec == d, m, w, h)
                        | role_tags(*key[:4], weight=weight, table="decile"))
    return pd.DataFrame(rows)


def coverage_markout_curve(aligned, breakpoints, weight):
    rows = []
    for key, g in aligned.groupby(GROUP, sort=True):
        h = int(key[2])
        w = {"w": _weights(g, weight), "volume": g["fill_quantity"].to_numpy(float)}
        bp = _lookup(breakpoints, (key[1], key[4], h, key[3]), "absolute")
        y = g["y_pred"].to_numpy(float)
        align = -normalize_f_side(g["f_side"]) * y
        m = _metrics(g, h)
        for quantile, cutoff in zip(QUANTILES, bp):
            sel = np.abs(y) >= cutoff
            for side, mask in (("all", sel), ("favorable", sel & (align > 0)), ("adverse", sel & (align < 0)),
                               ("zero", sel & (align == 0))):
                rows.append(dict(zip(GROUP, key)) | {"weight": weight, "quantile": quantile, "cutoff": float(cutoff),
                                                     "side": side, "n_eligible": len(g),
                                                     "fraction_of_eligible": float(mask.sum() / len(g))}
                            | {("n_selected" if k == "n_trades" else "volume_selected" if k == "volume" else k): v
                               for k, v in _summary(mask, m, w, h).items()}
                            | role_tags(*key[:4], weight=weight, table="coverage"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- QI 포함·제외 차이 구간

def mid_return_grid(predictions, *, protocol="expanding", model_kind="lightgbm", horizon=10):
    """신호 격자의 모든 초와 초당 하나인 미래 mid 수익률 r_mid = Phase 1 r_etf 실제값 (canonical y_true, t → t+h, bp)."""
    p = predictions[(predictions.protocol == protocol) & (predictions.model_kind == model_kind)
                    & (predictions.horizon == horizon) & (predictions.target == "r_etf")
                    & (predictions.feature_set == "M00")]
    if p.timestamp.duplicated().any():
        raise ValueError("one r_etf row per second expected")
    return p[["date", "timestamp"]].assign(r_mid=p.y_true.to_numpy(float)).sort_values("timestamp").reset_index(drop=True)


def _second_indicators(cell_fs, breakpoints):
    """체결이 있는 신호 초마다 한 행: 그 초의 신호 decile 이 D10·D1 인지 (같은 초의 체결은 신호가 같아 한 번만 센다)."""
    g = cell_fs.drop_duplicates("signal_time")
    per = cell_fs.groupby("signal_time").y_pred.nunique()
    if (per > 1).any():
        raise ValueError("trades in one signal second carry different signals")
    dec = assign_signal_deciles(g, breakpoints).to_numpy()
    return pd.DataFrame({"d10": (dec == 10).astype(float), "d1": (dec == 1).astype(float)},
                        index=pd.Index(g.signal_time.to_numpy(), name="timestamp"))


def _conditional_spread(f, fs):
    r = f["r_mid"]
    return (r * f[f"d10_{fs}"]).sum() / f[f"d10_{fs}"].sum() - (r * f[f"d1_{fs}"]).sum() / f[f"d1_{fs}"].sum()


def qi_decile_spread_interval(aligned, breakpoints, grid, *, mean_block=MEAN_BLOCK_SECONDS, n_boot=2000, seed=0):
    """주 셀 (expanding·LightGBM·r_etf_hat·h10) 의 QI 포함·제외 차이와 paired stationary-bootstrap 구간.

    grid: mid_return_grid() 의 [date, timestamp, r_mid] — 신호 격자의 모든 초, r_mid 는 초당 하나.
    모델 m 마다 체결이 하나 이상 있는 신호 초만 D10·D1 지시값을 가진다 (초당 최대 한 번, 체결 수·거래량 가중 없음).
    통계량 = [Σ1(D10)r / Σ1(D10) − Σ1(D1)r / Σ1(D1)]_M10 − [·]_M00. 체결 없는 초는 0 으로 남아 블록이 실제 시간을 따른다.
    """
    cell = aligned
    for k, v in PRIMARY_CELL.items():
        cell = cell[cell[k] == v]
    h = PRIMARY_CELL["horizon"]
    if grid.timestamp.duplicated().any() or grid.r_mid.isna().any():
        raise ValueError("grid needs one finite r_mid per second")
    frame = grid[["date", "timestamp", "r_mid"]].set_index("timestamp")
    for fs in SIGNAL_SETS:
        ind = _second_indicators(cell[cell.feature_set == fs], breakpoints)
        if not ind.index.isin(frame.index).all():
            raise ValueError("trade signal seconds fall outside the signal grid")
        frame = frame.join(ind.add_suffix(f"_{fs}"), how="left")
    frame = frame.fillna({c: 0.0 for c in frame.columns if c.startswith(("d10_", "d1_"))}).reset_index()
    stat = lambda f: float(_conditional_spread(f, "M10") - _conditional_spread(f, "M00"))
    r = paired_stationary_interval(frame, statistic=stat, mean_block=mean_block, n_boot=n_boot, seed=seed)
    return pd.DataFrame([{**PRIMARY_CELL, "comparison": "M10-M00", "weight": "per_second",
                          "metric": f"d10_minus_d1_mid_return_{h}_bp_diff", "inference_method": "stationary",
                          "mean_block_seconds": int(mean_block), "estimate": r.estimate, "lower": r.lower,
                          "upper": r.upper, "n_boot_requested": r.n_boot_requested, "n_boot_valid": r.n_boot_valid,
                          "n_boot_dropped": r.n_boot_dropped, "n_seconds": int(len(frame)),
                          "n_trade_seconds": int(cell[cell.feature_set == "M10"].signal_time.nunique()),
                          **{f"n_d10_{fs}": int(frame[f"d10_{fs}"].sum()) for fs in SIGNAL_SETS},
                          **{f"n_d1_{fs}": int(frame[f"d1_{fs}"].sum()) for fs in SIGNAL_SETS},
                          **role_tags(*PRIMARY_CELL.values(), block_seconds=mean_block)}])
