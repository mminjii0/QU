"""Phase 1 연속형 지표와 짝지은 블록 부트스트랩.

ic   : 날짜 안에서 예측·실제를 백분위 순위로 바꾼 뒤 모든 날짜를 이어 붙여 한 번 계산한 피어슨 상관
       (확인 계획 3.2절 주 지표, taskb_sec.metrics_from 과 같음). 하루뿐이면 Spearman 상관과 같다.
mae, rmse : bp.
paired_block_ci : 두 예측(full, base)에 같은 재표본을 쓴다. 개선 = base 손실 − full 손실 (MAE·RMSE), full IC − base IC.
  순위는 원표본에서 한 번만 매기고 (taskb_sec 과 같음) 블록별 합계를 복원 추출한다. block = "30min" 또는 "date".
"""
import numpy as np
import pandas as pd

from taskb_sec import resample_weights

METRICS = ("mae", "rmse", "ic")


def _frame(y, pred, dates):
    t = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(pred, float),
                      "date": 0 if dates is None else np.asarray(dates)})
    return t[np.isfinite(t.y) & np.isfinite(t.p)]


def _sums(t):
    """행별 합계 성분: n, Σr_p, Σr_y, Σr_p², Σr_y², Σr_p·r_y, Σ|e|, Σe² (r = 날짜 안 백분위 순위)."""
    rp, ry = (t.groupby("date")[c].rank(pct=True).to_numpy() for c in ("p", "y"))
    e = (t.y - t.p).to_numpy()
    return np.column_stack([np.ones(len(t)), rp, ry, rp ** 2, ry ** 2, rp * ry, np.abs(e), e ** 2])


def _from_sums(s):
    n, sx, sy, sxx, syy, sxy, sae, sse = (s[..., j] for j in range(8))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
        return {"mae": sae / n, "rmse": np.sqrt(sse / n), "ic": ic}


def point_metrics(y, pred, dates=None):
    t = _frame(y, pred, dates)
    return {k: float(v) for k, v in _from_sums(_sums(t).sum(0)).items()}


def _improvement(full, base, metric):
    return full - base if metric == "ic" else base - full


def paired_block_ci(frame, y, pred_full, pred_base, metric, block="30min", n_boot=5000, seed=0):
    """frame: DatetimeIndex 를 가진 표. 반환 {estimate, low, high, n_blocks, n_boot}."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric}")
    ok = np.isfinite(frame[[y, pred_full, pred_base]].to_numpy(float)).all(1)
    f = frame[ok]
    dates = f.index.normalize()
    keys = dates if block == "date" else f.index.floor(block)
    sums = {}
    for name in (pred_full, pred_base):
        s = pd.DataFrame(_sums(_frame(f[y], f[name], dates)))
        sums[name] = s.groupby(np.asarray(keys)).sum()
    block_dates = pd.DatetimeIndex(sums[pred_full].index).normalize().to_numpy()
    w = resample_weights(block_dates, "block" if block != "date" else "day", n_boot, seed)
    a, b = (sums[n].to_numpy() for n in (pred_full, pred_base))
    est = _improvement(_from_sums(a.sum(0))[metric], _from_sums(b.sum(0))[metric], metric)
    boot = _improvement(_from_sums(w @ a)[metric], _from_sums(w @ b)[metric], metric)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(est), "low": float(lo), "high": float(hi), "n_blocks": int(len(a)), "n_boot": int(n_boot)}
