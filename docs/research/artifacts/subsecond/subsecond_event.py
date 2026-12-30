"""이벤트 수준(ms) 괴리 상태 지속시간: ETF·구성종목의 모든 호가 갱신 시각을 합쳐 연속 시간으로 잰다.

개발 날짜만(≤20260918). 사용: python subsecond_event.py <QU 폴더> <출력 json> <날짜> [<날짜> ...]
괴리는 이벤트 사이에서 일정(구간별 상수)하므로 상태 구간의 길이를 정확한 시각 차이로 계산한다.
기준선(30분 평균)은 기존 1초 값을 쓰고, (t-1,t] 안의 시각에는 b_{t-1} 을 쓴다(과거만). 정수초 시각도 평가 지점에 넣는다.
"""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

QU, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DATES = sys.argv[3:]
DEV_LAST = "20260918"
ETF = "091160"
K_SIGMA = (1.0, 2.0)


def runs_of(b):
    if not b.any():
        return np.empty(0, int), np.empty(0, int)
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def quote_mid(z, P, tk, date):
    name = f"KODEX 반도체/Quote/KS{tk}/{date}.parquet"
    if name not in z.NameToInfo:
        return None
    q = P.read_parquet(z, name, ["timestamp", "board_id", "session_id", "p_ask_1", "p_bid_1"])
    g1 = q[q.board_id == "G1"].sort_values("timestamp", kind="stable")
    q = g1[g1.session_id == "40"]
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)]
    return q.timestamp.to_numpy("datetime64[ns]").astype("int64"), ((q.p_ask_1 + q.p_bid_1) / 2).to_numpy(float)


def asof(ts, val, g_ns):
    idx = np.searchsorted(ts, g_ns, side="right") - 1
    out = np.full(len(g_ns), np.nan)
    ok = idx >= 0
    out[ok] = val[idx[ok]]
    return out


def run_day(date, sigma):
    assert date <= DEV_LAST, f"평가 구간 접근 금지: {date}"
    sys.path.insert(0, str(QU))
    import preprocess as P
    import fv_analysis as F
    from dataset import DEV
    assert date in DEV
    z = zipfile.ZipFile(QU / "KODEX 반도체.zip")
    nz = zipfile.ZipFile(QU / "koscom_nav.zip")
    kn = P.read_parquet(nz, f"koscom_nav/{date}.parquet", ["timestamp", "info_distribution_time", "nav", "previous_nav"])
    pdf = P.pdf_info(z, date, kn.previous_nav.iloc[0] / 100)
    proc = pd.read_parquet(QU / "processed" / f"{date}.parquet")
    p1 = proc["premium_bps"].to_numpy(float)
    devs = F.all_deviations(F.load(), F.REF_FV)
    base1 = p1 - devs[date].to_numpy(float)
    start = proc.index[0].value
    n1 = len(proc)
    SEC = 10**9
    end = start + (n1 - 1) * SEC

    etf = quote_mid(z, P, ETF, date)
    cons = {tk: quote_mid(z, P, tk, date) for tk in pdf["shares"]}
    fallback = {tk: proc[f"{tk}_last"].fillna(pdf["base"][tk]).to_numpy(float) for tk in pdf["shares"]}

    parts = [etf[0]] + [c[0] for c in cons.values() if c is not None] + [start + np.arange(n1, dtype="int64") * SEC]
    t = np.unique(np.concatenate(parts))
    t = t[(t >= start) & (t <= end)]
    N = len(t)
    off = (t - start) / SEC
    seg = np.clip(np.ceil(off).astype(int) - 1, 0, n1 - 1)
    etf_mid = asof(etf[0], etf[1], t)
    nav = np.full(N, pdf["cash"], float)
    for tk, sh in pdf["shares"].items():
        m = np.full(N, np.nan) if cons[tk] is None else asof(cons[tk][0], cons[tk][1], t)
        nanm = np.isnan(m)
        m[nanm] = fallback[tk][seg[nanm]]
        nav += sh * m
    nav /= pdf["cu"]
    prem = (etf_mid / nav - 1) * 1e4
    # 검증: 정수초 시각 값이 기존 1초 괴리와 같은가
    bidx = np.flatnonzero((t - start) % SEC == 0)
    bsec = (t[bidx] - start) // SEC
    diff = np.abs(prem[bidx] - p1[bsec])
    okd = np.isfinite(diff)
    res = {"date": date, "n_points": int(N), "n_events_etf": int(len(etf[0])),
           "validate": {"matching_0.05bp": float((diff[okd] < 0.05).mean()), "p99_abs_diff_bp": float(np.quantile(diff[okd], 0.99))}}
    dev = prem - base1[seg]
    dt = np.diff(np.concatenate([t, [end]])) / SEC                     # 각 점의 상태가 유지되는 시간(초)
    res["median_event_gap_ms"] = float(np.median(np.diff(t)) / 1e6)
    for k in K_SIGMA:
        thr = k * sigma
        on = np.isfinite(dev) & (np.abs(dev) >= thr)
        st, en = runs_of(on)
        t_st = t[st]
        t_en = np.where(en < N, t[np.minimum(en, N - 1)], end)
        L = (t_en - t_st) / SEC
        first_boundary = start + np.ceil((t_st - start) / SEC) * SEC
        visible = first_boundary < t_en                                  # 구간 안에 정수초 시각이 있는가
        o1 = on[bidx]                                                    # 정수초 시각의 상태 = 1초 격자 상태
        st1, en1 = runs_of(o1)
        L1 = (en1 - st1) * 1.0
        # 1초 구간 (s, s+1] 안에서 상태였지만 초 끝 시각엔 상태가 아니었던 초
        is_end = (t - start) % SEC == 0
        df = pd.DataFrame({"seg": seg, "on": on, "end": is_end})
        any_on = df[~df.end].groupby("seg").on.any()
        end_on = pd.Series(o1[1:], index=range(n1 - 1))
        hidden = int((any_on.reindex(end_on.index, fill_value=False) & ~end_on).sum())
        res[f"{k:g}sigma"] = {
            "thr_bp": thr, "runs_event": int(len(L)), "runs_1s_grid": int(len(L1)),
            "median_len_event_s": float(np.median(L)), "mean_len_event_s": float(L.mean()),
            "p10_len_event_s": float(np.quantile(L, 0.1)), "p90_len_event_s": float(np.quantile(L, 0.9)),
            "median_len_1s_s": float(np.median(L1)), "mean_len_1s_s": float(L1.mean()),
            "share_runs_lt_1s": float((L < 1).mean()), "share_runs_lt_100ms": float((L < 0.1).mean()),
            "share_runs_invisible_on_1s_grid": float((~visible).mean()),
            "share_state_time_in_invisible_runs": float(L[~visible].sum() / L.sum()),
            "time_share_in_runs_ge1s": float(L[L >= 1].sum() / L.sum()), "time_share_in_runs_ge2s": float(L[L >= 2].sum() / L.sum()),
            "time_share_in_runs_ge2s_1s_grid": float(L1[L1 >= 2].sum() / L1.sum()),
            "share_runs_ge2s": float((L >= 2).mean()), "share_runs_ge2s_1s_grid": float((L1 >= 2).mean()),
            "state_time_event_s": float(dt[on].sum()), "state_time_1s_grid_s": float(o1.sum()),
            "seconds_with_hidden_state": hidden, "seconds_total": int(n1 - 1),
        }
    return res


if __name__ == "__main__":
    sys.path.insert(0, str(QU))
    import fv_analysis as F
    from dataset import TRAIN
    dv = F.all_deviations(F.load(), F.REF_FV)
    sigma = float(np.std(np.concatenate([dv[d].dropna().to_numpy() for d in TRAIN])))
    print("sigma_raw", sigma, flush=True)
    with ProcessPoolExecutor(len(DATES)) as ex:
        results = list(ex.map(run_day, DATES, [sigma] * len(DATES)))
    OUT.write_text(json.dumps({"sigma_bp": sigma, "days": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ALL_DONE", len(results))
