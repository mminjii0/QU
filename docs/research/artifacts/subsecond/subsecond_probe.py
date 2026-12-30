"""1초 미만 괴리 확인: 원자료(ms)로 NAV·괴리를 0.1초(보조 0.01초) 격자로 다시 만들어 1초 격자와 비교한다.

개발 날짜만(≤20260918). 사용: python subsecond_probe.py <QU 폴더> <출력 json> <날짜> [<날짜> ...]
기준선(30분 평균)은 기존 1초 파이프라인 값(fv_analysis)을 그대로 쓰고, 격자점 g∈(t-1,t] 에는 b_{t-1} 을 쓴다(과거만).
σ 는 학습 11일 원시 평소 대비 괴리의 표준편차(3.57bp, fv_analysis 와 같은 정의로 계산).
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
    """불리언 배열의 True 연속 구간 [start, end)."""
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
    ts = q.timestamp.to_numpy("datetime64[ns]").astype("int64")
    return ts, ((q.p_ask_1 + q.p_bid_1) / 2).to_numpy(float)


def asof(ts, val, g_ns):
    idx = np.searchsorted(ts, g_ns, side="right") - 1          # 격자 시각과 같은 시각의 이벤트 포함 (구간 (t-1,t] 끝)
    out = np.full(len(g_ns), np.nan)
    ok = idx >= 0
    out[ok] = val[idx[ok]]
    return out


def run_day(date, sigma, steps=(0.1, 0.01)):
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
    p1 = proc["premium_bps"].to_numpy(float)                    # 기존 1초 괴리
    days = F.load()
    devs = F.all_deviations(days, F.REF_FV)
    dev1 = devs[date].to_numpy(float)
    base1 = p1 - dev1                                           # 기존 30분 기준선 (1초 격자)
    start = proc.index[0]
    n1 = len(proc)
    res = {"date": date, "n_seconds": int(n1)}

    etf = quote_mid(z, P, ETF, date)
    cons = {tk: quote_mid(z, P, tk, date) for tk in pdf["shares"]}
    fallback = {tk: proc[f"{tk}_last"].fillna(pdf["base"][tk]).to_numpy(float) for tk in pdf["shares"]}

    for step in steps:
        R = int(round(1 / step))
        N = (n1 - 1) * R + 1
        g_ns = start.value + (np.arange(N) * int(step * 1e9)).astype("int64")
        off = np.arange(N) / R
        seg = np.clip(np.ceil(off).astype(int) - 1, 0, n1 - 1)  # 격자점이 속한 1초 구간 (t-1,t] 의 시작 인덱스 t-1
        etf_mid = asof(etf[0], etf[1], g_ns)
        nav = np.full(N, pdf["cash"], float)
        for tk, sh in pdf["shares"].items():
            m = np.full(N, np.nan) if cons[tk] is None else asof(cons[tk][0], cons[tk][1], g_ns)
            nanm = np.isnan(m)
            m[nanm] = fallback[tk][seg[nanm]]
            nav += sh * m
        nav /= pdf["cu"]
        prem = (etf_mid / nav - 1) * 1e4
        # 검증: 정수초 격자점 값이 기존 1초 괴리와 같은가
        bd = prem[::R]
        diff = np.abs(bd - p1)
        ok1 = np.isfinite(diff)
        res[f"step{step}_validate"] = {"matching_0.05bp": float((diff[ok1] < 0.05).mean()), "median_abs_diff_bp": float(np.median(diff[ok1])),
                                       "p99_abs_diff_bp": float(np.quantile(diff[ok1], 0.99))}
        dev = prem - base1[seg]
        out = {}
        # 1초 안에서의 움직임
        sec_id = seg                                            # 같은 (t-1,t] 구간
        d_end = dev[np.minimum((seg + 1) * R, N - 1)]
        within = dev - d_end
        ok = np.isfinite(within) & np.isfinite(d_end)
        seg_df = pd.DataFrame({"s": sec_id[ok], "d": dev[ok]})
        rng = seg_df.groupby("s").d.agg(lambda x: x.max() - x.min())
        out["intra_second_range_bp"] = {"median": float(rng.median()), "p90": float(rng.quantile(0.9)), "p99": float(rng.quantile(0.99))}
        out["intra_second_dev_from_end_sd_bp"] = float(within[ok].std())
        # 10초 Δ(괴리 변화)의 크기 대비
        out["delta10_sd_bp_1s_grid"] = float(np.nanstd(p1[10:] - p1[:-10]))
        for k in K_SIGMA:
            thr = k * sigma
            on = np.isfinite(dev) & (np.abs(dev) >= thr)
            st, en = runs_of(on)
            L = (en - st) * step
            visible = (np.ceil(st / R) * R) < en                # 구간 안에 정수초 격자점이 있는가
            o1 = on[::R]
            st1, en1 = runs_of(o1)
            L1 = (en1 - st1) * 1.0
            # 1초 안에서 한 번이라도 상태였던 초 vs 초 끝 시점에 상태인 초
            any_on = pd.Series(on[ok]).groupby(seg[ok]).any()
            end_on = pd.Series(on[np.minimum((np.arange(n1) + 1) * R, N - 1)], index=range(n1))
            hidden = (any_on & ~end_on.reindex(any_on.index)).sum()
            out[f"{k:g}sigma"] = {
                "thr_bp": thr,
                "runs_fine": int(len(L)), "runs_1s_grid": int(len(L1)),
                "median_len_fine_s": float(np.median(L)), "mean_len_fine_s": float(L.mean()),
                "median_len_1s_s": float(np.median(L1)), "mean_len_1s_s": float(L1.mean()),
                "share_runs_lt_1s_fine": float((L < 1).mean()),
                "share_runs_invisible_on_1s_grid": float((~visible).mean()),
                "share_state_time_in_invisible_runs": float(L[~visible].sum() / L.sum()),
                "share_runs_ge2s_fine": float((L >= 2).mean()), "share_runs_ge2s_1s": float((L1 >= 2).mean()),
                "seconds_with_hidden_state": int(hidden), "seconds_total": int(len(any_on)),
                "time_share_in_runs_ge1s_fine": float(L[L >= 1].sum() / L.sum()), "time_share_in_runs_ge2s_fine": float(L[L >= 2].sum() / L.sum()),
                "time_share_in_runs_ge2s_1s": float(L1[L1 >= 2].sum() / L1.sum()),
                "state_time_fine_s": float(on.sum() * step), "state_time_1s_grid_s": float(o1.sum()),
            }
        res[f"step{step}"] = out
    return res


if __name__ == "__main__":
    # σ: 학습 11일 원시 평소 대비 괴리 표준편차 (fv_analysis 와 같은 정의)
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
