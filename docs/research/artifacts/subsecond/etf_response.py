"""구성종목 NAV 신호 뒤 ETF 호가 반응 속도(10ms 격자, 개발 날짜만).

신호 u = (최근 w 동안 NAV 변화) - (같은 구간 ETF 변화)  [bp]  → NAV 는 움직였는데 ETF 가 아직 안 따라간 부분.
반응 = 신호 이후 τ 동안 ETF mid 변화 r_E(τ) 를 u 에 회귀한 기울기(0=무반응, 1=전부 따라감). NAV 쪽 r_N(τ) 도 같이 본다.
사용: python etf_response.py <QU 폴더> <출력 json> <날짜> ...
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
STEP_NS = 10_000_000                       # 10 ms
TAUS_MS = [10, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000, 60000]
WINS_MS = [100, 1000]                      # 신호 창 w
QTOP = 0.95                                # |u| 상위 5% 만 신호로 (날짜 안 분위수)


def quote_mid(z, P, tk, date):
    name = f"KODEX 반도체/Quote/KS{tk}/{date}.parquet"
    if name not in z.NameToInfo:
        return None
    q = P.read_parquet(z, name, ["timestamp", "board_id", "session_id", "p_ask_1", "p_bid_1"])
    q = q[(q.board_id == "G1")].sort_values("timestamp", kind="stable")
    q = q[q.session_id == "40"]
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)]
    return q.timestamp.to_numpy("datetime64[ns]").astype("int64"), ((q.p_ask_1 + q.p_bid_1) / 2).to_numpy(float)


def asof(ts, val, g):
    idx = np.searchsorted(ts, g, side="right") - 1
    out = np.full(len(g), np.nan)
    ok = idx >= 0
    out[ok] = val[idx[ok]]
    return out


def run_day(date):
    assert date <= DEV_LAST, f"평가 구간 접근 금지: {date}"
    sys.path.insert(0, str(QU))
    import preprocess as P
    from dataset import DEV
    assert date in DEV
    z = zipfile.ZipFile(QU / "KODEX 반도체.zip")
    nz = zipfile.ZipFile(QU / "koscom_nav.zip")
    kn = P.read_parquet(nz, f"koscom_nav/{date}.parquet", ["timestamp", "info_distribution_time", "nav", "previous_nav"])
    pdf = P.pdf_info(z, date, kn.previous_nav.iloc[0] / 100)
    proc = pd.read_parquet(QU / "processed" / f"{date}.parquet")
    start, n1 = proc.index[0].value, len(proc)
    SEC = 10**9
    g = start + np.arange((n1 - 1) * 100 + 1, dtype="int64") * STEP_NS
    seg = np.clip(np.ceil((g - start) / SEC).astype(int) - 1, 0, n1 - 1)
    etf = quote_mid(z, P, ETF, date)
    etf_mid = asof(etf[0], etf[1], g)
    nav = np.full(len(g), pdf["cash"], float)
    for tk, sh in pdf["shares"].items():
        c = quote_mid(z, P, tk, date)
        m = np.full(len(g), np.nan) if c is None else asof(c[0], c[1], g)
        fb = proc[f"{tk}_last"].fillna(pdf["base"][tk]).to_numpy(float)
        nm = np.isnan(m)
        m[nm] = fb[seg[nm]]
        nav += sh * m
    nav /= pdf["cu"]
    le, ln = np.log(etf_mid), np.log(nav)
    res = {"date": date, "n": int(len(g))}
    for w in WINS_MS:
        k = w // 10
        u = np.full(len(g), np.nan)
        u[k:] = ((ln[k:] - ln[:-k]) - (le[k:] - le[:-k])) * 1e4        # 신호: NAV 변화 − ETF 변화 (bp)
        thr = np.nanquantile(np.abs(u[k:]), QTOP)
        cand = np.flatnonzero(np.isfinite(u) & (np.abs(u) >= thr))
        # 1초 안에서는 |u| 최대인 점 하나만 (겹침 줄이기)
        if len(cand):
            sec = (cand * 10) // 1000
            df = pd.DataFrame({"i": cand, "s": sec, "a": np.abs(u[cand])})
            cand = df.loc[df.groupby("s").a.idxmax(), "i"].to_numpy()
        out = {"thr_bp": float(thr), "n_shocks": int(len(cand)), "taus": {}}
        for tau in TAUS_MS:
            j = tau // 10
            ok = cand[cand + j < len(g)]
            uu = u[ok]
            rE = (le[ok + j] - le[ok]) * 1e4
            rN = (ln[ok + j] - ln[ok]) * 1e4
            m = np.isfinite(uu) & np.isfinite(rE) & np.isfinite(rN)
            uu, rE, rN = uu[m], rE[m], rN[m]
            out["taus"][tau] = {"n": int(len(uu)), "suu": float((uu * uu).sum()), "sue": float((uu * rE).sum()), "sun": float((uu * rN).sum()),
                                "pos_resp": float((np.sign(uu) == np.sign(rE)).mean()), "frac_etf_unchanged": float((rE == 0).mean())}
        res[f"w{w}"] = out
    return res


if __name__ == "__main__":
    sys.path.insert(0, str(QU))
    with ProcessPoolExecutor(5) as ex:
        results = list(ex.map(run_day, DATES))
    OUT.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print("ALL_DONE", len(results))
