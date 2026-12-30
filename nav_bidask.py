"""NAV 매수값(구성종목 매수1호가)·매도값(매도1호가)을 날짜별로 계산해 parquet 로 저장.

NAV 매수값 = (현금 + Σ 보유주식수 × 구성종목 매수1호가) / CU, 매도값은 매도1호가. 호가가 없거나 거래정지이면
최근 체결가로 대체 (기존 nav_mid 와 같은 규칙). 검증: (매수값 + 매도값)/2 가 기존 nav_mid 와 일치해야 한다.
개발 날짜(dataset.DEV)만 기본 대상이다. 테스트 날짜는 읽지 않는다 (--dates 로 다른 날짜를 주면 DEV 밖은 거부).

사용: python nav_bidask.py [--dates 20260916 20260917 20260918] [--workers 1] [--out analysis/nav_bidask_out]
      날짜를 안 주면 출력 폴더에 아직 없는 개발 날짜만 계산한다.
"""
import argparse
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import preprocess as P
from dataset import DEV, SRC


def stock_bidask(z, tk, date, grid):
    qname = f"KODEX 반도체/Quote/KS{tk}/{date}.parquet"
    if qname not in z.NameToInfo:
        return None
    cols = ["timestamp", "board_id", "session_id", "p_ask_1", "p_bid_1"]
    q = pq.read_table(io.BytesIO(z.read(qname)), columns=cols).to_pandas()
    g1 = q[q.board_id == "G1"].sort_values("timestamp", kind="stable")
    q = g1[g1.session_id == "40"]
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)].reset_index(drop=True)
    sec = q.timestamp.dt.ceil("s")
    out = {}
    for side, col in (("bid", "p_bid_1"), ("ask", "p_ask_1")):
        s = q[col].groupby(sec).last()
        out[side] = s.reindex(s.index.union(grid)).ffill().reindex(grid)
    return out


def day(args):
    date, out_dir = args
    z = zipfile.ZipFile(P.LOB_ZIP)
    base = pd.read_parquet(SRC / f"{date}.parquet")
    grid = base.index
    nz = zipfile.ZipFile(P.NAV_ZIP)
    prev_nav = P.read_parquet(nz, f"koscom_nav/{date}.parquet", ["previous_nav"]).previous_nav.iloc[0] / 100
    pdf = P.pdf_info(z, date, prev_nav)
    val = {"bid": pd.Series(pdf["cash"], index=grid), "ask": pd.Series(pdf["cash"], index=grid)}
    for tk, sh in pdf["shares"].items():
        last = base[f"{tk}_last"].fillna(pdf["base"][tk])
        r = stock_bidask(z, tk, date, grid)
        halted = base[f"{tk}_halted"].to_numpy() == 1
        for side in ("bid", "ask"):
            if r is None:
                p = last
            else:
                s = r[side].copy()
                s[halted] = np.nan
                p = s.fillna(last)
            val[side] = val[side] + sh * p
    out = pd.DataFrame({"nav_bid": val["bid"] / pdf["cu"], "nav_ask": val["ask"] / pdf["cu"]}, index=grid)
    out.to_parquet(Path(out_dir) / f"{date}.parquet")
    chk = ((out.nav_bid + out.nav_ask) / 2 - base.nav_mid).abs().max()
    spread = ((out.nav_ask - out.nav_bid) / base.nav_mid * 1e4)
    return date, float(chk), float(spread.median()), float((out.nav_ask < out.nav_bid).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(Path(__file__).parent / "analysis" / "nav_bidask_out"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dates = a.dates if a.dates else [d for d in DEV if not (out / f"{d}.parquet").exists()]
    bad = [d for d in dates if d not in DEV]
    if bad:
        sys.exit(f"개발 날짜가 아닌 날짜는 계산하지 않는다: {bad}")
    if not dates:
        print("계산할 날짜 없음")
        return
    jobs = [(d, str(out)) for d in dates]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = ex.map(day, jobs)
            for date, chk, sp, inv in results:
                print(date, f"|(bid+ask)/2 − nav_mid| 최대 {chk:.3e}  NAV 스프레드 중앙값 {sp:.2f}bp  역전 {inv:.4f}", flush=True)
    else:
        for j in jobs:
            date, chk, sp, inv = day(j)
            print(date, f"|(bid+ask)/2 − nav_mid| 최대 {chk:.3e}  NAV 스프레드 중앙값 {sp:.2f}bp  역전 {inv:.4f}", flush=True)


if __name__ == "__main__":
    main()
