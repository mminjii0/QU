"""괴리(ETF − iNAV) 원인 점검.

1) 가격 기준: ETF mid / 매수1호가 / 매도1호가 / 최근 체결가 별 괴리
2) 시차: iNAV 를 L초 이동시켰을 때 괴리 변동성·수익률 상관이 가장 좋아지는 L
3) PDF 로 NAV 직접 계산: (Σ CU당 주식수 × 구성종목 가격 + 현금) / CU 크기
   구성종목 가격은 최근 체결가(장 시작 전엔 PDF 기준가=전일 종가)와 mid 두 가지

사용: python premium_check.py  → premium_check/ 에 일별 표와 1초 시계열 저장
"""
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
LOB_ZIP = ROOT / "KODEX 반도체.zip"
NAV_ZIP = ROOT / "koscom_nav.zip"
OUT = ROOT / "premium_check"
ETF = "091160"
GRID_START, GRID_END = "09:01:00", "15:20:00"
LAGS = range(-10, 11)


def read(z, name, cols):
    return pq.read_table(io.BytesIO(z.read(name)), columns=cols).to_pandas()


def regular(df):
    return df[(df.session_id == "40") & (df.board_id == "G1")]


def on_grid(s, grid, how):
    """초 단위로 묶은 시리즈를 그리드에 맞추고 직전 값으로 채움."""
    s = getattr(s.groupby(s.index.ceil("s")), how)()
    return s.reindex(s.index.union(grid)).ffill().reindex(grid)


def quotes(z, tk, date, grid):
    q = read(z, f"KODEX 반도체/Quote/KS{tk}/{date}.parquet",
             ["timestamp", "board_id", "session_id", "p_ask_1", "p_bid_1"])
    q = regular(q)
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)].set_index("timestamp").sort_index()
    return (on_grid(q.p_bid_1, grid, "last"), on_grid(q.p_ask_1, grid, "last"),
            on_grid((q.p_ask_1 + q.p_bid_1) / 2, grid, "last"))


def last_trade(z, tk, date, grid):
    t = regular(read(z, f"KODEX 반도체/Fill/KS{tk}/{date}.parquet",
                     ["timestamp", "board_id", "session_id", "f_price"]))
    return on_grid(t.set_index("timestamp").sort_index().f_price, grid, "last")


def process_day(date):
    z, nz = zipfile.ZipFile(LOB_ZIP), zipfile.ZipFile(NAV_ZIP)
    d = pd.Timestamp(date)
    grid = pd.date_range(d + pd.Timedelta(GRID_START), d + pd.Timedelta(GRID_END), freq="s")
    df = pd.DataFrame(index=grid)

    df["etf_bid"], df["etf_ask"], df["etf_mid"] = quotes(z, ETF, date, grid)
    df["etf_last"] = last_trade(z, ETF, date, grid)

    nav = read(nz, f"koscom_nav/{date}.parquet", ["timestamp", "info_distribution_time", "nav", "previous_nav"])
    prev_nav = nav.previous_nav.iloc[0] / 100
    nav = nav[nav.info_distribution_time.str.isdigit()]
    df["inav"] = on_grid(nav.set_index("timestamp").nav / 100, grid, "last")
    # 배포시각(HHMMSS) 기준: 수신 지연을 뺀 시각
    dist = pd.to_datetime(date + nav.info_distribution_time, format="%Y%m%d%H%M%S")
    df["inav_dist"] = on_grid(pd.Series(nav.nav.to_numpy() / 100, index=dist), grid, "last")
    lag_rx = (nav.timestamp - dist).dt.total_seconds()

    # PDF 로 NAV 직접 계산
    e = next(x for x in json.loads(z.read(f"KODEX 반도체/master/{date}.json"))
             if x["short_code"].strip() == f"A{ETF}")
    items = pd.DataFrame(e["items"])
    items["shares"] = items.securities_per_creation_unit / 1e4
    cu = round(items.evaluation_price.sum() / prev_nav / 5000) * 5000   # CU 는 5,000주 단위 (9/29 평가금액 합계가 전일 NAV 와 0.3% 어긋남)
    cash = items.loc[~items.item_code.str.startswith("KR7"), "evaluation_price"].sum()
    stocks = items[items.item_code.str.startswith("KR7")]
    val_last = pd.Series(float(cash), index=grid)
    val_mid = pd.Series(float(cash), index=grid)
    for _, r in stocks.iterrows():
        tk = r.item_code[3:9]
        base = r.evaluation_price / r.shares                   # PDF 기준가 (전일 종가)
        last = last_trade(z, tk, date, grid).fillna(base)
        mid = quotes(z, tk, date, grid)[2].fillna(last)
        val_last += r.shares * last
        val_mid += r.shares * mid
    df["nav_pdf_last"] = val_last / cu
    df["nav_pdf_mid"] = val_mid / cu
    df.to_parquet(OUT / f"series_{date}.parquet")

    bps = lambda a, b: ((a / b - 1) * 1e4)
    row = {"date": date, "cu": cu, "cash": cash, "n_stocks": len(stocks), "rx_delay_s": lag_rx.median()}
    # 1) 가격 기준별 괴리
    for p in ["etf_mid", "etf_bid", "etf_ask", "etf_last"]:
        row[f"prem_{p[4:]}"] = bps(df[p], df.inav).mean()
    row["spread_bps"] = bps(df.etf_ask, df.etf_bid).mean()
    # 2) 시차: iNAV 를 L초 당겼을 때(L>0 → 미래 iNAV 와 비교) 괴리 표준편차, 10초 수익률 상관
    r_etf = df.etf_mid.pct_change(10, fill_method=None)
    for L in LAGS:
        sh = df.inav.shift(-L)
        row[f"std_L{L}"] = bps(df.etf_mid, sh).std()
        row[f"corr_L{L}"] = r_etf.corr(sh.pct_change(10, fill_method=None))
    row["prem_mid_vs_inav_dist"] = bps(df.etf_mid, df.inav_dist).mean()
    # 3) 직접 계산 NAV 비교
    row["pdf_last_vs_inav"] = bps(df.nav_pdf_last, df.inav).mean()
    row["pdf_mid_vs_inav"] = bps(df.nav_pdf_mid, df.inav).mean()
    row["pdf_last_vs_inav_std"] = bps(df.nav_pdf_last, df.inav).std()
    row["prem_mid_vs_pdf_last"] = bps(df.etf_mid, df.nav_pdf_last).mean()
    row["prem_mid_vs_pdf_mid"] = bps(df.etf_mid, df.nav_pdf_mid).mean()
    # 장 시작 직후 9:01 시점 비교 (전일 NAV 대비 오차가 시작부터 있었는지)
    row["open_inav_vs_prevnav"] = bps(df.inav.iloc[0], prev_nav)
    row["open_pdf_vs_prevnav"] = bps(df.nav_pdf_last.iloc[0], prev_nav)
    return row


def main():
    OUT.mkdir(exist_ok=True)
    z = zipfile.ZipFile(LOB_ZIP)
    dates = sorted({n[-13:-5] for n in z.namelist() if "/master/" in n and n.endswith(".json")})
    with ProcessPoolExecutor(4) as ex:
        res = pd.DataFrame(list(ex.map(process_day, dates))).set_index("date")
    res.to_csv(OUT / "daily_summary.csv")

    pd.set_option("display.width", 250)
    r = lambda c: res[c].round(2)
    print("\n[1] 가격 기준별 괴리 (bps, 일평균)")
    print(pd.DataFrame({c: r(c) for c in ["prem_mid", "prem_bid", "prem_ask", "prem_last", "spread_bps"]}).to_string())
    print("\n[2] 시차: iNAV 를 L초 이동했을 때 (20일 평균)")
    lag = pd.DataFrame({"std_bps": [res[f"std_L{L}"].mean() for L in LAGS],
                        "corr_10s_ret": [res[f"corr_L{L}"].mean() for L in LAGS]}, index=list(LAGS))
    lag.index.name = "L(초)"
    print(lag.round(3).to_string())
    print("수신지연 중앙값(초):", res.rx_delay_s.median(), " 배포시각 기준 괴리 평균:", res.prem_mid_vs_inav_dist.mean().round(2))
    print("\n[3] PDF 직접 계산 NAV")
    print(pd.DataFrame({c: r(c) for c in ["cu", "n_stocks", "pdf_last_vs_inav", "pdf_last_vs_inav_std", "pdf_mid_vs_inav",
                                         "prem_mid", "prem_mid_vs_pdf_last", "prem_mid_vs_pdf_mid",
                                         "open_inav_vs_prevnav", "open_pdf_vs_prevnav"]}).to_string())


if __name__ == "__main__":
    main()
