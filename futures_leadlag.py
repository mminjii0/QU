"""선물 → 현물 → NAV → ETF 선행·후행 (개발 기간만).

1초 로그수익률의 시차별 상관 corr(r_A(t), r_B(t+L)), L = −5 ~ +5. 날짜별 계산 후 평균.
L > 0 에서 최대 → A 가 B 보다 L초 앞섬. 모든 가격은 1초 구간 끝 값(현물·선물 mid_last, NAV, ETF mid_last).
'선물 NAV 수익률' = 그날 PDF 비중으로 가중한 구성종목 선물 수익률 (선물 없는 종목은 빼고 비중 재정규화).
만기 교체일(9/11)은 교체 전후 계약이 달라 하루 안의 수익률에는 영향이 없지만, 교체 전/후 기간으로도 나눠 본다.

사용: python futures_leadlag.py  → analysis/futures_leadlag_*.csv
"""
import numpy as np
import pandas as pd

from dataset import DEV, SRC, STOCKS
from fv_analysis import OUT
from preprocess_futures import OUT as FUT

LAGS = range(-5, 6)
SS, HY = "005930", "000660"


def series(date):
    s = pd.read_parquet(SRC / f"{date}.parquet",
                        columns=[f"{SS}_mid_last", f"{HY}_mid_last", "nav_mid", "nav_micro", "etf_mid_last"]
                        + [f"{tk}_w" for tk in STOCKS])
    f = pd.read_parquet(FUT / f"{date}.parquet")
    r = lambda x: np.log(x).diff()
    out = {"KOSPI200 선물": r(f.k200f_mid_last), "삼성 선물": r(f[f"{SS}F_mid_last"]),
           "하이닉스 선물": r(f[f"{HY}F_mid_last"]), "삼성 현물": r(s[f"{SS}_mid_last"]),
           "하이닉스 현물": r(s[f"{HY}_mid_last"]), "mid NAV": r(s.nav_mid), "micro NAV": r(s.nav_micro),
           "ETF": r(s.etf_mid_last)}
    w = {tk: s[f"{tk}_w"].iloc[0] for tk in STOCKS if s[f"{tk}_w"].iloc[0] > 0}
    have = {tk: wt for tk, wt in w.items() if f"{tk}F_mid_last" in f and f[f"{tk}F_mid_last"].notna().any()}
    tot = sum(have.values())
    out["선물 NAV"] = sum(wt / tot * r(f[f"{tk}F_mid_last"]).fillna(0) for tk, wt in have.items())
    return pd.DataFrame(out), sum(have.values()) / sum(w.values())


PAIRS = [("KOSPI200 선물", "ETF"), ("삼성 선물", "삼성 현물"), ("하이닉스 선물", "하이닉스 현물"),
         ("선물 NAV", "mid NAV"), ("선물 NAV", "ETF"), ("mid NAV", "ETF"), ("micro NAV", "ETF"),
         ("KOSPI200 선물", "선물 NAV")]


def main():
    curves, coverage = {p: [] for p in PAIRS}, {}
    by_period = {"9/11 전": [], "9/11 후": []}
    for d in DEV:
        x, cov = series(d)
        coverage[d] = cov
        for a, b in PAIRS:
            c = [x[a].corr(x[b].shift(-L)) for L in LAGS]
            curves[(a, b)].append(c)
            by_period["9/11 전" if d < "20260911" else "9/11 후"].append(((a, b), c))
    mean = pd.DataFrame({f"{a} → {b}": np.mean(v, axis=0) for (a, b), v in curves.items()}, index=list(LAGS)).T
    mean.columns.name = "L(초)"
    peaks = pd.DataFrame({"peak_lag_s": mean.idxmax(axis=1), "peak_corr": mean.max(axis=1), "L-1": mean[-1],
                          "L0": mean[0], "L+1": mean[1]})
    per = {}
    for period, items in by_period.items():
        df = pd.DataFrame([{"pair": f"{a} → {b}", **dict(zip(LAGS, c))} for (a, b), c in items])
        per[period] = df.groupby("pair")[list(LAGS)].mean()
    mean.to_csv(OUT / "futures_leadlag_curves.csv")
    peaks.to_csv(OUT / "futures_leadlag_peaks.csv")
    pd.set_option("display.width", 220)
    print(mean.round(3).to_string())
    print(peaks.round(3).to_string())
    for period, t in per.items():
        print(f"\n[{period}] L=−1/0/+1"); print(t[[-1, 0, 1]].round(3).to_string())
    print("\n선물이 있는 구성종목 비중(그날 PDF 대비):", {k: round(v, 3) for k, v in coverage.items()})


if __name__ == "__main__":
    main()
