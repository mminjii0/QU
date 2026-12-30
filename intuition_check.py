"""직관 확인: 삼성전자·SK하이닉스 매수 잔량이 둘 다 두꺼우면 구성종목 → NAV → ETF 가 오르는가.

매 1초 시점을 두 종목의 QI 로 나눈다 (임계값 ±0.3, 사전에 정한 값).
  둘 다 매수 우위: 두 종목 QI ≥ +0.3 / 둘 다 매도 우위: 두 종목 QI ≤ −0.3 / 그 외
각 묶음에서 h초 뒤 수익률(bp)의 평균: 삼성전자 mid, SK하이닉스 mid, mid NAV, ETF mid (모두 구간 끝 값).
1초 표본은 서로 겹쳐서 독립이 아니므로, 날짜별 평균을 낸 뒤 날짜 단위로 요약·검정한다.
개발 기간(9/1~9/18)만 읽는다. 9/11 구성 변경 전후(두 종목 비중 약 60% → 약 38%)를 나눠서도 본다.

사용: python intuition_check.py  → analysis/intuition_*.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from dataset import DEV, SRC
from fv_analysis import OUT

SS, HY = "005930", "000660"
THRESH = 0.3
HORIZONS = (10, 30)
PRICES = {"삼성전자": f"{SS}_mid_last", "SK하이닉스": f"{HY}_mid_last", "mid NAV": "nav_mid", "ETF": "etf_mid_last"}
GROUPS = ["둘 다 매수 우위", "그 외", "둘 다 매도 우위"]
PERIODS = {"전체": DEV, "9/11 전": [d for d in DEV if d < "20260911"], "9/11 후": [d for d in DEV if d >= "20260911"]}


def groups(d):
    a, b = d[f"{SS}_qi"], d[f"{HY}_qi"]
    g = pd.Series("그 외", index=d.index)
    g[(a >= THRESH) & (b >= THRESH)] = "둘 다 매수 우위"
    g[(a <= -THRESH) & (b <= -THRESH)] = "둘 다 매도 우위"
    return g


def daily_means(days):
    rows = []
    for date, d in days.items():
        g = groups(d)
        for h in HORIZONS:
            for name, col in PRICES.items():
                r = (d[col].shift(-h) / d[col] - 1) * 1e4
                for grp in GROUPS:
                    x = r[(g == grp) & r.notna()]
                    rows.append({"date": date, "h": h, "price": name, "group": grp,
                                 "mean_bps": x.mean(), "share": (g == grp).mean(), "n": len(x)})
    return pd.DataFrame(rows)


def summarize(daily, dates):
    sub = daily[daily.date.isin(dates)]
    out = []
    for (h, price, grp), x in sub.groupby(["h", "price", "group"]):
        m = x.mean_bps.dropna()
        out.append({"h": h, "price": price, "group": grp, "days": len(m), "mean_bps": m.mean(),
                    "days_up": int((m > 0).sum()), "share_pct": 100 * x.share.mean()})
    # 날짜별 (매수 우위 − 매도 우위) 차이의 t 검정
    tests = []
    for (h, price), x in sub.groupby(["h", "price"]):
        p = x.pivot(index="date", columns="group", values="mean_bps").dropna()
        diff = p["둘 다 매수 우위"] - p["둘 다 매도 우위"]
        tests.append({"h": h, "price": price, "days": len(diff), "diff_bps": diff.mean(),
                      "days_positive": int((diff > 0).sum()), "p_value": ttest_1samp(diff, 0).pvalue})
    return pd.DataFrame(out), pd.DataFrame(tests)


def main():
    cols = [f"{SS}_qi", f"{HY}_qi"] + list(PRICES.values())
    days = {d: pd.read_parquet(SRC / f"{d}.parquet", columns=cols) for d in DEV}
    daily = daily_means(days)
    daily.to_csv(OUT / "intuition_daily.csv", index=False)
    pd.set_option("display.width", 200)
    for period, dates in PERIODS.items():
        summ, tests = summarize(daily, dates)
        tag = {"전체": "all", "9/11 전": "pre", "9/11 후": "post"}[period]
        summ.to_csv(OUT / f"intuition_summary_{tag}.csv", index=False)
        tests.to_csv(OUT / f"intuition_tests_{tag}.csv", index=False)
        print(f"\n===== {period} ({len(dates)}일) =====")
        print(summ.pivot_table(index=["h", "group"], columns="price", values="mean_bps")
              .reindex(GROUPS, level="group").round(3).to_string())
        print(summ[summ.price == "ETF"][["h", "group", "share_pct"]].round(1).to_string(index=False))
        print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
