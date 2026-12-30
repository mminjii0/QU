"""라벨② 가 측정 방식(어떤 NAV 를 쓰는지) 때문인지 점검.

① 선행·후행: ETF mid, 체결가 nav, mid NAV, micro NAV 의 1초 로그수익률
   corr(r_A(t), r_B(t+L)), L = −10 ~ +10. 날짜별 계산 후 개발 기간(학습+검증 14일) 평균.
   L > 0 에서 최대 → A 가 B 보다 L초 앞섬.
   ETF mid 는 1초 구간 평균이라 구간 끝 시점 mid(etf_mid_last) 로도 한 번 더 계산.
② 괴리 기준 NAV 를 체결가 / mid / micro 로 바꿔 event_labels.py 와 같은 방식으로 이벤트·라벨② 재계산.
   σ 는 각 괴리의 학습 기간(9/1~9/15) 평활 표준편차. ETF 는 구간 끝 mid. 보고는 학습·검증만.

사용: python label_robustness.py  → analysis/ 에 저장
"""
from itertools import combinations

import numpy as np
import pandas as pd

from event_labels import HORIZONS, L2, SMOOTH, label_events, subsets
from dataset import DEV, TRAIN
from fv_analysis import OUT, SRC, all_deviations

PRICES = {"ETF mid": "etf_mid", "체결가 nav": "nav", "mid NAV": "nav_mid", "micro NAV": "nav_micro",
          "ETF mid(구간끝)": "etf_mid_last"}
LAGS = range(-10, 11)
VERSIONS = {"체결가 nav": "nav", "mid NAV": "nav_mid", "micro NAV": "nav_micro"}


def load():
    cols = list(PRICES.values()) + ["anomaly_day"]
    return {d: pd.read_parquet(SRC / f"{d}.parquet", columns=cols) for d in DEV}


def lead_lag(days):
    main4 = ["ETF mid", "체결가 nav", "mid NAV", "micro NAV"]
    pairs = list(combinations(main4, 2)) + [("ETF mid(구간끝)", b) for b in main4[1:]]
    curves = {}
    for a, b in pairs:
        per_day = []
        for d in days.values():
            ra, rb = np.log(d[PRICES[a]]).diff(), np.log(d[PRICES[b]]).diff()
            per_day.append([ra.corr(rb.shift(-L)) for L in LAGS])
        curves[f"{a} → {b}"] = np.mean(per_day, axis=0)
    curves = pd.DataFrame(curves, index=list(LAGS)).T
    curves.columns.name = "L(초)"
    best = pd.DataFrame({"peak_lag_s": curves.idxmax(axis=1), "peak_corr": curves.max(axis=1),
                         "corr_L0": curves[0]})
    return curves, best


def relabel(days):
    counts, dist, sigmas = [], [], {}
    for name, col in VERSIONS.items():
        devs = all_deviations(days, col)
        sigma = pd.concat([devs[d].rolling(SMOOTH, min_periods=1).mean() for d in TRAIN]).std()
        sigmas[name] = sigma
        ev = label_events(days, devs, sigma, fv_col=col)
        ev.to_csv(OUT / f"event_labels_{col}.csv", index=False)
        for period, version, sub, n_days in subsets(ev, days):
            counts.append({"fv": name, "period": period, "version": version, "events": len(sub),
                           "per_day": len(sub) / n_days, "pos_per_day": (sub.sign > 0).sum() / n_days,
                           "neg_per_day": (sub.sign < 0).sum() / n_days})
            for h in HORIZONS:
                l2 = sub[f"label2_{h}"].dropna()
                dist.append({"fv": name, "period": period, "version": version, "h": h, "n": len(l2),
                             **{k: 100 * (l2 == k).mean() for k in L2}})
    return pd.DataFrame(counts), pd.DataFrame(dist), sigmas


def main():
    days = load()
    curves, best = lead_lag(days)
    counts, dist, sigmas = relabel(days)
    curves.to_csv(OUT / "leadlag_curves.csv")
    best.to_csv(OUT / "leadlag_peaks.csv")
    counts.to_csv(OUT / "label2_robust_counts.csv", index=False)
    dist.to_csv(OUT / "label2_robust_dist.csv", index=False)

    pd.set_option("display.width", 250)
    print(curves.round(3).to_string())
    print(best.round(4).to_string())
    print("σ:", {k: round(v, 3) for k, v in sigmas.items()})
    print(counts.round(1).to_string(index=False))
    print(dist.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
