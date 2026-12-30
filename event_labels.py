"""괴리 이벤트 라벨링 + FV 비교 검정.

괴리      = (ETF mid(구간 끝) − 기준 NAV) / 기준 NAV [bp], 기준 NAV = fv_analysis.REF_FV (mid NAV)
평소 대비 = 괴리 − 최근 30분 이동평균 (fv_analysis.deviation 그대로)
평활 괴리 = 평소 대비 괴리의 최근 3초 평균 (t 포함)
σ         = 학습 기간(9/1~9/15, 이상일 포함) 평활 괴리의 표준편차. 보고는 학습·검증만 (테스트는 최종 1회)

이벤트: |평활| 이 2σ 를 처음 넘은 시점. 이후 |평활| ≤ 0.5σ 로 돌아오기 전엔 새 이벤트 없음.
라벨 (h = 5, 10, 30초, 이벤트 시점 t 기준, h초 뒤가 장 마감을 넘으면 제외)
  ① |평소 대비 괴리_{t+h}| ≤ 0.5σ → 1(붙음), 아니면 0
  ② 괴리 크기 G = |평소 대비 괴리_t|, 방향 s = sign(평소 대비 괴리_t)
     ETF 기여 e = −s × ETF mid 수익률(bp), NAV 기여 n = s × nav 수익률(bp), 축소량 C = e + n
     C < G/2 → 안 닫힘 / e ≥ ⅔C → ETF 이동 / n ≥ ⅔C → NAV 이동 / 그 외 → 둘 다

사용: python event_labels.py  → analysis/ 에 저장
"""
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from dataset import TRAIN, VAL
from fv_analysis import OUT, REF_FV, all_deviations, load

HORIZONS = (5, 10, 30)
SMOOTH = 3
L2 = ["안 닫힘", "ETF 이동", "NAV 이동", "둘 다"]


def find_events(smooth, sigma, enter=2.0, exit=0.5, thr_in=None, thr_out=None):
    """진입 |평활| >= enter·σ, 복귀 |평활| <= exit·σ (기본 2σ·0.5σ = 기존과 동일).
    thr_in / thr_out 에 시점별 배열(bp)을 주면 σ 배수 대신 그 값을 쓴다 (비용 기반 문턱용)."""
    a, n, i, idx = np.abs(smooth.to_numpy()), len(smooth), 0, []
    tin = np.full(n, enter * sigma) if thr_in is None else np.asarray(thr_in, float)
    tout = np.full(n, exit * sigma) if thr_out is None else np.asarray(thr_out, float)
    while i < n:
        if a[i] >= tin[i] and (i == 0 or a[i - 1] < tin[i - 1]):
            idx.append(i)
            j = i + 1
            while j < n and a[j] > tout[j]:
                j += 1
            i = j
        else:
            i += 1
    return idx


def label_events(days, devs, sigma, fv_col="nav", enter=2.0, exit=0.5, thr_in=None, thr_out=None):
    rows = []
    for date, d in days.items():
        dev = devs[date]
        smooth = dev.rolling(SMOOTH, min_periods=1).mean()
        mid, nav = d.etf_mid_last.to_numpy(), d[fv_col].to_numpy()
        dv, n = dev.to_numpy(), len(dev)
        ti, to = (None if t is None else t[date] for t in (thr_in, thr_out))   # 날짜별 시점 배열 (dict) 또는 None
        for i in find_events(smooth, sigma, enter, exit, ti, to):
            s = np.sign(smooth.iloc[i])
            row = {"date": date, "time": dev.index[i], "anomaly_day": int(d.anomaly_day.iloc[0]),
                   "sign": int(s), "smooth_bps": smooth.iloc[i], "dev_bps": dv[i]}
            for h in HORIZONS:
                if i + h >= n:
                    row[f"label1_{h}"] = row[f"label2_{h}"] = None
                    continue
                row[f"label1_{h}"] = int(abs(dv[i + h]) <= (exit * sigma if to is None else to[i]))
                e = -s * (mid[i + h] / mid[i] - 1) * 1e4
                nv = s * (nav[i + h] / nav[i] - 1) * 1e4
                c = e + nv
                row[f"etf_contrib_{h}"], row[f"nav_contrib_{h}"] = e, nv
                if c < abs(dv[i]) / 2:
                    row[f"label2_{h}"] = "안 닫힘"
                elif e >= 2 / 3 * c:
                    row[f"label2_{h}"] = "ETF 이동"
                elif nv >= 2 / 3 * c:
                    row[f"label2_{h}"] = "NAV 이동"
                else:
                    row[f"label2_{h}"] = "둘 다"
            rows.append(row)
    return pd.DataFrame(rows)


def subsets(ev, days):
    anomaly = {d for d, x in days.items() if x.anomaly_day.iloc[0] == 1}
    for period, ds in [("train", set(TRAIN)), ("val", set(VAL))]:
        for version in ["all", "ex_anomaly"]:
            sub = ev[ev.date.isin(ds)]
            n_days = len(ds)
            if version == "ex_anomaly":
                sub = sub[sub.anomaly_day == 0]
                n_days = len(ds - anomaly)
            yield period, version, sub, n_days


def fv_tests():
    daily = pd.read_csv(OUT / "fv_compare_daily.csv", dtype={"date": str})
    rows = []
    for h in (10, 30, 60):
        c = daily[daily.h == h].pivot(index="date", columns="fv", values="corr")
        for other in ["koscom", "last"]:
            diff = c["micro"] - c[other]
            rows.append({"h": h, "vs": other, "micro_wins": int((diff > 0).sum()), "n_days": len(diff),
                         "mean_diff": diff.mean(), "p_value": ttest_rel(c["micro"], c[other]).pvalue})
    return pd.DataFrame(rows)


def main():
    days = load()
    devs = all_deviations(days, REF_FV)
    smooth_train = pd.concat([devs[d].rolling(SMOOTH, min_periods=1).mean() for d in TRAIN])
    sigma = smooth_train.std()
    ev = label_events(days, devs, sigma, fv_col=REF_FV)
    ev.to_csv(OUT / "event_labels.csv", index=False)

    count_rows, l1_rows, l2_rows = [], [], []
    for period, version, sub, n_days in subsets(ev, days):
        count_rows.append({"period": period, "version": version, "n_days": n_days, "events": len(sub),
                           "per_day": len(sub) / n_days, "pos_per_day": (sub.sign > 0).sum() / n_days,
                           "neg_per_day": (sub.sign < 0).sum() / n_days})
        for h in HORIZONS:
            l1 = sub[f"label1_{h}"].dropna()
            l2 = sub[f"label2_{h}"].dropna()
            l1_rows.append({"period": period, "version": version, "h": h, "n": len(l1),
                            "붙음(1)%": 100 * l1.mean(), "안 붙음(0)%": 100 * (1 - l1.mean())})
            l2_rows.append({"period": period, "version": version, "h": h, "n": len(l2),
                            **{f"{k}%": 100 * (l2 == k).mean() for k in L2}})
    counts, l1t, l2t = pd.DataFrame(count_rows), pd.DataFrame(l1_rows), pd.DataFrame(l2_rows)

    # 이벤트 간격 (같은 날 안에서)
    ev["t"] = pd.to_datetime(ev.time)
    gaps = ev.groupby("date").t.diff().dt.total_seconds().dropna()
    gap_stats = gaps.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95])
    gap_stats["<=5s"], gap_stats["<=10s"] = (gaps <= 5).sum(), (gaps <= 10).sum()

    tests = fv_tests()
    counts.to_csv(OUT / "event_counts.csv", index=False)
    l1t.to_csv(OUT / "label1_dist.csv", index=False)
    l2t.to_csv(OUT / "label2_dist.csv", index=False)
    gap_stats.to_csv(OUT / "event_gap_stats.csv")
    tests.to_csv(OUT / "fv_corr_tests.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"σ(평활 괴리, 학습) = {sigma:.3f} bp → 2σ = {2 * sigma:.2f}, 0.5σ = {0.5 * sigma:.2f}")
    print(counts.round(2).to_string(index=False))
    print(l1t.round(1).to_string(index=False))
    print(l2t.round(1).to_string(index=False))
    print("이벤트 간격(초):", gap_stats.round(1).to_dict())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
