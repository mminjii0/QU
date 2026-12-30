"""FV(공정가치) 비교와 괴리 통계.

FV 4가지: KOSCOM nav / 체결가 nav / mid NAV / micro-price NAV  (processed/*.parquet)
분할은 dataset.py (방식 C): 학습 9/1~9/15, 검증 9/16~9/18 만 읽는다. 테스트는 최종 1회 평가 전까지 보지 않는다.
통계(σ 등)는 학습 기간으로만 계산. 이상일(anomaly_day=1: PDF 구조 변경일) 포함/제외 두 버전.
ETF 가격은 NAV 와 같은 구간 끝 시점 mid(etf_mid_last).

① FV 비교 (h = 10, 30, 60초), 시점 t 에서
   - 상관:   FV 의 지난 h초 수익률 (FV_t / FV_{t-h} − 1)  vs  ETF mid(구간 끝)의 다음 h초 수익률
   - 적중률: 위 두 수익률의 부호 일치 비율 (ETF 수익률이 0 인 시점 제외, metrics.hit_rate)
   - 괴리 축소율: 평소 대비 괴리 dev_t 를 dev_{t+h} 에 회귀한 기울기 β 로 1 − β
                  (1 이면 h초 뒤 완전히 해소, 0 이면 그대로)
   - 기준선(etf_self): ETF mid 자기 자신의 지난 h초 수익률
② 괴리 통계 (σ 는 학습 기간, 학습·검증 각각 보고, 기준 NAV = REF_FV)
   괴리 = (ETF mid − FV) / FV [bp], 평소 대비 괴리 = 괴리 − 최근 30분(1,800초, t 포함) 평균.
   이력이 30분 미만이면 모자란 초를 전일 평균 괴리로 채운 가중평균. 첫날(9/1)은 전일이 없어 있는 만큼만 평균.

사용: python fv_analysis.py  → analysis/ 에 csv 저장
"""
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import DEV, SRC, TRAIN, VAL
from metrics import hit_rate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
HORIZONS = (10, 30, 60)
WINDOW = 1800
FVS = {"koscom": "nav_koscom", "last": "nav", "mid": "nav_mid", "micro": "nav_micro"}
# 괴리·이벤트·라벨의 기준 NAV: QI 가 없는 mid NAV (micro NAV 는 QI 를 담고 있어 라벨에 쓰면 순환)
REF_FV = "nav_mid"
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def load():
    cols = ["etf_mid_last", "anomaly_day"] + list(FVS.values())
    return {d: pd.read_parquet(SRC / f"{d}.parquet", columns=cols) for d in DEV}


def premium(d, fv_col):
    return (d.etf_mid_last / d[fv_col] - 1) * 1e4


def deviation(p, prev_mean):
    """평소 대비 괴리: 최근 30분 평균(과거만)을 뺀 값. 이력 부족분은 전일 평균으로 채움."""
    s = p.rolling(WINDOW, min_periods=1).sum()
    n = p.rolling(WINDOW, min_periods=1).count()
    ma = s / n if prev_mean is None else (s + (WINDOW - n) * prev_mean) / WINDOW
    return p - ma


def all_deviations(days, fv_col):
    """날짜별 평소 대비 괴리. 전일 = 데이터상 직전 거래일(이상일 여부 무관)."""
    out, prev = {}, None
    for date, d in days.items():
        p = premium(d, fv_col)
        out[date] = deviation(p, prev)
        prev = p.mean()
    return out


def fv_metrics(days):
    rows = []
    devs = {name: all_deviations(days, col) for name, col in FVS.items()}
    for date, d in days.items():
        m = d.etf_mid_last
        for h in HORIZONS:
            r_etf = m.shift(-h) / m - 1
            for name, col in {**FVS, "etf_self": "etf_mid_last"}.items():
                r_fv = d[col] / d[col].shift(h) - 1
                ok = r_fv.notna() & r_etf.notna()
                row = {"date": date, "anomaly_day": int(d.anomaly_day.iloc[0]), "fv": name, "h": h,
                       "corr": r_fv[ok].corr(r_etf[ok]),
                       "hit": hit_rate(r_fv[ok], r_etf[ok])}
                if name in devs:
                    x, y = devs[name][date], devs[name][date].shift(-h)
                    v = x.notna() & y.notna()
                    row["shrink"] = 1 - np.cov(x[v], y[v])[0, 1] / x[v].var()
                rows.append(row)
    return pd.DataFrame(rows)


def period_summary(daily):
    parts = []
    for period, ds in [("train", TRAIN), ("val", VAL)]:
        for version, keep in [("all", lambda x: x), ("ex_anomaly", lambda x: x[x.anomaly_day == 0])]:
            sub = keep(daily[daily.date.isin(ds)])
            g = sub.groupby(["fv", "h"])[["corr", "hit", "shrink"]].mean()
            g["period"], g["version"], g["n_days"] = period, version, sub.date.nunique()
            parts.append(g.reset_index())
    return pd.concat(parts)


def revert_events(dev, sigma):
    """|dev| 가 1σ 를 위로 넘는 순간 이벤트 시작 → |dev| ≤ 0.5σ 까지 걸린 초. 장 끝까지 못 돌아오면 NaN."""
    a, n, i, ev = np.abs(dev.to_numpy()), len(dev), 0, []
    while i < n:
        if a[i] >= sigma and (i == 0 or a[i - 1] < sigma):
            j = i + 1
            while j < n and a[j] > 0.5 * sigma:
                j += 1
            ev.append({"time": dev.index[i], "sign": int(np.sign(dev.iloc[i])),
                       "dev_bps": dev.iloc[i], "revert_s": float(j - i) if j < n else np.nan})
            i = j
        else:
            i += 1
    return ev


def premium_stats(days):
    """σ 는 학습 기간(버전별)으로 계산하고, 같은 σ 로 학습·검증 각각의 분포와 이벤트를 본다."""
    devs = all_deviations(days, REF_FV)
    stats, events = [], []
    for version in ["all", "ex_anomaly"]:
        keep = lambda ds: [d for d in ds if version == "all" or days[d].anomaly_day.iloc[0] == 0]
        sigma = pd.concat([devs[d] for d in keep(TRAIN)]).std()
        for period, dates in [("train", keep(TRAIN)), ("val", keep(VAL))]:
            x = pd.concat([devs[d] for d in dates])
            ev = pd.DataFrame([e | {"date": d, "version": version, "period": period}
                               for d in dates for e in revert_events(devs[d], sigma)])
            rs = ev.revert_s
            stats.append({"period": period, "version": version, "n_days": len(dates), "n_obs": len(x),
                          "mean": x.mean(), "std": x.std(), "σ(train)": sigma,
                          **{f"q{int(q * 100)}": x.quantile(q) for q in QUANTILES},
                          "n_events": len(ev), "events_per_day": len(ev) / len(dates),
                          "n_pos": int((ev.sign > 0).sum()), "n_neg": int((ev.sign < 0).sum()),
                          "revert_median_s": rs.median(), "revert_q25_s": rs.quantile(0.25),
                          "revert_q75_s": rs.quantile(0.75), "revert_q90_s": rs.quantile(0.9),
                          "revert_q95_s": rs.quantile(0.95),
                          "not_reverted_60s_pct": 100 * ((rs > 60) | rs.isna()).mean(),
                          "never_reverted_n": int(rs.isna().sum())})
            events.append(ev)
    return pd.DataFrame(stats).set_index(["period", "version"]), pd.concat(events)


def main():
    OUT.mkdir(exist_ok=True)
    days = load()

    daily = fv_metrics(days)
    summary = period_summary(daily)
    daily.to_csv(OUT / "fv_compare_daily.csv", index=False)
    summary.to_csv(OUT / "fv_compare_summary.csv", index=False)

    stats, events = premium_stats(days)
    stats.to_csv(OUT / "premium_dev_stats.csv")
    events.to_csv(OUT / "premium_dev_events.csv", index=False)

    pd.set_option("display.width", 250)
    for metric in ["corr", "hit", "shrink"]:
        t = summary.pivot_table(index="fv", columns=["period", "version", "h"], values=metric)
        print(f"\n[①] {metric}")
        print(t.round(4).to_string())
    print(f"\n[②] 평소 대비 괴리 (σ=학습 기간, 기준 {REF_FV})")
    print(stats.T.round(3).to_string())


if __name__ == "__main__":
    main()
