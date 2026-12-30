"""RQ1 추가 평가: QI 를 반영한 NAV(micro)가 h초 뒤 mid NAV 를 더 잘 맞히는가.

기준(정답) = mid NAV. 시점 t 의 신호 x = (FV_t / midNAV_t − 1) [bp], 목표 y = midNAV_{t+h} / midNAV_t − 1 [bp]
비교 FV: micro NAV(QI 반영), 체결가 nav, KOSCOM nav. "지금 mid NAV 그대로"(x = 0)가 기준선.
  - 상관 corr(x, y)
  - 방향 적중률: sign(x) = sign(y), 실제 y 가 0 인 시점 제외 (metrics.hit_rate)
  - 오차 감소율(원값): 1 − E[(y − x)²] / E[y²]   (FV_t 를 그대로 미래 mid NAV 예측치로 쓸 때)
  - 오차 감소율(β): 1 − E[(y − βx)²] / E[y²], β 는 학습 기간(9/1~9/15)에서 FV·h 별로 추정
날짜별 계산 → 학습/검증 × 이상일 포함/제외 평균, micro vs 다른 FV paired t-test (개발 14일). 테스트는 보지 않음.

사용: python rq1_nav_forecast.py  → analysis/ 에 저장
"""
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from dataset import DEV, TRAIN, VAL
from fv_analysis import OUT, SRC
from metrics import hit_rate

HORIZONS = (10, 30, 60)
SIGNALS = {"micro": "nav_micro", "last": "nav", "koscom": "nav_koscom"}


def load():
    cols = ["nav_mid", "anomaly_day"] + list(SIGNALS.values())
    return {d: pd.read_parquet(SRC / f"{d}.parquet", columns=cols) for d in DEV}


def xy(d, col, h):
    m = d.nav_mid
    x = (d[col] / m - 1) * 1e4
    y = (m.shift(-h) / m - 1) * 1e4
    ok = x.notna() & y.notna()
    return x[ok].to_numpy(), y[ok].to_numpy()


def main():
    days = load()
    beta = {}
    for name, col in SIGNALS.items():
        for h in HORIZONS:
            x, y = map(np.concatenate, zip(*[xy(days[d], col, h) for d in TRAIN]))
            beta[name, h] = (x @ y) / (x @ x)

    rows = []
    for date, d in days.items():
        for name, col in SIGNALS.items():
            for h in HORIZONS:
                x, y = xy(d, col, h)
                b = beta[name, h]
                rows.append({"date": date, "anomaly_day": int(d.anomaly_day.iloc[0]), "fv": name, "h": h,
                             "corr": np.corrcoef(x, y)[0, 1],
                             "hit": hit_rate(x, y),
                             "err_cut_raw": 1 - np.mean((y - x) ** 2) / np.mean(y ** 2),
                             "err_cut_beta": 1 - np.mean((y - b * x) ** 2) / np.mean(y ** 2)})
    daily = pd.DataFrame(rows)

    parts = []
    for period, ds in [("train", TRAIN), ("val", VAL)]:
        for version in ["all", "ex_anomaly"]:
            sub = daily[daily.date.isin(ds)]
            if version == "ex_anomaly":
                sub = sub[sub.anomaly_day == 0]
            g = sub.groupby(["fv", "h"])[["corr", "hit", "err_cut_raw", "err_cut_beta"]].mean().reset_index()
            g["period"], g["version"] = period, version
            parts.append(g)
    summary = pd.concat(parts)

    tests = []
    for h in HORIZONS:
        for metric in ["corr", "err_cut_beta"]:
            p = daily[daily.h == h].pivot(index="date", columns="fv", values=metric)
            for other in ["last", "koscom"]:
                diff = p.micro - p[other]
                tests.append({"h": h, "metric": metric, "vs": other, "micro_wins": int((diff > 0).sum()),
                              "mean_diff": diff.mean(), "p_value": ttest_rel(p.micro, p[other]).pvalue})
    tests = pd.DataFrame(tests)
    betas = pd.Series({f"{k[0]}_h{k[1]}": v for k, v in beta.items()}, name="beta_train")

    daily.to_csv(OUT / "rq1_navfc_daily.csv", index=False)
    summary.to_csv(OUT / "rq1_navfc_summary.csv", index=False)
    tests.to_csv(OUT / "rq1_navfc_tests.csv", index=False)
    betas.to_csv(OUT / "rq1_navfc_beta.csv")

    pd.set_option("display.width", 250)
    for m in ["corr", "hit", "err_cut_raw", "err_cut_beta"]:
        print(f"\n[{m}]")
        print(summary.pivot_table(index="fv", columns=["period", "version", "h"], values=m).round(4).to_string())
    print(betas.round(3).to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
