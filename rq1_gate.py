"""RQ1 관문: walk-forward fold 마다 β 를 fold 학습 날짜로 추정하고, 검증일의 오차 감소율을 비교.

오차 감소율 = 1 − E[(y − βx)²] / E[y²]. x = (FV_t / midNAV_t − 1)bp, y = h초 뒤 mid NAV 수익률(bp).
mid NAV 자신은 x = 0 이라 오차 감소율 0 이 기준선이다.
관문: fold 6개 중 5개 이상에서 micro > max(0, 체결가 nav), h 별로 판정.

사용: python rq1_gate.py  → analysis/rq1_gate_folds.csv, analysis/rq1_gate_verdict.csv
"""
import numpy as np
import pandas as pd

from dataset import WALK_FORWARD
from fv_analysis import OUT
from rq1_nav_forecast import SIGNALS, load, xy

HORIZONS = (10, 30)
MIN_WINS = 5


def pooled_xy(days, dates, col, h):
    x, y = zip(*[xy(days[d], col, h) for d in dates])
    return np.concatenate(x), np.concatenate(y)


def err_cut(days, train_dates, val_dates, col, h):
    x, y = pooled_xy(days, train_dates, col, h)
    beta = (x @ y) / (x @ x)
    xv, yv = pooled_xy(days, val_dates, col, h)
    return float(1 - np.mean((yv - beta * xv) ** 2) / np.mean(yv ** 2))


def evaluate_folds(days, folds, horizons=HORIZONS):
    rows = []
    for i, f in enumerate(folds):
        for h in horizons:
            for name, col in SIGNALS.items():
                rows.append({"fold": i, "val_date": f["val"][0], "h": h, "signal": name,
                             "err_cut": err_cut(days, f["train"], f["val"], col, h)})
    return pd.DataFrame(rows)


def gate(df, min_wins=MIN_WINS):
    out = {}
    for h, g in df.groupby("h"):
        p = g.pivot(index="fold", columns="signal", values="err_cut")
        wins = int((p["micro"] > np.maximum(0.0, p["last"])).sum())
        out[int(h)] = {"wins": wins, "n_folds": int(len(p)), "pass": wins >= min_wins}
    return out


def main():
    days = load()
    df = evaluate_folds(days, WALK_FORWARD)
    df.to_csv(OUT / "rq1_gate_folds.csv", index=False)
    verdict = gate(df)
    pd.DataFrame(verdict).T.to_csv(OUT / "rq1_gate_verdict.csv")
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["h", "fold", "val_date"], columns="signal", values="err_cut").round(4).to_string())
    print("RQ1 관문:", verdict)


if __name__ == "__main__":
    main()
