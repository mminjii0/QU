"""RQ1 재정리 (NOTES 'RQ1 재정리 설계'): fold 별 표 + 구성 변경일 / 평소 날 나눠 오차 감소율과 블록 부트스트랩 구간.

rq1_gate 와 같은 계산 (fold 학습 날짜로 β, 검증일 오차 감소율). 검증 6일을 구성 변경일(anomaly_day = 1)과 평소로 나누고,
30분 블록마다 Σy², Σ(y − βx)² 를 모아 블록을 복원 추출한다 (micro·last·KOSCOM 에 같은 재표본).

사용: python rq1_table.py  → analysis/rq1_table_folds.csv, analysis/rq1_table_groups.csv
"""
import numpy as np
import pandas as pd

from bootstrap_ci import N_BOOT
from dataset import WALK_FORWARD
from fv_analysis import OUT
from rq1_gate import HORIZONS, pooled_xy
from rq1_nav_forecast import SIGNALS, load

BLOCK = "30min"
GROUPS = {"평소": 0, "구성 변경일": 1}


def block_sse(d, col, h, beta):
    """검증일 하루: 30분 블록별 (Σy², Σ(y − βx)²)."""
    m = d.nav_mid
    x, y = (d[col] / m - 1) * 1e4, (m.shift(-h) / m - 1) * 1e4
    ok = x.notna() & y.notna()
    t = pd.DataFrame({"ss0": y[ok] ** 2, "sse": (y[ok] - beta * x[ok]) ** 2}, index=d.index[ok])
    return t.groupby(t.index.floor(BLOCK)).sum()


def collect(days, folds=WALK_FORWARD, horizons=HORIZONS):
    """반환: (fold 표, 블록 합계 {(h, 신호): DataFrame[fold, anomaly, ss0, sse]})."""
    rows, blocks = [], {}
    for i, f in enumerate(folds):
        val = f["val"][0]
        anomaly = int(days[val].anomaly_day.iloc[0])
        for h in horizons:
            for name, col in SIGNALS.items():
                x, y = pooled_xy(days, f["train"], col, h)
                beta = (x @ y) / (x @ x)
                b = block_sse(days[val], col, h, beta).assign(fold=i, anomaly=anomaly)
                blocks.setdefault((h, name), []).append(b)
                rows.append({"fold": i, "val_date": val, "구성 변경일": anomaly, "h": h, "signal": name,
                             "beta": beta, "err_cut": 1 - b.sse.sum() / b.ss0.sum()})
    return pd.DataFrame(rows), {k: pd.concat(v) for k, v in blocks.items()}


def group_table(blocks, n_boot=N_BOOT, seed=0):
    rows = []
    for h in sorted({k[0] for k in blocks}):
        for gname, flag in GROUPS.items():
            sel = {s: blocks[(h, s)][blocks[(h, s)].anomaly == flag] for s in SIGNALS}
            ss0 = sel["micro"].ss0.to_numpy()                      # y 는 신호와 무관 → 같은 값
            assert all(np.allclose(sel[s].ss0.to_numpy(), ss0) for s in SIGNALS)
            sse = {s: sel[s].sse.to_numpy() for s in SIGNALS}
            rng = np.random.default_rng(seed)
            nb = len(ss0)
            w = np.stack([np.bincount(rng.integers(nb, size=nb), minlength=nb) for _ in range(n_boot)])
            cut = {s: 1 - sse[s].sum() / ss0.sum() for s in SIGNALS}
            boot = {s: 1 - (w @ sse[s]) / (w @ ss0) for s in SIGNALS}
            for label, a, b in (("micro − last", "micro", "last"), ("micro − 0", "micro", None),
                                ("last − 0", "last", None)):
                d = boot[a] - (boot[b] if b else 0)
                rows.append({"h": h, "날": gname, "days": int(sel["micro"].fold.nunique()), "blocks": nb,
                             "비교": label, "diff": cut[a] - (cut[b] if b else 0),
                             "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5)}
                            | {f"err_cut_{s}": cut[s] for s in SIGNALS})
    return pd.DataFrame(rows)


def main():
    folds, blocks = collect(load())
    groups = group_table(blocks)
    folds.to_csv(OUT / "rq1_table_folds.csv", index=False)
    groups.to_csv(OUT / "rq1_table_groups.csv", index=False)
    pd.set_option("display.width", 220)
    print(folds.pivot_table(index=["h", "fold", "val_date", "구성 변경일"], columns="signal",
                            values="err_cut").round(4).to_string())
    for h, f in folds.pivot_table(index=["h", "fold", "구성 변경일"], columns="signal", values="err_cut").groupby(level="h"):
        normal = f.xs(0, level="구성 변경일")
        print(f"h={h} 평소 날 micro > max(0, last): {int((normal.micro > np.maximum(0, normal['last'])).sum())}/{len(normal)}")
    print(groups.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
