"""RQ2b: 괴리 해소 = 기준선 대비 괴리 크기의 변화를 매 초 연속 예측하고, 현재 괴리 크기별로 층화해 보고.

y = |dev_t + Δp| − |dev_t| (bp), Δp = premium_{t+h} − premium_t. 음수 = 해소. 개발 14일 walk-forward 6 fold, 테스트 미사용.
층: |dev_t| 의 학습 날짜 삼분위수 경계로 하위/중위/상위 1/3 (경계는 fold 별 bp·σ 환산 값을 함께 저장). fold 마다 중간 저장해서 이어서 돌릴 수 있다.
사용: python rq2b_resolution.py [--out analysis/rq2b_out]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import dataset as D
from baselines import fit, make_model
from features import build_day, select
from fv_analysis import all_deviations
from run_baselines import needed_columns, stack_rows
from taskb import REF

GROUPS = ("G0", "G0+G1", "G0+G1+G2")
MODELS = ("linear", "lgbm")
HS = (10, 30, 60)
STRIDE = 2
STRATA = ("전체", "하위1/3", "중위1/3", "상위1/3")


def delta_p(df, h):
    prem = (df.etf_mid_last.astype("float64") / df.nav_mid.astype("float64") - 1) * 1e4
    return prem.shift(-h) - prem


def target(df, dev, h):
    d = dev.astype("float64")
    return (d + delta_p(df, h)).abs() - d.abs()


def metrics(y, p, mask):
    y, p = y[mask], p[mask]
    n = int(mask.sum())
    if n < 30:
        return {"n": n}
    sse = np.sum((y - p) ** 2)
    out = {"n": n, "MAE": float(np.mean(np.abs(y - p))), "MAE0": float(np.mean(np.abs(y))),
           "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "R2": float(1 - sse / np.sum(y ** 2)),
           "IC": float(np.corrcoef(p, y)[0, 1]), "ICs": float(spearmanr(p, y)[0])}
    lab = (y < 0).astype(int)
    out["AUC"] = float(roc_auc_score(lab, -p)) if 0 < lab.sum() < len(lab) else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "analysis" / "rq2b_out"))
    a = ap.parse_args()
    out = Path(a.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns()).items()}
    devs = all_deviations(raw, REF)

    rows = []
    for i, f in enumerate(D.WALK_FORWARD):
        train, val = f["train"], f["val"][0]
        part = parts / f"fold{i}.pkl"
        if part.exists():
            rows += pd.read_pickle(part)
            print(f"fold {i} (검증 {val}) 저장본 사용", flush=True)
            continue
        sigma = float(pd.concat([devs[d] for d in train]).std())
        q1, q2 = pd.concat([devs[d].abs() for d in train]).quantile([1 / 3, 2 / 3]).to_numpy()   # 학습 |dev| 삼분위수 경계(bp)
        scales = D.stock_scales(train)
        X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
        dev_v = devs[val].to_numpy("float64")
        fold_rows = []
        for h in HS:
            ytr = pd.concat([target(raw[d], devs[d], h) for d in train])
            idx = np.flatnonzero(np.isfinite(ytr.to_numpy()))[::STRIDE]
            Xtr_rows = stack_rows(X, train, idx)
            yv_all = target(raw[val], devs[val], h).to_numpy()
            mv = np.isfinite(yv_all)
            yv = yv_all[mv]
            av = np.abs(dev_v[mv])
            masks = {"전체": np.ones(len(av), bool), "하위1/3": av < q1, "중위1/3": (av >= q1) & (av < q2), "상위1/3": av >= q2}
            base = {"fold": i, "val": val, "h": h, "sigma": sigma, "q1_bp": q1, "q2_bp": q2}
            for g in GROUPS:
                Xtr, Xv = select(Xtr_rows, g), select(X[val], g)[mv]
                for name in MODELS:
                    m = fit(make_model(name, "reg"), Xtr, ytr.iloc[idx].to_numpy(), "reg")
                    p = m.predict(Xv)
                    for label in STRATA:
                        fold_rows.append(base | {"group": g, "model": name, "stratum": label} | metrics(yv, p, masks[label]))
        pd.to_pickle(fold_rows, part)
        rows += fold_rows
        print(f"fold {i} (검증 {val}) 완료", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(out / "rq2b_folds.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.groupby(["h", "stratum", "model", "group"])[["n", "MAE0", "MAE", "R2", "IC", "AUC"]].mean().round(4).to_string())
    print("\n[paired: MAE(A) − MAE(B), 음수 = A 가 좋음, fold 평균 / SE / 차이÷SE / A 가 좋은 fold]")
    for h in HS:
        for st in STRATA:
            for model in MODELS:
                for A, B in (("G0+G1+G2", "G0+G1"), ("G0+G1", "G0")):
                    sel = lambda g: R[(R.h == h) & (R.stratum == st) & (R.model == model) & (R.group == g)].set_index("fold").MAE.dropna()
                    x, y = sel(A), sel(B)
                    k = x.index.intersection(y.index)
                    d = (x[k] - y[k]).to_numpy()
                    if len(d) < 3:
                        continue
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    print(f"h={h:>2} {st:<6} {model:<6} {A:<9} − {B:<6}: {d.mean():+.5f} / {se:.5f} / {d.mean() / se:+.2f} / {int((d < 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
