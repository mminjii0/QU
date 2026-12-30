"""RQ2a: 괴리 변화 방향 3분류 (NOTES 'RQ2a 괴리 변화 방향 3분류').

y = premium_{t+h} − premium_t (bp), 라벨 2(y >= δ) / 0(y <= −δ) / 1(그 외). 개발 14일 walk-forward 6 fold, 테스트 미사용.
fold 마다 중간 저장(pickle)해서 중간에 죽어도 이어서 돌릴 수 있다.

사용: python rq2a_direction.py [--out analysis/rq2a_out] [--deltas 2 1 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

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


def delta_y(df, h):
    prem = (df.etf_mid_last.astype("float64") / df.nav_mid.astype("float64") - 1) * 1e4
    return prem.shift(-h) - prem


def to_label(y, delta):
    lab = pd.Series(np.where(y >= delta, 2, np.where(y <= -delta, 0, 1)), index=y.index, dtype="float")
    lab[y.isna()] = np.nan
    return lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path(__file__).parent / "analysis" / "rq2a_out"))
    p.add_argument("--deltas", nargs="+", type=float, default=[2.0, 1.0, 3.0])   # 첫 값이 주 설정
    a = p.parse_args()
    out = Path(a.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns()).items()}
    devs = all_deviations(raw, REF)

    rows = []
    for i, f in enumerate(D.WALK_FORWARD):
        train, val = f["train"], f["val"][0]
        part = parts / f"fold{i}_d{'_'.join(f'{x:g}' for x in a.deltas)}.pkl"   # δ 설정이 다르면 다른 저장본
        if part.exists():
            rows += pd.read_pickle(part)
            print(f"fold {i} (검증 {val}) 저장본 사용", flush=True)
            continue
        scales = D.stock_scales(train)
        X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
        fold_rows = []
        for h in HS:
            ytr_all = pd.concat([delta_y(raw[d], h) for d in train])
            yv_all = delta_y(raw[val], h)
            for delta in a.deltas:
                ltr = to_label(ytr_all, delta)
                idx = np.flatnonzero(ltr.notna().to_numpy())[::STRIDE]
                Xtr_rows = stack_rows(X, train, idx)
                lv = to_label(yv_all, delta)
                mv = lv.notna().to_numpy()
                yv = lv[mv].astype(int)
                mode = yv.mode().iloc[0]
                base = {"fold": i, "val": val, "h": h, "delta": delta, "n": int(mv.sum())}
                fold_rows.append(base | {"group": "-", "model": "찍기",
                                         "macro_f1": f1_score(yv, np.full(len(yv), mode), average="macro")})
                for g in GROUPS:
                    Xtr, Xv = select(Xtr_rows, g), select(X[val], g)[mv]
                    for name in MODELS:
                        m = fit(make_model(name, "clf"), Xtr, ltr.iloc[idx].astype(int).to_numpy(), "clf")
                        fold_rows.append(base | {"group": g, "model": name,
                                                 "macro_f1": f1_score(yv, m.predict(Xv), average="macro")})
        pd.to_pickle(fold_rows, part)
        rows += fold_rows
        print(f"fold {i} (검증 {val}) 완료", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(out / f"rq2a_folds_d{'_'.join(f'{x:g}' for x in a.deltas)}.csv", index=False)
    pd.set_option("display.width", 200)
    S = R.groupby(["delta", "h", "model", "group"]).macro_f1.mean().round(4)
    print(S.to_string())
    print("\n[paired 차이, macro F1 (A − B), fold 6개: 평균 / SE / 차이÷SE / A 가 높은 fold]")
    for delta in a.deltas:
        for h in HS:
            for model in MODELS:
                for A, B in (("G0+G1+G2", "G0+G1"), ("G0+G1", "G0"), ("G0+G1+G2", "G0")):
                    sel = lambda g: R[(R.delta == delta) & (R.h == h) & (R.model == model) & (R.group == g)].set_index("fold").macro_f1
                    d = (sel(A) - sel(B)).to_numpy()
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    print(f"δ={delta:g} h={h:>2} {model:<6} {A:<9} − {B:<6}: {d.mean():+.4f} / {se:.4f} / {d.mean() / se:+.2f} / {int((d > 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
