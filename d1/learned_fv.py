"""학습형 FV 모델(주제 (a)): 종목별 QI 계수를 학습한 FV 가 고정 규칙보다 ETF 의 이후 움직임을 잘 설명하는가.
개발 14일 1초 데이터, 6 fold walk-forward, 평가 구간 미사용. 사전 기록: NOTES '학습형 FV 모델 사전 기록'.
M0 mid NAV 괴리 / M1 micro NAV 괴리 / M2 mid 괴리 + 종목별 QI 계수 학습 / M3 mid 괴리 + 가중 평균 QI 하나.
사용: python d1/learned_fv.py <out csv>   (환경변수 QU_LFV_DAYS=n 은 배선 확인용으로 앞 n일만 사용)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from dataset import DEV, TRAIN, WALK_FORWARD
from fv_analysis import REF_FV, all_deviations, load

warnings.filterwarnings("ignore")
assert max(DEV) <= "20260918"
HS, ALPHAS, NB = (1, 5, 10, 30), (1, 10, 100, 1e3, 1e4), 2000
MODELS = ("M0 mid", "M1 micro", "M2 학습형", "M3 가중QI")
nuse = int(os.environ.get("QU_LFV_DAYS", len(DEV)))
DAYS = list(DEV[:nuse])
folds = WALK_FORWARD if nuse == len(DEV) else [{"train": DAYS[:k], "val": [DAYS[k]]} for k in range(3, nuse)]

days = load()
devs = all_deviations(days, REF_FV)
sig = pd.concat([devs[d] for d in TRAIN]).std()
first = pd.read_parquet(f"processed/{DAYS[0]}.parquet").columns
tks = sorted(c[:-3] for c in first if c.endswith("_qi") and not c.startswith("etf_"))
cols = ["etf_mid_last", "nav_mid", "nav_micro", "etf_qi"] + [f"{t}_qi" for t in tks] + [f"{t}_w" for t in tks]
D = {}
for d in DAYS:
    f = pd.read_parquet(f"processed/{d}.parquet", columns=cols)
    e = f.etf_mid_last
    qi = f[[f"{t}_qi" for t in tks]].fillna(0).to_numpy()
    w = f[[f"{t}_w" for t in tks]].fillna(0).to_numpy()
    q = w * qi                                                       # 종목별 가중 QI
    wq = q.sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))             # 가중 평균 QI (고정 가중)
    g_mid, g_mic = (e / f.nav_mid - 1) * 1e4, (e / f.nav_micro - 1) * 1e4
    X = {"M0 mid": g_mid.to_numpy()[:, None], "M1 micro": g_mic.to_numpy()[:, None],
         "M2 학습형": np.column_stack([g_mid.to_numpy(), q, f.etf_qi.fillna(0).to_numpy()]),
         "M3 가중QI": np.column_stack([g_mid.to_numpy(), wq])}
    Y = {h: ((e.shift(-h) / e - 1) * 1e4).to_numpy() for h in HS}
    ok = {h: np.isfinite(Y[h]) & np.isfinite(g_mid.to_numpy()) & np.isfinite(g_mic.to_numpy()) for h in HS}
    D[d] = dict(X=X, Y=Y, ok=ok, gap=(np.abs(devs[d].reindex(f.index).to_numpy()) >= sig))


def stack(days_, m, h, sel=None):
    xs = [D[d]["X"][m][D[d]["ok"][h]] for d in days_]
    ys = [D[d]["Y"][h][D[d]["ok"][h]] for d in days_]
    gp = [D[d]["gap"][D[d]["ok"][h]] for d in days_]
    return np.vstack(xs), np.concatenate(ys), np.concatenate(gp)


def fit(tr, m, h):
    Xtr, ytr, _ = stack(tr[:-2], m, h); Xva, yva, _ = stack(tr[-2:], m, h)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best = min(ALPHAS, key=lambda a: np.mean((Ridge(alpha=a).fit((Xtr - mu) / sd, ytr).predict((Xva - mu) / sd) - yva) ** 2))
    Xa, ya, _ = stack(tr, m, h)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    r = Ridge(alpha=best).fit((Xa - mu) / sd, ya)
    return r, mu, sd, best


rows, coefs = [], []
sse = {}                                   # (모델, h, 날짜, 구간) -> (제곱오차 합, 표본수, 0예측 제곱오차 합)
for h in HS:
    for fo in folds:
        tr, va = fo["train"], fo["val"]
        for m in MODELS:
            r, mu, sd, a = fit(tr, m, h)
            for d in va:
                X, y, gp = stack([d], m, h)
                e2 = (r.predict((X - mu) / sd) - y) ** 2
                for name, msk in (("전체", np.ones(len(y), bool)), ("괴리구간", gp)):
                    sse[(m, h, d, name)] = (e2[msk].sum(), int(msk.sum()), (y[msk] ** 2).sum())
            if m == "M2 학습형":
                coefs.append({"h": h, "val": va[0], "alpha": a, "계수_gap": r.coef_[0] / sd[0], **{t: c / s for t, c, s in zip(tks + ["ETF"], r.coef_[1:], sd[1:])}})
rng = np.random.default_rng(0)
vd = sorted({k[2] for k in sse})
for h in HS:
    for name in ("전체", "괴리구간"):
        def agg(m, ds):
            s = np.array([sse[(m, h, d, name)] for d in ds]); return s[:, 0].sum(), s[:, 1].sum(), s[:, 2].sum()
        row = {"h": h, "구간": name, "n": int(agg("M0 mid", vd)[1])}
        for m in MODELS:
            a = agg(m, vd); row[f"R2 {m}"] = round(1 - a[0] / a[2], 5)
        for a_, b_ in (("M1 micro", "M0 mid"), ("M3 가중QI", "M0 mid"), ("M2 학습형", "M3 가중QI"), ("M2 학습형", "M1 micro")):
            def imp(ds):
                A, B = agg(a_, ds), agg(b_, ds); return 100 * (1 - A[0] / B[0])      # B 대비 MSE 개선율(%)
            bs = [imp(list(rng.choice(vd, len(vd)))) for _ in range(NB)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row[f"{a_} vs {b_} MSE개선%"] = round(imp(vd), 3); row[f"{a_} vs {b_} 95%"] = f"[{lo:.3f},{hi:.3f}]"
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(sys.argv[1], index=False)
pd.DataFrame(coefs).to_csv(sys.argv[1].replace(".csv", "_coef.csv"), index=False)
pd.set_option("display.width", 300, "display.max_columns", 40)
print(res.to_string(index=False))
c = pd.DataFrame(coefs).groupby("h")[tks + ["ETF"]].mean().T
c["평균|계수|"] = c.abs().mean(1)
print("\n=== M2 종목별 계수(원 단위 QI×비중당 bp, fold 평균) 중 |계수| 상위 8개 (h=10)")
print(c[10].reindex(c[10].abs().sort_values(ascending=False).index).head(8).round(4).to_string())
