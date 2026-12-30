"""구성종목 QI 의 독립 효과 분리(입력 제거 실험). 사전 기록: NOTES '구성종목 QI 의 독립 효과 분리(입력 제거 실험) 사전 기록'.
기존 단계 2(S2: 괴리 + 일반 호가)에 ETF QI / 구성종목 가중평균 QI / micro−mid 를 하나씩·조합으로 더해 비교한다.
정의·설정은 baseline_perstock.py(= baseline_resolution.py)와 같다. 개발 14일만 사용, 평가 구간 미사용, 해소 예측 성능(AUC·PR-AUC)으로만 평가.
사용: python d1/baseline_ablation.py <out csv>   (환경변수 QU_AB_DAYS=n 은 배선 확인용으로 앞 n일만, QU_AB_NB=부트스트랩 횟수)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import DEV, TRAIN, WALK_FORWARD
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
assert max(DEV) <= "20260918"
K, EXIT, HS = 1.0, 0.5, (5, 10, 30)
NB = int(os.environ.get("QU_AB_NB", 1000))
nuse = int(os.environ.get("QU_AB_DAYS", len(DEV)))
DAYS = list(DEV[:nuse])
folds = WALK_FORWARD if nuse == len(DEV) else [{"train": DAYS[:k], "val": [DAYS[k]]} for k in range(3, nuse)]
days = load()
devs = all_deviations(days, REF_FV)
_all = pd.read_parquet(f"processed/{DAYS[0]}.parquet").columns
qcols = sorted(c for c in _all if c.endswith("_qi") and not c.startswith("etf_"))
wcols = [c[:-3] + "_w" for c in qcols]
_cols = ["etf_spread_bps", "etf_volume", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"] + qcols + wcols
for _d in DAYS:
    days[_d] = pd.concat([days[_d], pd.read_parquet(f"processed/{_d}.parquet", columns=_cols)], axis=1)


def features(d, dev, sm, i, o):
    a = lambda s: s.iloc[max(i - 4, 0):i + 1]
    f = {"dev": o * dev.iloc[i], "smooth": o * sm.iloc[i], "d1": o * (dev.iloc[i] - dev.iloc[max(i - 1, 0)]),
         "d5": o * (dev.iloc[i] - dev.iloc[max(i - 5, 0)]), "hr": float(dev.index[i].hour * 60 + dev.index[i].minute)}
    g = {"spread": d.etf_spread_bps.iloc[i], "vol5": a(d.etf_volume).sum(), "ofi5": o * a(d.etf_ofi_1).sum(), "timb5": o * a(d.etf_trade_imb).sum()}
    q = {"etf_qi": o * d.etf_qi.iloc[i], "micro_mid": o * d.micro_mid_bps.iloc[i], "wqi": o * d["wqi"].iloc[i]}
    return f, g, q


def build(SM, sigma):
    rows = []
    for date in DAYS:
        d, dev = days[date].copy(), devs[date]
        w = d[wcols].fillna(0).to_numpy()
        d["wqi"] = (w * d[qcols].fillna(0).to_numpy()).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
        sm = dev.rolling(SM, min_periods=1).mean()
        av, dv, n = np.abs(sm.to_numpy()), np.abs(dev.to_numpy()), len(sm)
        for i in find_events(sm, sigma, K, EXIT):
            o = float(np.sign(sm.iloc[i]))
            f, g, q = features(d, dev, sm, i, o)
            r = {"date": date, **{"f_" + k: v for k, v in f.items()}, **{"g_" + k: v for k, v in g.items()}, **{"q_" + k: v for k, v in q.items()}}
            for h in HS:
                r[f"y{h}"] = float(dv[i + h] <= EXIT * av[i]) if i + h < n else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def models():
    return {"로지스틱C0.5": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
            "LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)}


PAIRS = (("E1", "S2"), ("E2", "S2"), ("E3", "S2"), ("E4", "S2"), ("E5", "S2"), ("E5", "E1"), ("E5", "E4"))
out = []
for SM in (1, 3):
    sigma = pd.concat([devs[d].rolling(SM, min_periods=1).mean() for d in TRAIN]).std()
    E = build(SM, sigma)
    base = [c for c in E if c.startswith(("f_", "g_"))]
    sets = {"S2": base, "E1": base + ["q_etf_qi"], "E2": base + ["q_wqi"], "E3": base + ["q_micro_mid"],
            "E4": base + ["q_wqi", "q_micro_mid"], "E5": base + ["q_etf_qi", "q_wqi", "q_micro_mid"]}
    for h in HS:
        D = E.dropna(subset=[f"y{h}"])
        preds, ys, ds = {}, [], []
        for fold in folds:
            tr, va = D[D.date.isin(fold["train"])], D[D.date.isin(fold["val"])]
            if len(va) == 0 or tr[f"y{h}"].nunique() < 2:
                continue
            ys.append(va[f"y{h}"].to_numpy()); ds.append(va.date.to_numpy())
            for mn, m in models().items():
                for sn, cols in sets.items():
                    m.fit(tr[cols], tr[f"y{h}"])
                    preds.setdefault((mn, sn), []).append(m.predict_proba(va[cols])[:, 1])
        y, dd = np.concatenate(ys), np.concatenate(ds)
        P = {k: np.concatenate(v) for k, v in preds.items()}
        rng, ud = np.random.default_rng(0), np.unique(dd)
        by = {k: np.where(dd == k)[0] for k in ud}
        for (mn, sn), p in P.items():
            out.append({"smooth": SM, "h": h, "model": mn, "set": sn, "n": len(y), "pos": round(float(y.mean()), 3),
                        "auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4)})
        boots = [np.concatenate([by[k] for k in rng.choice(ud, len(ud))]) for _ in range(NB)]    # 같은 날짜 표본을 모든 쌍에 공통 사용(paired)
        boots = [b for b in boots if len(set(y[b])) == 2]
        for mn in models():
            for a, b in PAIRS:
                r = {"smooth": SM, "h": h, "model": mn, "set": f"비교 {a}−{b}", "n": len(boots)}
                for nm, fn in (("auc", roc_auc_score), ("pr_auc", average_precision_score)):
                    v = [fn(y[i], P[(mn, a)][i]) - fn(y[i], P[(mn, b)][i]) for i in boots]
                    lo, hi = np.percentile(v, [2.5, 97.5])
                    r[nm] = round(fn(y, P[(mn, a)]) - fn(y, P[(mn, b)]), 4)
                    r[nm + "_95%"] = f"[{lo:.3f},{hi:.3f}]"
                out.append(r)
res = pd.DataFrame(out)
res.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250, "display.max_columns", 20)
cmp_ = res[res.set.astype(str).str.startswith("비교")]
print(cmp_[["smooth", "h", "model", "set", "auc", "auc_95%", "pr_auc", "pr_auc_95%"]].to_string(index=False))
print("\n=== 요약 (6개 설정 = 평활 2 × h 3) ===")
for mn in models():
    for a, b in PAIRS:
        x = cmp_[(cmp_.model == mn) & (cmp_.set == f"비교 {a}−{b}")]
        ex = sum(not (float(c.strip("[]").split(",")[0]) <= 0 <= float(c.strip("[]").split(",")[1])) for c in x["auc_95%"])
        print(f"{mn} {a}−{b}: AUC 평균 {x.auc.mean():+.4f}, 양수 {(x.auc > 0).sum()}/{len(x)}, 0 제외 {ex}/{len(x)} | PR-AUC 평균 {x.pr_auc.mean():+.4f}, 양수 {(x.pr_auc > 0).sum()}/{len(x)}")
