"""[튜닝판] 방향 1 기준선(1초 데이터, 개발 14일만, walk-forward 6 fold).
과제: 괴리 사건(|평활| ≥ 1σ 첫 진입, 끝 0.5σ) 시작 순간에, h초 뒤 |괴리| ≤ 0.5·|진입 시 평활 괴리| 인가 (부분 해소), h = 5·10·30.
입력 4단계(모두 사건 시작 시점 t 까지의 값만; 부호는 괴리 방향 기준으로 맞춤 = 양수가 '더 벌어지는/닫히는' 방향이 일관되게):
  ② 괴리만  ③ + 일반 호가 변수(폭·거래량·OFI·체결 불균형)  ④ + QI(ETF QI, 구성종목 가중 QI, micro−mid)
  QI 증분 = ④ − ③.  비교: 찍기(학습 구간 양성 비율), 로지스틱, LightGBM.  평활 SM ∈ {1(없음), 3}.
사용: PYTHONPATH=. python d1/baseline_resolution.py <출력 csv>
"""
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from dataset import DEV, TRAIN, WALK_FORWARD
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load

warnings.filterwarnings("ignore")
assert max(DEV) <= "20260918"
K, EXIT, HS = 1.0, 0.5, (5, 10, 30)
days = load()
devs = all_deviations(days, REF_FV)                                  # 괴리는 기존 정의 그대로(fv_analysis)
_cols = None
for _d in DEV:                                                         # 입력 변수는 따로 필요한 열만 읽음
    if _cols is None:
        _all = pd.read_parquet(f"processed/{_d}.parquet").columns
        _cols = ["etf_spread_bps", "etf_volume", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"] + \
                [c for c in _all if (c.endswith("_qi") and not c.startswith("etf_")) or (c.endswith("_w") and not c.startswith("etf_"))]
    days[_d] = pd.concat([days[_d], pd.read_parquet(f"processed/{_d}.parquet", columns=_cols)], axis=1)


def features(d, dev, sm, i, o):
    """사건 시작 시점 i 의 입력. o = 괴리 부호(+1: ETF 가 비쌈). 과거 구간만 사용."""
    f = {}
    a = lambda s: s.iloc[max(i - 4, 0):i + 1]                    # 직전 5초 (i 포함)
    f["dev"] = o * dev.iloc[i]
    f["smooth"] = o * sm.iloc[i]
    f["d1"] = o * (dev.iloc[i] - dev.iloc[max(i - 1, 0)])
    f["d5"] = o * (dev.iloc[i] - dev.iloc[max(i - 5, 0)])
    f["hr"] = float(dev.index[i].hour * 60 + dev.index[i].minute)       # 시각(분): 장 초반·막판 효과
    g = {"spread": d.etf_spread_bps.iloc[i], "vol5": a(d.etf_volume).sum(), "ofi5": o * a(d.etf_ofi_1).sum(),
         "timb5": o * a(d.etf_trade_imb).sum()}
    q = {"etf_qi": o * d.etf_qi.iloc[i], "micro_mid": o * d.micro_mid_bps.iloc[i], "wqi": o * d["wqi"].iloc[i]}
    return f, g, q


def build(SM, sigma):
    rows = []
    for date in DEV:
        d, dev = days[date].copy(), devs[date]
        qcols = [c for c in d.columns if c.endswith("_qi") and not c.startswith("etf_")]
        wcols = [c[:-3] + "_w" for c in qcols]
        w = d[wcols].fillna(0).to_numpy()
        d["wqi"] = (w * d[qcols].fillna(0).to_numpy()).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
        sm = dev.rolling(SM, min_periods=1).mean()
        av, dv, n = np.abs(sm.to_numpy()), np.abs(dev.to_numpy()), len(sm)
        for i in find_events(sm, sigma, K, EXIT):
            o = float(np.sign(sm.iloc[i]))
            f, g, q = features(d, dev, sm, i, o)
            r = {"date": date, **{"f_" + k: v for k, v in f.items()}, **{"g_" + k: v for k, v in g.items()},
                 **{"q_" + k: v for k, v in q.items()}}
            for h in HS:
                r[f"y{h}"] = float(dv[i + h] <= 0.5 * av[i]) if i + h < n else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


import itertools
from lightgbm import early_stopping
# 격자: LightGBM 공식 가이드(소규모 데이터: max_depth 로 제한, num_leaves <= 2^max_depth, min_data_in_leaf 는 표본 수에 맞게). 로지스틱 C 와 내부 검증 3일은 근거 없음(관행).
LGB_GRID = [{"max_depth": md, "num_leaves": nl, "min_child_samples": mc}
            for md, nl, mc in itertools.product((2, 3, 4), (3, 4, 7, 15), (20, 40, 80)) if nl <= 2 ** md]
LR_GRID = [{"C": c} for c in (0.01, 0.1, 1, 10)]


def make(mn, p, n=None):
    if mn == "로지스틱":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=500))
    return LGBMClassifier(learning_rate=0.03, n_estimators=n or 500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, **p)


CHOSEN = []


def tune(mn, tr, cols, target):
    """학습 날짜 안에서만: 마지막 3일을 하나씩 검증으로 쓰는 확장형 내부 검증. 선택 기준 = 내부 logloss 평균. LightGBM 나무 수는 내부 검증 조기 종료(최대 500, 인내 30)의 중앙값."""
    days_ = sorted(tr.date.unique())[-3:]
    best, bp, bn = np.inf, None, None
    for p in (LR_GRID if mn == "로지스틱" else LGB_GRID):
        sc, its = [], []
        for dk in days_:
            a, b = tr[tr.date < dk], tr[tr.date == dk]
            if a[target].nunique() < 2 or len(b) == 0 or b[target].nunique() < 2:
                continue
            m = make(mn, p)
            if mn == "로지스틱":
                m.fit(a[cols], a[target])
            else:
                m.fit(a[cols], a[target], eval_set=[(b[cols], b[target])], callbacks=[early_stopping(30, verbose=False)])
                its.append(m.best_iteration_ or 500)
            sc.append(log_loss(b[target], np.clip(m.predict_proba(b[cols])[:, 1], 1e-4, 1 - 1e-4), labels=[0, 1]))
        s = np.mean(sc) if sc else np.inf
        if s < best:
            best, bp, bn = s, p, (int(np.median(its)) if its else None)
    bp = bp or (LR_GRID if mn == "로지스틱" else LGB_GRID)[0]
    CHOSEN.append({"model": mn, "target": target, "n_trees": bn, **bp})
    return make(mn, bp, bn).fit(tr[cols], tr[target])


def models():
    return {"로지스틱": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)),
            "LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)}


out = []
for SM in (1, 3):
    sigma = pd.concat([devs[d].rolling(SM, min_periods=1).mean() for d in TRAIN]).std()
    E = build(SM, sigma)
    sets = {"② 괴리만": [c for c in E if c.startswith("f_")],
            "③ +일반 호가": [c for c in E if c.startswith(("f_", "g_"))],
            "④ +QI": [c for c in E if c.startswith(("f_", "g_", "q_"))]}
    for h in HS:
        D = E.dropna(subset=[f"y{h}"])
        preds = {}                                    # (모델, 단계) -> 검증 예측 모음
        base_p, ys, ds = [], [], []
        for fold in WALK_FORWARD:
            tr, va = D[D.date.isin(fold["train"])], D[D.date.isin(fold["val"])]
            if len(va) == 0 or tr[f"y{h}"].nunique() < 2:
                continue
            ys.append(va[f"y{h}"].to_numpy()); ds.append(va.date.to_numpy())
            base_p.append(np.full(len(va), tr[f"y{h}"].mean()))
            for mn in models():
                for sn, cols in sets.items():
                    m = tune(mn, tr, cols, f"y{h}")
                    preds.setdefault((mn, sn), []).append(m.predict_proba(va[cols])[:, 1])
        y, dd, bp = np.concatenate(ys), np.concatenate(ds), np.concatenate(base_p)
        out.append({"smooth": SM, "h": h, "model": "찍기", "set": "-", "n": len(y), "pos": round(y.mean(), 3), "auc": 0.5, "logloss": round(log_loss(y, bp), 4), "dlogloss_vs_pick": 0.0})
        for (mn, sn), p in preds.items():
            p = np.concatenate(p)
            daily = [roc_auc_score(y[dd == k], p[dd == k]) for k in np.unique(dd) if len(set(y[dd == k])) == 2]
            out.append({"smooth": SM, "h": h, "model": mn, "set": sn, "n": len(y), "pos": round(y.mean(), 3), "auc": round(roc_auc_score(y, p), 3),
                        "logloss": round(log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)), 4),
                        "dlogloss_vs_pick": round(log_loss(y, bp) - log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)), 4), "daily_auc_mean": round(float(np.mean(daily)), 3)})
            preds[(mn, sn)] = p
        for mn in models():                            # QI 증분 = ④ − ③ (날짜별 AUC 차)
            diffs = []
            for k in np.unique(dd):
                m = dd == k
                if len(set(y[m])) == 2:
                    diffs.append(roc_auc_score(y[m], preds[(mn, "④ +QI")][m]) - roc_auc_score(y[m], preds[(mn, "③ +일반 호가")][m]))
            rng, ud, bs = np.random.default_rng(0), np.unique(dd), []
            for _ in range(2000):                      # 날짜 단위 부트스트랩: 검증 날짜를 복원추출해 합친 AUC 차이를 다시 계산
                pick = rng.choice(ud, len(ud))
                idx = np.concatenate([np.where(dd == k)[0] for k in pick])
                if len(set(y[idx])) == 2:
                    bs.append(roc_auc_score(y[idx], preds[(mn, "④ +QI")][idx]) - roc_auc_score(y[idx], preds[(mn, "③ +일반 호가")][idx]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append({"smooth": SM, "h": h, "model": mn, "set": "QI증분 부트스트랩(합친 AUC차, 날짜 복원추출 2000회)", "n": len(bs),
                        "auc": round(float(np.mean(bs)), 4), "logloss": round(lo, 4), "dlogloss_vs_pick": round(hi, 4)})
            out.append({"smooth": SM, "h": h, "model": mn, "set": "QI증분(④−③) 날짜별 AUC차", "n": len(diffs), "auc": round(float(np.mean(diffs)), 4),
                        "daily_auc_mean": int((np.array(diffs) > 0).sum())})
res = pd.DataFrame(out)
res.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250, "display.max_columns", 20)
print(res.to_string(index=False))

pd.DataFrame(CHOSEN).to_csv(sys.argv[1].replace(".csv", "_chosen.csv"), index=False)
