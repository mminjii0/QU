"""해소 라벨 정의 민감도(탐색적). 사전 기록: NOTES '해소 라벨 정의·짧은 예측 시점 진단 사전 기록'.
같은 사건·같은 입력(단계 2 = 괴리+일반 호가, E5 = 단계 2 + ETF QI·구성종목 wQI·micro−mid)·같은 고정 모형 설정에서 라벨 정의만 바꾼다.
  pt      현재 정의: 사건 시작 후 정확히 h초 시점의 |괴리(원래 값)| ≤ 0.5·|시작 시점 평활 괴리|
  pt_sm   h초 시점의 |평활 괴리| ≤ 0.5·|시작 시점 평활 괴리|   (순간 튐 영향 확인용; 평활 없음에서는 pt 와 같음)
  first   h초 안에 한 번이라도 |괴리| ≤ 문턱 (일시적 감소 포함)
  nore    h초 안에 처음 문턱 이하가 된 뒤 h초까지 다시 문턱 위로 벌어지지 않음 (일시적 감소 후 재확대 제외)
포함 관계: nore ⊆ pt ⊆ first.  개발 14일만, 평가 구간 미사용, AUC·PR-AUC·ΔAUC(날짜 짝지은 부트스트랩)로만 평가.
사용: python d1/baseline_labeldefs.py <out csv>   (환경변수 QU_AB_DAYS=n 배선 확인용, QU_AB_NB 부트스트랩 횟수)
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
DEFS = ("pt", "pt_sm", "first", "nore")
NB = int(os.environ.get("QU_AB_NB", 1000))
nuse = int(os.environ.get("QU_AB_DAYS", len(DEV)))
DAYS = list(DEV[:nuse])
folds = WALK_FORWARD if nuse == len(DEV) else [{"train": DAYS[:k], "val": [DAYS[k]]} for k in range(3, nuse)]


def label_defs(dv, sm_abs, i, h, thr):
    """dv: |원래 괴리| 배열, sm_abs: |평활 괴리| 배열, i: 사건 시작 인덱스, h: 초, thr: 문턱. 반환: {정의: 0/1}."""
    seg = dv[i + 1:i + h + 1]
    hit = seg <= thr
    first = hit.any()
    j0 = int(np.argmax(hit)) if first else None
    return {"pt": float(dv[i + h] <= thr), "pt_sm": float(sm_abs[i + h] <= thr), "first": float(first),
            "nore": float(bool(first and hit[j0:].all()))}


def build(SM, sigma, days, devs, qcols, wcols):
    rows = []
    for date in DAYS:
        d, dev = days[date].copy(), devs[date]
        w = d[wcols].fillna(0).to_numpy()
        d["wqi"] = (w * d[qcols].fillna(0).to_numpy()).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
        sm = dev.rolling(SM, min_periods=1).mean()
        av, dv, n = np.abs(sm.to_numpy()), np.abs(dev.to_numpy()), len(sm)
        for i in find_events(sm, sigma, K, EXIT):
            o = float(np.sign(sm.iloc[i]))
            a = lambda s: s.iloc[max(i - 4, 0):i + 1]
            r = {"date": date, "f_dev": o * dev.iloc[i], "f_smooth": o * sm.iloc[i], "f_d1": o * (dev.iloc[i] - dev.iloc[max(i - 1, 0)]),
                 "f_d5": o * (dev.iloc[i] - dev.iloc[max(i - 5, 0)]), "f_hr": float(dev.index[i].hour * 60 + dev.index[i].minute),
                 "g_spread": d.etf_spread_bps.iloc[i], "g_vol5": a(d.etf_volume).sum(), "g_ofi5": o * a(d.etf_ofi_1).sum(),
                 "g_timb5": o * a(d.etf_trade_imb).sum(),
                 "q_etf_qi": o * d.etf_qi.iloc[i], "q_micro_mid": o * d.micro_mid_bps.iloc[i], "q_wqi": o * d["wqi"].iloc[i]}
            for h in HS:
                if i + h < n:
                    for k, v in label_defs(dv, av, i, h, EXIT * av[i]).items():
                        r[f"y_{k}_{h}"] = v
                else:
                    for k in DEFS:
                        r[f"y_{k}_{h}"] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def models():
    return {"로지스틱C0.5": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
            "LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)}


def main():
    days = load()
    devs = all_deviations(days, REF_FV)
    _all = pd.read_parquet(f"processed/{DAYS[0]}.parquet").columns
    qcols = sorted(c for c in _all if c.endswith("_qi") and not c.startswith("etf_"))
    wcols = [c[:-3] + "_w" for c in qcols]
    cols = ["etf_spread_bps", "etf_volume", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"] + qcols + wcols
    for dd in DAYS:
        days[dd] = pd.concat([days[dd], pd.read_parquet(f"processed/{dd}.parquet", columns=cols)], axis=1)
    out = []
    for SM in (1, 3):
        sigma = pd.concat([devs[d].rolling(SM, min_periods=1).mean() for d in TRAIN]).std()
        E = build(SM, sigma, days, devs, qcols, wcols)
        base = [c for c in E if c.startswith(("f_", "g_"))]
        sets = {"S2": base, "E5": base + ["q_etf_qi", "q_wqi", "q_micro_mid"]}
        for h in HS:
            for df_ in DEFS:
                col = f"y_{df_}_{h}"
                D = E.dropna(subset=[col])
                preds, ys, ds = {}, [], []
                for fold in folds:
                    tr, va = D[D.date.isin(fold["train"])], D[D.date.isin(fold["val"])]
                    if len(va) == 0 or tr[col].nunique() < 2:
                        continue
                    ys.append(va[col].to_numpy()); ds.append(va.date.to_numpy())
                    for mn, m in models().items():
                        for sn, c in sets.items():
                            m.fit(tr[c], tr[col])
                            preds.setdefault((mn, sn), []).append(m.predict_proba(va[c])[:, 1])
                y, dd = np.concatenate(ys), np.concatenate(ds)
                P = {k: np.concatenate(v) for k, v in preds.items()}
                rng, ud = np.random.default_rng(0), np.unique(dd)
                by = {k: np.where(dd == k)[0] for k in ud}
                boots = [np.concatenate([by[k] for k in rng.choice(ud, len(ud))]) for _ in range(NB)]
                boots = [b for b in boots if len(set(y[b])) == 2]
                for mn in models():
                    r = {"smooth": SM, "h": h, "def": df_, "model": mn, "n": len(y), "pos": round(float(y.mean()), 3)}
                    for sn in sets:
                        r[f"auc_{sn}"] = round(roc_auc_score(y, P[(mn, sn)]), 4)
                        r[f"prauc_{sn}"] = round(average_precision_score(y, P[(mn, sn)]), 4)
                    for nm, fn in (("auc", roc_auc_score), ("prauc", average_precision_score)):
                        v = [fn(y[i], P[(mn, "E5")][i]) - fn(y[i], P[(mn, "S2")][i]) for i in boots]
                        lo, hi = np.percentile(v, [2.5, 97.5])
                        r[f"d_{nm}"] = round(fn(y, P[(mn, "E5")]) - fn(y, P[(mn, "S2")]), 4)
                        r[f"d_{nm}_95%"] = f"[{lo:.3f},{hi:.3f}]"
                    out.append(r)
    res = pd.DataFrame(out)
    res.to_csv(sys.argv[1], index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(res[["smooth", "h", "def", "model", "n", "pos", "auc_S2", "auc_E5", "d_auc", "d_auc_95%", "d_prauc"]].to_string(index=False))
    print("\n=== 요약: 라벨 정의별 ΔAUC(E5−S2), 6개 설정 평균·양수 수·0 제외 수 ===")
    for mn in models():
        for df_ in DEFS:
            x = res[(res.model == mn) & (res["def"] == df_)]
            ex = sum(not (float(c.strip("[]").split(",")[0]) <= 0 <= float(c.strip("[]").split(",")[1])) for c in x["d_auc_95%"])
            print(f"{mn} {df_}: 양성 비율 {x.pos.min():.2f}~{x.pos.max():.2f}, ΔAUC 평균 {x.d_auc.mean():+.4f}, 양수 {(x.d_auc > 0).sum()}/{len(x)}, 0 제외 {ex}/{len(x)}")


if __name__ == "__main__":
    main()
