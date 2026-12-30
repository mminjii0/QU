"""1초 입력(A) vs 100ms 초 미만 경로 추가 입력(B): 같은 사건, 같은 모델(고정 설정), QI 증분(④−③) 비교. 개발 14일만.
사건·라벨은 baseline_resolution.py 와 같음(1초 데이터). B 는 A 의 모든 열 + 사건 시각 t 직전 1초 (t-1, t] 의 100ms 경로:
  ② 괴리 경로(premium 의 t-0.1k − t, k=1..9) / ③ 호가 폭 경로, OFI·체결 불균형 10칸 / ④ ETF QI·micro−mid·가중 QI 경로(t-0.1k − t, k=1..9). 부호는 괴리 방향 기준.
사용: PYTHONPATH=. QU_FINE_DIR=processed_100ms python d1/compare_resolution_100ms.py <출력 csv>
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import DEV, TRAIN, WALK_FORWARD
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load

warnings.filterwarnings("ignore")
K, EXIT, HS, STEPS = 1.0, 0.5, (5, 10, 30), 10
FINE = os.environ.get("QU_FINE_DIR", "processed_100ms")


def fine_arrays(date):
    """100ms 파일에서 필요한 열을 읽어 경로 계산용 배열을 만든다 (구성종목 가중 QI 포함)."""
    cols_all = pd.read_parquet(f"{FINE}/{date}.parquet").columns
    qc = [c for c in cols_all if c.endswith("_qi") and not c.startswith("etf_")]
    wc = [c[:-3] + "_w" for c in qc]
    F = pd.read_parquet(f"{FINE}/{date}.parquet", columns=["premium_bps", "etf_spread_bps", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"] + qc + wc)
    w = F[wc].fillna(0).to_numpy(float)
    wqi = (w * F[qc].fillna(0).to_numpy(float)).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
    return {"prem": F.premium_bps.to_numpy(float), "spr": F.etf_spread_bps.to_numpy(float), "ofi": F.etf_ofi_1.to_numpy(float),
            "timb": F.etf_trade_imb.to_numpy(float), "etf_qi": F.etf_qi.to_numpy(float), "mm": F.micro_mid_bps.to_numpy(float), "wqi": wqi}


def path_features(A, i, o):
    """1초 격자 시각 i 직전 1초의 100ms 경로. 100ms 격자 인덱스는 10*i (두 격자 모두 09:05:00 시작)."""
    j = STEPS * i
    ix = np.maximum(j - np.arange(1, STEPS), 0)          # t-0.1k, k=1..9
    st = lambda a, sgn: sgn * (a[ix] - a[j])
    fl = np.maximum(j - np.arange(0, STEPS), 0)          # 구간 (t-1, t] 의 10칸
    r = {}
    for k, v in enumerate(st(A["prem"], o)): r[f"pp_prem{k+1}"] = v
    for k, v in enumerate(st(A["spr"], 1.0)): r[f"gp_spr{k+1}"] = v
    for k, v in enumerate(o * A["ofi"][fl]): r[f"gp_ofi{k}"] = v
    for k, v in enumerate(o * A["timb"][fl]): r[f"gp_timb{k}"] = v
    for name in ("etf_qi", "mm", "wqi"):
        for k, v in enumerate(st(A[name], o)): r[f"qp_{name}{k+1}"] = v
    return r


def one_second_features(d, dev, sm, i, o):
    a5 = lambda s: s.iloc[max(i - 4, 0):i + 1]
    r = {"f_dev": o * dev.iloc[i], "f_smooth": o * sm.iloc[i], "f_d1": o * (dev.iloc[i] - dev.iloc[max(i - 1, 0)]),
         "f_d5": o * (dev.iloc[i] - dev.iloc[max(i - 5, 0)]), "f_hr": float(dev.index[i].hour * 60 + dev.index[i].minute),
         "g_spread": d.etf_spread_bps.iloc[i], "g_vol5": a5(d.etf_volume).sum(), "g_ofi5": o * a5(d.etf_ofi_1).sum(),
         "g_timb5": o * a5(d.etf_trade_imb).sum(),
         "q_etf_qi": o * d.etf_qi.iloc[i], "q_micro_mid": o * d.micro_mid_bps.iloc[i], "q_wqi": o * d["wqi"].iloc[i]}
    return r


def build(days, devs, SM, sigma):
    rows = []
    for date in DEV:
        d, dev = days[date], devs[date]
        sm = dev.rolling(SM, min_periods=1).mean()
        av, dv, n = np.abs(sm.to_numpy()), np.abs(dev.to_numpy()), len(sm)
        A = fine_arrays(date)
        for i in find_events(sm, sigma, K, EXIT):
            o = float(np.sign(sm.iloc[i]))
            r = {"date": date, **one_second_features(d, dev, sm, i, o), **path_features(A, i, o)}
            for h in HS:
                r[f"y{h}"] = float(dv[i + h] <= 0.5 * av[i]) if i + h < n else np.nan
            rows.append(r)
    return pd.DataFrame(rows).fillna(0.0)


def models():
    return {"로지스틱": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)),
            "LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)}


def main(out_csv):
    assert max(DEV) <= "20260918"
    days = load()
    devs = all_deviations(days, REF_FV)
    for dd_ in DEV:
        extra = ["etf_spread_bps", "etf_volume", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"]
        allc = pd.read_parquet(f"processed/{dd_}.parquet").columns
        qc = [c for c in allc if (c.endswith("_qi") or c.endswith("_w")) and not c.startswith("etf_")]
        days[dd_] = pd.concat([days[dd_], pd.read_parquet(f"processed/{dd_}.parquet", columns=extra + qc)], axis=1)
        d = days[dd_]
        qq = [c for c in qc if c.endswith("_qi")]
        ww = [c[:-3] + "_w" for c in qq]
        w = d[ww].fillna(0).to_numpy()
        d["wqi"] = (w * d[qq].fillna(0).to_numpy()).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
    out = []
    for SM in (1, 3):
        sigma = pd.concat([devs[x].rolling(SM, min_periods=1).mean() for x in TRAIN]).std()
        E = build(days, devs, SM, sigma)
        fa = [c for c in E if c.startswith("f_")]; ga = [c for c in E if c.startswith("g_")]; qa = [c for c in E if c.startswith("q_")]
        pp = [c for c in E if c.startswith("pp_")]; gp = [c for c in E if c.startswith("gp_")]; qp = [c for c in E if c.startswith("qp_")]
        S = {"A": {"②": fa, "③": fa + ga, "④": fa + ga + qa},
             "B": {"②": fa + pp, "③": fa + pp + ga + gp, "④": fa + pp + ga + gp + qa + qp}}
        for h in HS:
            D = E.dropna(subset=[f"y{h}"]) if E[f"y{h}"].isna().any() else E
            P, ys, ds = {}, [], []
            for fold in WALK_FORWARD:
                tr, va = D[D.date.isin(fold["train"])], D[D.date.isin(fold["val"])]
                if len(va) == 0 or tr[f"y{h}"].nunique() < 2:
                    continue
                ys.append(va[f"y{h}"].to_numpy()); ds.append(va.date.to_numpy())
                for mn, m in models().items():
                    for res, sets in S.items():
                        for sn, cols in sets.items():
                            m.fit(tr[cols], tr[f"y{h}"])
                            P.setdefault((mn, res, sn), []).append(m.predict_proba(va[cols])[:, 1])
            y, dd = np.concatenate(ys), np.concatenate(ds)
            P = {k: np.concatenate(v) for k, v in P.items()}
            for (mn, res, sn), p in P.items():
                out.append({"smooth": SM, "h": h, "model": mn, "input": res, "set": sn, "n": len(y), "pos": round(float(y.mean()), 3), "auc": round(roc_auc_score(y, p), 4)})
            rng, ud = np.random.default_rng(0), np.unique(dd)
            for mn in models():
                inc = lambda res, idx: roc_auc_score(y[idx], P[(mn, res, "④")][idx]) - roc_auc_score(y[idx], P[(mn, res, "③")][idx])
                allx = np.arange(len(y))
                bs = {"A": [], "B": [], "B−A": []}
                for _ in range(2000):
                    idx = np.concatenate([np.where(dd == k)[0] for k in rng.choice(ud, len(ud))])
                    if len(set(y[idx])) < 2:
                        continue
                    a, b = inc("A", idx), inc("B", idx)
                    bs["A"].append(a); bs["B"].append(b); bs["B−A"].append(b - a)
                for k, v in bs.items():
                    lo, hi = np.percentile(v, [2.5, 97.5])
                    pt = {"A": inc("A", allx), "B": inc("B", allx), "B−A": inc("B", allx) - inc("A", allx)}[k]
                    out.append({"smooth": SM, "h": h, "model": mn, "input": k, "set": "QI증분(④−③) 점추정·95%구간", "auc": round(pt, 4), "lo": round(lo, 4), "hi": round(hi, 4)})
    res = pd.DataFrame(out)
    res.to_csv(out_csv, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(res[res.set.str.contains("QI증분")].to_string(index=False))
    print(res[~res.set.str.contains("QI증분")][["smooth", "h", "model", "input", "set", "auc"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
