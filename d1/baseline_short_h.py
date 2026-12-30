"""짧은 예측 시점(0.1~2초)에서 QI 관련 입력의 증분 예측력 진단(탐색적). 사전 기록: NOTES '해소 라벨 정의·짧은 예측 시점 진단 사전 기록'.
사건·입력(사건 시작 시점의 1초 격자 값)·모형은 기준모형(고정 설정)과 같고, 라벨만 100ms 괴리로 만든다:
  y_h = |100ms 괴리(시작 후 정확히 h초)| ≤ 0.5·|시작 시점 평활 괴리|, h ∈ {0.1, 0.3, 0.5, 1, 2} (+ 5초: 기존 결과와 맞는지 확인용 기준점)
100ms 괴리 = 100ms 격자 프리미엄 − 1초 괴리의 30분 평균 기준선(해당 초의 값). 정수초에서는 1초 판과 같다.
주의: 수신 시각 지연(중앙값 약 0.06초, 종목 간 차이 최대 약 0.04초)이 0.1~0.5초와 같은 크기라 이 구간의 결과는 시각 정렬 오차에 크게 영향받는다.
개발 14일만(코드가 평가 날짜 거부), 서버에서 실행(processed_100ms 필요), CPU 만 사용.
사용: QU_FINE_DIR=processed_100ms python d1/baseline_short_h.py <out csv>   (QU_AB_DAYS=n 은 배선 확인용, QU_AB_NB 부트스트랩 횟수)
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline_labeldefs as BL                     # 같은 폴더: 모형 설정·검증 분할·부트스트랩 규칙을 그대로 가져옴
from dataset import DEV, TRAIN
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load, premium

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
assert max(DEV) <= "20260918"
FINE = Path(os.environ.get("QU_FINE_DIR", "processed_100ms"))
K, EXIT = 1.0, 0.5
HSEC = (0.1, 0.3, 0.5, 1.0, 2.0, 5.0)
STEPS = {h: int(round(h * 10)) for h in HSEC}      # 100ms 격자 칸 수
DAYS, folds, NB = BL.DAYS, BL.folds, BL.NB


def dev100(p100, ma1):
    """100ms 괴리. 칸 r(= r/10 초)은 그 구간 끝 초 ceil(r/10)의 30분 평균 기준선을 쓴다(정수초에서는 1초 판과 같음)."""
    r = np.arange(len(p100))
    sec = np.minimum(np.ceil(r / 10).astype(int), len(ma1) - 1)
    return p100 - ma1[sec]


def main():
    days = load()
    devs = all_deviations(days, REF_FV)
    _all = pd.read_parquet(f"processed/{DAYS[0]}.parquet").columns
    qcols = sorted(c for c in _all if c.endswith("_qi") and not c.startswith("etf_"))
    wcols = [c[:-3] + "_w" for c in qcols]
    cols = ["etf_spread_bps", "etf_volume", "etf_ofi_1", "etf_trade_imb", "etf_qi", "micro_mid_bps"] + qcols + wcols
    for dd in DAYS:
        days[dd] = pd.concat([days[dd], pd.read_parquet(f"processed/{dd}.parquet", columns=cols)], axis=1)
    fine, mism = {}, []
    for dd in DAYS:
        p100 = pd.read_parquet(FINE / f"{dd}.parquet", columns=["premium_bps"]).premium_bps.to_numpy()
        p1 = premium(days[dd], REF_FV)
        assert len(p100) == 10 * (len(p1) - 1) + 1, (dd, len(p100), len(p1))
        diff = np.nanmax(np.abs(p100[::10] - p1.to_numpy()))
        mism.append(diff)
        ma1 = (p1 - devs[dd]).to_numpy()                      # 1초 괴리의 30분 평균 기준선
        fine[dd] = dev100(p100, ma1)
    print(f"1초 판과 100ms 판 프리미엄의 정수초 최대 차이(bp): {max(mism):.2e}", flush=True)
    out = []
    for SM in (1, 3):
        sigma = pd.concat([devs[d].rolling(SM, min_periods=1).mean() for d in TRAIN]).std()
        rows = []
        for date in DAYS:
            d, dev = days[date].copy(), devs[date]
            w = d[wcols].fillna(0).to_numpy()
            d["wqi"] = (w * d[qcols].fillna(0).to_numpy()).sum(1) / np.where(w.sum(1) == 0, 1, w.sum(1))
            sm = dev.rolling(SM, min_periods=1).mean()
            av, dv1 = np.abs(sm.to_numpy()), np.abs(dev.to_numpy())
            f100 = np.abs(fine[date])
            for i in find_events(sm, sigma, K, EXIT):
                o = float(np.sign(sm.iloc[i]))
                a = lambda s: s.iloc[max(i - 4, 0):i + 1]
                r = {"date": date, "f_dev": o * dev.iloc[i], "f_smooth": o * sm.iloc[i], "f_d1": o * (dev.iloc[i] - dev.iloc[max(i - 1, 0)]),
                     "f_d5": o * (dev.iloc[i] - dev.iloc[max(i - 5, 0)]), "f_hr": float(dev.index[i].hour * 60 + dev.index[i].minute),
                     "g_spread": d.etf_spread_bps.iloc[i], "g_vol5": a(d.etf_volume).sum(), "g_ofi5": o * a(d.etf_ofi_1).sum(),
                     "g_timb5": o * a(d.etf_trade_imb).sum(),
                     "q_etf_qi": o * d.etf_qi.iloc[i], "q_micro_mid": o * d.micro_mid_bps.iloc[i], "q_wqi": o * d["wqi"].iloc[i]}
                for h, k in STEPS.items():
                    j = 10 * i + k
                    r[f"y_{h}"] = float(f100[j] <= EXIT * av[i]) if j < len(f100) and not np.isnan(f100[j]) else np.nan
                    if h in (1.0, 2.0, 5.0):               # 1초 판 라벨과 일치 확인용
                        r[f"chk_{h}"] = float(dv1[i + int(h)] <= EXIT * av[i]) if i + int(h) < len(dv1) else np.nan
                rows.append(r)
        E = pd.DataFrame(rows)
        for h in (1.0, 2.0, 5.0):
            ok = E[[f"y_{h}", f"chk_{h}"]].dropna()
            print(f"평활 {SM} h={h}: 100ms 라벨과 1초 라벨 불일치 {(ok.iloc[:, 0] != ok.iloc[:, 1]).mean():.5f} (n={len(ok)})", flush=True)
        base = [c for c in E if c.startswith(("f_", "g_"))]
        sets = {"S2": base, "E5": base + ["q_etf_qi", "q_wqi", "q_micro_mid"]}
        for h in HSEC:
            col = f"y_{h}"
            D = E.dropna(subset=[col])
            preds, ys, ds = {}, [], []
            for fold in folds:
                tr, va = D[D.date.isin(fold["train"])], D[D.date.isin(fold["val"])]
                if len(va) == 0 or tr[col].nunique() < 2:
                    continue
                ys.append(va[col].to_numpy()); ds.append(va.date.to_numpy())
                for mn, m in BL.models().items():
                    for sn, c in sets.items():
                        m.fit(tr[c], tr[col])
                        preds.setdefault((mn, sn), []).append(m.predict_proba(va[c])[:, 1])
            y, dd_ = np.concatenate(ys), np.concatenate(ds)
            P = {kk: np.concatenate(v) for kk, v in preds.items()}
            rng, ud = np.random.default_rng(0), np.unique(dd_)
            by = {kk: np.where(dd_ == kk)[0] for kk in ud}
            boots = [np.concatenate([by[kk] for kk in rng.choice(ud, len(ud))]) for _ in range(NB)]
            boots = [b for b in boots if len(set(y[b])) == 2]
            for mn in BL.models():
                r = {"smooth": SM, "h_sec": h, "model": mn, "n": len(y), "n_pos": int(y.sum()), "pos": round(float(y.mean()), 3)}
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
    print(res[["smooth", "h_sec", "model", "n", "n_pos", "pos", "auc_S2", "auc_E5", "d_auc", "d_auc_95%", "d_prauc"]].to_string(index=False))


if __name__ == "__main__":
    main()
