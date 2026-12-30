"""딥러닝 6 fold 검증 결과 요약(개발 14일 walk-forward, 평가 구간 아님): QI 있음 vs 없음 AUC 차이, 날짜 부트스트랩 95% 구간, LightGBM 기준선과 비교.

입력: dl_run.py eval 출력 폴더 세 개 (같은 사건·같은 순서로 저장됨)
  ① QI 있음 설정 + QI 입력   ② QI 없음 설정 + QI 제거   ③ 통제: QI 있음 설정 + QI 제거
출력: 표(stdout)와 csv. 비교 규칙은 NOTES '딥러닝 단계 사전 기록'에 적은 것:
  ①−③ = 같은 설정에서 QI 입력만 뺀 효과(주 비교), ①−② = 각자 선택한 설정끼리(사전 규칙),
  LightGBM 기준선(baseline_resolution_dev.csv)의 ④ AUC·QI 증분(④−③) 과 나란히.
사용: python d1/dl_report.py <eval 상위 폴더> <baseline csv> <출력 csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT, BASE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
RUNS = {"①": ("qi1_cfgQI1", 1), "②": ("qi0_cfgQI0", 0), "③": ("qi0_cfgQI1", 0)}
SMS, HS, NB = (1, 3), (5, 10, 30), 2000


def load(run, SM, h):
    d, q = RUNS[run]
    y, p = np.load(ROOT / d / f"pred_qi{q}_sm{SM}_h{h}.npy")
    return y, p, np.load(ROOT / d / f"dates_sm{SM}_h{h}.npy", allow_pickle=True)


def boot(fn, dates, rng):
    """날짜 복원추출 부트스트랩. fn(idx) → 통계량."""
    ud = np.unique(dates)
    by = {k: np.where(dates == k)[0] for k in ud}
    vals = []
    for _ in range(NB):
        idx = np.concatenate([by[k] for k in rng.choice(ud, len(ud))])
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    return np.percentile(vals, [2.5, 97.5])


base = pd.read_csv(BASE)
rows, rng = [], np.random.default_rng(0)
for SM in SMS:
    for h in HS:
        y1, p1, d1 = load("①", SM, h)
        y2, p2, d2 = load("②", SM, h)
        y3, p3, d3 = load("③", SM, h)
        assert np.array_equal(y1, y2) and np.array_equal(y1, y3), "세 실행의 사건·라벨이 같아야 함"
        auc = lambda p, idx=slice(None): roc_auc_score(y1[idx], p[idx])
        r = {"smooth": SM, "h": h, "n_events": len(y1), "pos": round(float(y1.mean()), 3),
             "auc_①QI있음": round(auc(p1), 4), "auc_②QI없음(자기설정)": round(auc(p2), 4), "auc_③QI없음(①설정)": round(auc(p3), 4)}
        for name, (a, b) in {"①−③(같은 설정, QI 효과)": (p1, p3), "①−②(각자 설정)": (p1, p2)}.items():
            diff = lambda idx, a=a, b=b: roc_auc_score(y1[idx], a[idx]) - roc_auc_score(y1[idx], b[idx])
            lo, hi = boot(diff, d1, rng)
            r[name] = round(diff(np.arange(len(y1))), 4)
            r[name + " 95%구간"] = f"[{lo:.3f}, {hi:.3f}]"
        for m in ("로지스틱", "LightGBM"):
            b = base[(base.smooth == SM) & (base.h == h) & (base.model == m)]
            r[f"기준선{m} ④AUC"] = float(b[b.set == "④ +QI"].auc.iloc[0]) if len(b) else np.nan
            inc = b[b.set.astype(str).str.contains("QI증분\\(④−③\\) 날짜별")]
            r[f"기준선{m} QI증분"] = float(inc.auc.iloc[0]) if len(inc) else np.nan
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(res.to_string(index=False))
# (a) 회귀: 괴리 구간 MAE (표준화 전 bp), 지속·mid NAV·micro NAV 기준과 비교
import json
for k, (d, q) in RUNS.items():
    s = json.load(open(ROOT / d / f"summary_qi{q}.json"))
    print(f"\n[(a) 회귀 MAE bp, 괴리 구간] {k} {d}")
    print(pd.DataFrame(s["mae_in_gap"]).round(3).to_string(index=False))
