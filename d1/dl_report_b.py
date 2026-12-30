"""B-1(λ=0), B-2(1초 입력) 결과를 기존 100ms 판(①·③)과 한 번에 비교. 개발 14일 walk-forward, 평가 구간 아님.
사용: python d1/dl_report_b.py <out csv>
실행 폴더(서버 서버 작업 폴더 기준):
  100ms, λ=0.3: logs/dl_eval/qi1_cfgQI1 (QI 있음), logs/dl_eval/qi0_cfgQI1 (QI 제거, 같은 설정)
  100ms, λ=0  : logs/dl_eval_lam0/qi1, logs/dl_eval_lam0/qi0
  1초 입력      : logs/dl_eval_coarse/qi1, logs/dl_eval_coarse/qi0
모든 실행이 ① 설정(T=10)이라 사건·라벨이 같아야 하며 아니면 중단한다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = {"A_100ms_λ0.3_QI있음": ("logs/dl_eval/qi1_cfgQI1", 1), "A_100ms_λ0.3_QI없음": ("logs/dl_eval/qi0_cfgQI1", 0),
     "B_100ms_λ0_QI있음": ("logs/dl_eval_lam0/qi1", 1), "B_100ms_λ0_QI없음": ("logs/dl_eval_lam0/qi0", 0),
     "C_1초_λ0.3_QI있음": ("logs/dl_eval_coarse/qi1", 1), "C_1초_λ0.3_QI없음": ("logs/dl_eval_coarse/qi0", 0)}
PAIRS = {"QI효과 100ms λ0.3 (A있음−A없음)": ("A_100ms_λ0.3_QI있음", "A_100ms_λ0.3_QI없음"),
         "QI효과 100ms λ0 (B있음−B없음)": ("B_100ms_λ0_QI있음", "B_100ms_λ0_QI없음"),
         "QI효과 1초 λ0.3 (C있음−C없음)": ("C_1초_λ0.3_QI있음", "C_1초_λ0.3_QI없음"),
         "λ0 − λ0.3 (QI있음)": ("B_100ms_λ0_QI있음", "A_100ms_λ0.3_QI있음"),
         "1초 − 100ms (QI있음)": ("C_1초_λ0.3_QI있음", "A_100ms_λ0.3_QI있음")}
NB = 2000


def load(name, SM, h):
    d, q = R[name]
    y, p = np.load(Path(d) / f"pred_qi{q}_sm{SM}_h{h}.npy")
    return y, p, np.load(Path(d) / f"dates_sm{SM}_h{h}.npy", allow_pickle=True)


def ci(fn, dates, rng):
    ud = np.unique(dates)
    by = {k: np.where(dates == k)[0] for k in ud}
    v = []
    for _ in range(NB):
        idx = np.concatenate([by[k] for k in rng.choice(ud, len(ud))])
        try:
            v.append(fn(idx))
        except ValueError:
            pass
    return np.percentile(v, [2.5, 97.5])


rng, rows = np.random.default_rng(0), []
for SM in (1, 3):
    for h in (5, 10, 30):
        L = {n: load(n, SM, h) for n in R}
        y0, _, d0 = L[next(iter(L))]
        for n, (y, _, d) in L.items():
            assert np.array_equal(y, y0) and np.array_equal(d, d0), f"사건이 다름: {n} sm{SM} h{h}"
        r = {"smooth": SM, "h": h, "n": len(y0), **{f"AUC {n}": round(roc_auc_score(y0, L[n][1]), 4) for n in R}}
        for name, (a, b) in PAIRS.items():
            f = lambda idx, a=a, b=b: roc_auc_score(y0[idx], L[a][1][idx]) - roc_auc_score(y0[idx], L[b][1][idx])
            lo, hi = ci(f, d0, rng)
            r[name] = round(f(np.arange(len(y0))), 4)
            r[name + " 95%"] = f"[{lo:.3f},{hi:.3f}]"
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 300, "display.max_columns", 40)
auc = [c for c in res if c.startswith("AUC")]
print("=== AUC (6개 설정 × 6개 실행)")
print(res[["smooth", "h", "n"] + auc].to_string(index=False))
for name in PAIRS:
    print(f"\n=== {name}: 평균차, 부호(양수 개수/6), 구간이 0 제외 개수")
    ex = sum(not (float(c.strip("[]").split(",")[0]) <= 0 <= float(c.strip("[]").split(",")[1])) for c in res[name + " 95%"])
    print(res[["smooth", "h", name, name + " 95%"]].to_string(index=False))
    print(f"  평균 {res[name].mean():+.4f}, 양수 {(res[name] > 0).sum()}/6, 0 제외 {ex}/6")
