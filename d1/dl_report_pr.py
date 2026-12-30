"""딥러닝 6개 실행의 보조 지표: PR-AUC(average precision)와 F1(최대 F1 문턱, 낙관적). 개발 14일 walk-forward, 평가 구간 아님.
사용: python d1/dl_report_pr.py <out csv>   (dl_report_b.py 와 같은 폴더 구조)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

R = {"A100_QI있음": ("logs/dl_eval/qi1_cfgQI1", 1), "A100_QI없음": ("logs/dl_eval/qi0_cfgQI1", 0),
     "B_λ0_QI있음": ("logs/dl_eval_lam0/qi1", 1), "B_λ0_QI없음": ("logs/dl_eval_lam0/qi0", 0),
     "C_1초_QI있음": ("logs/dl_eval_coarse/qi1", 1), "C_1초_QI없음": ("logs/dl_eval_coarse/qi0", 0)}
PAIRS = {"PRAUC효과 100ms λ0.3": ("A100_QI있음", "A100_QI없음"), "PRAUC효과 100ms λ0": ("B_λ0_QI있음", "B_λ0_QI없음"),
         "PRAUC효과 1초": ("C_1초_QI있음", "C_1초_QI없음")}
NB = 1000


def best_f1(y, p):
    pr, rc, _ = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(f.max())


def load(n, SM, h):
    d, q = R[n]
    y, p = np.load(Path(d) / f"pred_qi{q}_sm{SM}_h{h}.npy")
    return y, p, np.load(Path(d) / f"dates_sm{SM}_h{h}.npy", allow_pickle=True)


rng, rows = np.random.default_rng(0), []
for SM in (1, 3):
    for h in (5, 10, 30):
        L = {n: load(n, SM, h) for n in R}
        y, _, dts = L["A100_QI있음"]
        for n, (yy, _, dd) in L.items():
            assert np.array_equal(yy, y) and np.array_equal(dd, dts), f"사건이 다름: {n}"
        r = {"smooth": SM, "h": h, "n": len(y), "양성비율(무작위PR)": round(float(y.mean()), 3)}
        for n in R:
            r[f"PR {n}"] = round(average_precision_score(y, L[n][1]), 4)
        for n in R:
            r[f"F1 {n}"] = round(best_f1(y, L[n][1]), 4)
        ud = np.unique(dts)
        by = {k: np.where(dts == k)[0] for k in ud}
        for name, (a, b) in PAIRS.items():
            vals = []
            for _ in range(NB):
                idx = np.concatenate([by[k] for k in rng.choice(ud, len(ud))])
                if len(set(y[idx])) == 2:
                    vals.append(average_precision_score(y[idx], L[a][1][idx]) - average_precision_score(y[idx], L[b][1][idx]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            r[name] = round(average_precision_score(y, L[a][1]) - average_precision_score(y, L[b][1]), 4)
            r[name + " 95%"] = f"[{lo:.3f},{hi:.3f}]"
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 300, "display.max_columns", 40)
print("=== PR-AUC (양성비율 = 무작위 기준)")
print(res[["smooth", "h", "n", "양성비율(무작위PR)"] + [c for c in res if c.startswith("PR ")]].to_string(index=False))
print("\n=== F1 (최대 F1 문턱, 낙관적 — 상대 비교용)")
print(res[["smooth", "h"] + [c for c in res if c.startswith("F1 ")]].to_string(index=False))
for name in PAIRS:
    ex = sum(not (float(c.strip("[]").split(",")[0]) <= 0 <= float(c.strip("[]").split(",")[1])) for c in res[name + " 95%"])
    print(f"\n=== {name} (QI 있음−없음)")
    print(res[["smooth", "h", name, name + " 95%"]].to_string(index=False))
    print(f"  평균 {res[name].mean():+.4f}, 양수 {(res[name] > 0).sum()}/6, 0 제외 {ex}/6")
