"""딥러닝 QI 관련 입력 분리 실험 요약 (개발 14일 walk-forward 검증 6일, 평가 구간 아님; 탐색적).

네 실행(모두 ① 설정 = QI 있음 설정, 같은 사건·같은 시드):
  A 전체 포함 = 기존 ① (qi1_cfgQI1)        B ETF QI 만 = 신규 (etf_cfgQI1)
  C 구성종목 QI+micro−mid 만 = 신규 (cons_cfgQI1)   D 전체 제거 = 기존 ③ (qi0_cfgQI1)
비교: B−D, C−D, A−B, A−C (+ 참고로 A−D 는 기존 ①−③ 과 같아야 함).
지표: ROC-AUC 차이, PR-AUC 차이, 같은 날짜를 짝지어 복원추출하는 날짜 부트스트랩 95% 구간(2000회).
사용: python d1/dl_report_split.py <eval 상위 폴더> <출력 csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")        # Windows 콘솔(cp949)에서 "−" 출력 오류 방지
ROOT, OUT = Path(sys.argv[1]), sys.argv[2]
RUNS = {"A": ("qi1_cfgQI1", "1"), "B": ("etf_cfgQI1", "etf"), "C": ("cons_cfgQI1", "cons"), "D": ("qi0_cfgQI1", "0")}
PAIRS = [("B", "D"), ("C", "D"), ("A", "B"), ("A", "C"), ("A", "D")]
SMS, HS, NB = (1, 3), (5, 10, 30), 2000


def load(run, SM, h):
    d, tag = RUNS[run]
    y, p = np.load(ROOT / d / f"pred_qi{tag}_sm{SM}_h{h}.npy")
    return y, p, np.load(ROOT / d / f"dates_sm{SM}_h{h}.npy", allow_pickle=True)


def boot(fn, dates, rng):
    ud = np.unique(dates)
    by = {k: np.where(dates == k)[0] for k in ud}
    vals = []
    for _ in range(NB):
        idx = np.concatenate([by[k] for k in rng.choice(ud, len(ud))])
        try:
            vals.append(fn(idx))
        except ValueError:                       # 한쪽 클래스만 뽑힌 경우
            continue
    return np.percentile(vals, [2.5, 97.5])


rows, rng = [], np.random.default_rng(0)
for SM in SMS:
    for h in HS:
        L = {k: load(k, SM, h) for k in RUNS}
        y0, _, d0 = L["A"]
        for k, (y, _, d) in L.items():           # 재사용 조건: 같은 사건·라벨·날짜가 같은 순서여야 한다
            assert np.array_equal(y, y0) and np.array_equal(d, d0), f"{k}: 사건·라벨·날짜가 A 와 다름 (SM={SM}, h={h})"
        r = {"smooth": SM, "h": h, "n_events": len(y0), "pos": round(float(y0.mean()), 3)}
        for k in RUNS:
            r[f"auc_{k}"] = round(roc_auc_score(y0, L[k][1]), 4)
            r[f"prauc_{k}"] = round(average_precision_score(y0, L[k][1]), 4)
        for a, b in PAIRS:
            pa, pb = L[a][1], L[b][1]
            for name, f in (("auc", roc_auc_score), ("prauc", average_precision_score)):
                diff = lambda idx, pa=pa, pb=pb, f=f: f(y0[idx], pa[idx]) - f(y0[idx], pb[idx])
                lo, hi = boot(diff, d0, rng)
                r[f"{name}_{a}-{b}"] = round(diff(np.arange(len(y0))), 4)
                r[f"{name}_{a}-{b} 95%"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
for name in ("auc", "prauc"):
    print(f"\n{name.upper()} 차이 (양수 설정 수 / 95% 구간이 0 제외한 설정 수)")
    for a, b in PAIRS:
        v = df[f"{name}_{a}-{b}"]
        ex = sum(1 for s in df[f"{name}_{a}-{b} 95%"] if (float(s.strip('[]').split(',')[0]) > 0 or float(s.strip('[]').split(',')[1]) < 0))
        print(f"  {a}−{b}: 평균 {v.mean():+.4f}, 범위 {v.min():+.4f}~{v.max():+.4f}, 양수 {int((v > 0).sum())}/{len(v)}, 구간 0 제외 {ex}/{len(v)}")
