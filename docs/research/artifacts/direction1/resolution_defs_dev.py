"""해소 정의 후보별 표본 수·양성 비율 (개발 14일만, 모델 학습 없음).

공통: 3초 평활 평소 대비 괴리(smooth), σ=학습 11일 평활 σ, 사건 = |smooth| ≥ k·σ 첫 진입(기존 find_events), 끝 = |smooth| ≤ 0.5σ.
(1) 연속 해소량: 매 초 y_h = |dev_{t+h}| − |dev_t| (음수=해소). 표본 수, y<0 비율, |dev_t|≥1σ 구간 따로.
(2) 부분 해소(이진): 진입 시 g0=|smooth_t|, 양성 = |dev_{t+h}| ≤ 0.5·g0.
(3) 해소까지 시간(생존): 사건 시작→끝(|smooth| ≤ 0.5σ) 시간, 장 마감까지 안 끝나면 중도절단. 카플란-마이어 중앙값과 t초 안 해소 확률.
사용: python resolution_defs_dev.py <QU 폴더> <출력 csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QU, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(QU))
from dataset import DEV, TRAIN                         # noqa: E402
from event_labels import find_events                   # noqa: E402
from fv_analysis import REF_FV, all_deviations, load   # noqa: E402

assert max(DEV) <= "20260918"
days = load()
devs = all_deviations(days, REF_FV)
SM = 3
sm = {d: devs[d].rolling(SM, min_periods=1).mean() for d in devs}
sigma = pd.concat([sm[d] for d in TRAIN]).std()
H = (1, 2, 5, 10, 30)


def km(durs, cens, grid):
    order = np.argsort(durs)
    d, c = np.asarray(durs)[order], np.asarray(cens)[order]
    n, s, out, k = len(d), 1.0, {}, 0
    for t in grid:
        while k < n and d[k] <= t:
            if not c[k]:
                s *= 1 - 1 / (n - k)
            k += 1
        out[t] = 1 - s
    return out


rows = []
# (1) 연속 해소량: 모든 초
for h in H:
    ys, big = [], []
    for d in DEV:
        dv = np.abs(devs[d].to_numpy())
        y = dv[h:] - dv[:-h]
        ys.append(y)
        big.append(y[dv[:-h] >= sigma])
    y, b = np.concatenate(ys), np.concatenate(big)
    y, b = y[np.isfinite(y)], b[np.isfinite(b)]
    rows.append({"def": "연속 해소량 y_h", "k": "-", "h": h, "n": len(y), "positive_share(y<0)": round(float((y < 0).mean()), 3),
                 "n_|dev|>=1σ": len(b), "pos_share_|dev|>=1σ": round(float((b < 0).mean()), 3), "mean_y": round(float(y.mean()), 3), "mean_y_|dev|>=1σ": round(float(b.mean()), 3)})
# (2) 부분 해소, (3) 생존
for k in (1.0, 1.5, 2.0):
    ev = []
    for d in DEV:
        s = sm[d]
        a, dv, n = np.abs(s.to_numpy()), np.abs(devs[d].to_numpy()), len(s)
        for i in find_events(s, sigma, enter=k, exit=0.5):
            j = i + 1
            while j < n and a[j] > 0.5 * sigma:
                j += 1
            r = {"date": d, "dur": j - i, "cens": j >= n, "g0": a[i]}
            for h in H:
                r[f"half{h}"] = float(dv[i + h] <= 0.5 * a[i]) if i + h < n else np.nan
            ev.append(r)
    e = pd.DataFrame(ev)
    for h in H:
        x = e[f"half{h}"].dropna()
        rows.append({"def": "부분 해소(절반 이하)", "k": k, "h": h, "n": len(x), "positive_share(y<0)": round(float(x.mean()), 3), "n_positive": int(x.sum())})
    grid = [5, 10, 30, 60, 120, 300]
    kmv = km(e.dur.to_numpy(), e.cens.to_numpy(), grid)
    med = next((t for t in range(1, 3000) if km(e.dur.to_numpy(), e.cens.to_numpy(), [t])[t] >= 0.5), None)
    rows.append({"def": "해소까지 시간(생존)", "k": k, "h": "-", "n": len(e), "censored_share": round(float(e.cens.mean()), 3), "KM_median_s": med,
                 **{f"resolved_by_{t}s": round(v, 3) for t, v in kmv.items()}})
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 260, "display.max_columns", 40)
print(f"σ={sigma:.3f}bp (평활 3초, 학습 11일)")
print(res.to_string(index=False))
