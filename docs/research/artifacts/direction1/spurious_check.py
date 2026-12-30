"""평활 없음(1초) 사건 중 '순간 튐'(가짜 사건) 비율 점검. 개발 14일만."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
QU = Path(sys.argv[1]); sys.path.insert(0, str(QU))
from dataset import DEV, TRAIN
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load
assert max(DEV) <= "20260918"
days = load(); devs = all_deviations(days, REF_FV)
sig1 = pd.concat([devs[d] for d in TRAIN]).std()
sm3 = {d: devs[d].rolling(3, min_periods=1).mean() for d in devs}
sig3 = pd.concat([sm3[d] for d in TRAIN]).std()
rows = []
for d in DEV:
    a1 = np.abs(devs[d].to_numpy()); n = len(a1)
    e1 = find_events(devs[d], sig1, 1.0, 0.5)
    e3 = np.array(find_events(sm3[d], sig3, 1.0, 0.5))
    for i in e1:
        j = i + 1
        while j < n and a1[j] > 0.5 * sig1:
            j += 1
        near = bool(len(e3) and (np.abs(e3 - i) <= 3).any())          # 3초 평활 사건이 ±3초 안에 있는가
        peak = a1[i:j].max()
        r = {"dur": j - i, "matched3": near, "peak_over_sigma": peak / sig1}
        r["half10"] = float(a1[i + 10] <= 0.5 * a1[i]) if i + 10 < n else np.nan
        r["full10"] = float(a1[i + 10] <= 0.5 * sig1) if i + 10 < n else np.nan
        rows.append(r)
e = pd.DataFrame(rows)
print(f"평활 없음 1σ 사건 {len(e)}개")
print(f"  3초 평활 사건과 ±3초 안에 겹침: {e.matched3.mean():.1%}  (안 겹침 {(~e.matched3).mean():.1%} = {int((~e.matched3).sum())}개)")
print(f"  지속 1초 이하(다음 초에 바로 복귀): {(e.dur<=1).mean():.1%}, 2초 이하: {(e.dur<=2).mean():.1%}")
for name, m in [("겹침", e.matched3), ("안 겹침(순간 튐 후보)", ~e.matched3)]:
    x = e[m]
    print(f"  [{name}] n={len(x)}, 지속 중앙값 {x.dur.median():.0f}초, 최대 크기(σ배) 중앙값 {x.peak_over_sigma.median():.2f}, 10초 뒤 절반 이하 {x.half10.mean():.1%}, 완전복귀 {x.full10.mean():.1%}")
