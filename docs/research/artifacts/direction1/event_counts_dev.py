"""방향 1 사건 수 확인: 정의(평활 창 × 진입 문턱)별 사건 수와 해소 비율. 개발 14일만, 모델 학습 없음.

사건 = |평활 평소대비 괴리| 가 진입 문턱(k·σ)을 처음 넘은 시점, 이후 |평활| ≤ 0.5σ 로 돌아오면 끝(기존 event_labels.find_events 와 같은 규칙).
σ 는 같은 평활 창으로 계산한 학습 기간(TRAIN) 평활 괴리의 표준편차(event_labels 와 같은 방식).
해소(붙음) = 진입 h초 뒤 |평소대비 괴리| ≤ 0.5σ (label1 과 같은 정의, 원 괴리 기준), 도달 = h초 안에 한 번이라도 평활 ≤ 0.5σ.
사용: python event_counts_dev.py <QU 폴더> <출력 csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QU, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(QU))
from dataset import DEV, TRAIN, VAL      # noqa: E402
from event_labels import find_events     # noqa: E402
from fv_analysis import REF_FV, all_deviations, load  # noqa: E402

assert max(DEV) <= "20260918"
days = load()
devs = all_deviations(days, REF_FV)
H = (1, 2, 5, 10, 30)
rows = []
for w in (1, 3):
    sm = {d: devs[d].rolling(w, min_periods=1).mean() for d in devs}
    sigma = pd.concat([sm[d] for d in TRAIN]).std()
    for k in (1.0, 1.5, 2.0, 3.0):
        ev = []
        for d in DEV:
            s = sm[d]
            a = np.abs(s.to_numpy())
            dv = np.abs(devs[d].to_numpy())
            n = len(s)
            idx = find_events(s, sigma, enter=k, exit=0.5)
            anomaly = int(days[d].anomaly_day.iloc[0])
            for i in idx:
                j = i + 1
                while j < n and a[j] > 0.5 * sigma:
                    j += 1
                r = {"date": d, "anomaly": anomaly, "dur": j - i, "in_train": d in TRAIN}
                for h in H:
                    if i + h < n:
                        r[f"at{h}"] = float(dv[i + h] <= 0.5 * sigma)
                        r[f"by{h}"] = float((a[i + 1:i + h + 1] <= 0.5 * sigma).any())
                    else:
                        r[f"at{h}"] = r[f"by{h}"] = np.nan
                ev.append(r)
        e = pd.DataFrame(ev)
        per_day = e.groupby("date").size().reindex(list(DEV), fill_value=0)
        rec = {"smooth_w": w, "enter_k": k, "enter_bp": round(k * sigma, 2), "exit_bp": round(0.5 * sigma, 2), "sigma_bp": round(sigma, 3),
               "events": len(e), "per_day_mean": round(len(e) / len(DEV), 1), "per_day_min": int(per_day.min()), "per_day_max": int(per_day.max()),
               "events_val6": int(e.date.isin(VAL).sum()) if False else int(per_day[[d for d in DEV if d in VAL]].sum()),
               "events_ex_anomaly": int((e.anomaly == 0).sum()),
               "dur_median_s": float(e.dur.median()), "dur_lt2s_share": round(float((e.dur < 2).mean()), 3), "dur_ge5s_share": round(float((e.dur >= 5).mean()), 3)}
        for h in H:
            rec[f"resolved_at{h}"] = round(float(e[f"at{h}"].mean()), 3)
        for h in (5, 10, 30):
            rec[f"reached_by{h}"] = round(float(e[f"by{h}"].mean()), 3)
        rows.append(rec)
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print("DEV days", len(DEV), "TRAIN", len(TRAIN), "VAL", len(VAL))
print(res.to_string(index=False))
