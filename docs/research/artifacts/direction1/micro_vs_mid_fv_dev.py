"""QI 반영 FV(micro-price NAV) vs QI 없는 FV(mid NAV): 어느 쪽 괴리가 ETF의 다음 움직임을 더 잘 설명하는가. 개발 14일, 1초 데이터만."""
import numpy as np, pandas as pd
from dataset import DEV
assert max(DEV) <= "20260918"
H = (1, 5, 10, 30)
rows = []
for d in DEV:
    f = pd.read_parquet(f"processed/{d}.parquet", columns=["etf_mid_last", "nav_mid", "nav_micro"]).dropna()
    e = f.etf_mid_last
    for name in ("nav_mid", "nav_micro"):
        gap = (e / f[name] - 1) * 1e4          # ETF 가 FV 보다 비싼 정도(bp)
        for h in H:
            fut = (e.shift(-h) / e - 1) * 1e4  # 이후 h초 ETF 수익률(bp)
            m = gap.notna() & fut.notna()
            rows.append((d, name, h, np.corrcoef(gap[m], fut[m])[0, 1], gap.std()))
r = pd.DataFrame(rows, columns=["date", "fv", "h", "corr", "gap_sd"])
t = r.groupby(["fv", "h"]).agg(corr=("corr", "mean"), neg_days=("corr", lambda x: int((x < 0).sum())), gap_sd=("gap_sd", "mean")).round(4)
print(t)
p = r.pivot_table(index=["date", "h"], columns="fv", values="corr")
print("micro 쪽이 더 음(더 잘 설명)인 날 수:", (p.nav_micro < p.nav_mid).groupby("h").sum().to_dict(), "/ 14일")
t.to_csv("docs/research/artifacts/direction1/micro_vs_mid_fv_dev.csv")
