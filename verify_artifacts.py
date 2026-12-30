"""저장된 초 단위 예측(analysis/*_f{i}_sec.parquet)을 지금 코드로 다시 채점해 analysis/ 의 요약 CSV 와 비교한다 (쓰기 없음).

모델은 다시 학습하지 않는다. 근거 기록: docs/research/artifacts/sept_dev/README.md, docs/research/evidence-registry.csv

사용: python verify_artifacts.py
"""
import json

import numpy as np
import pandas as pd

from fv_analysis import OUT

def cmp(name, new, old_path):
    old = pd.read_csv(old_path, dtype={"대상": str})
    if "대상" in old:                      # CSV 저장 때 빠진 종목코드 앞의 0
        old["대상"] = old["대상"].map(lambda x: x.zfill(6) if x.isdigit() else x)
    new = new.reset_index(drop=True)
    ok = list(new.columns) == list(old.columns) and new.shape == old.shape
    diff = 0.0
    if ok:
        for c in new.columns:
            if pd.api.types.is_numeric_dtype(new[c]):
                d = np.nanmax(np.abs(new[c].to_numpy(float) - old[c].to_numpy(float))) if len(new) else 0
                both_nan = (new[c].isna() == old[c].isna()).all()
                ok &= both_nan; diff = max(diff, 0 if np.isnan(d) else d)
            else:
                ok &= (new[c].astype(str).to_numpy() == old[c].astype(str).to_numpy()).all()
    print(f"{name}: {'일치' if ok and diff < 1e-9 else '불일치'} (최대 차이 {diff:.2e}, shape {new.shape} vs {old.shape})", flush=True)

import taskb_sec
sec = pd.concat([pd.read_parquet(OUT / f"b3_f{i}_sec.parquet") for i in range(6)])
s, b, d = taskb_sec.score(sec)
cmp("b3_sec_scores", s, OUT / "b3_sec_scores.csv"); cmp("b3_sec_bootstrap", b, OUT / "b3_sec_bootstrap.csv"); cmp("b3_sec_days", d, OUT / "b3_sec_days.csv")

import model3_eval
sec = pd.concat([pd.read_parquet(OUT / f"m3_f{i}_sec.parquet") for i in range(6)])
t, bo = model3_eval.evaluate(sec, json.loads((OUT / "m3_f0_n_feat.json").read_text()))
cmp("m3_candidates", t, OUT / "m3_candidates.csv"); cmp("m3_bootstrap", bo, OUT / "m3_bootstrap.csv")
ch = [model3_eval.choose(t, h) for h in sorted(t.h.unique())]
print("m3_choice:", "일치" if json.loads(json.dumps(ch, ensure_ascii=False)) == json.loads((OUT / "m3_choice.json").read_text()) else "불일치", flush=True)

import rq1_table, rq1_nav_forecast
f, bl = rq1_table.collect(rq1_nav_forecast.load())
cmp("rq1_table_folds", f, OUT / "rq1_table_folds.csv"); cmp("rq1_table_groups", rq1_table.group_table(bl), OUT / "rq1_table_groups.csv")

import rq3
import dataset as D
sec = pd.concat([pd.read_parquet(OUT / f"rq3_f{i}_sec.parquet") for i in range(6)])
w = pd.read_csv(D.SRC / "pdf_weights.csv", dtype={"date": str}).set_index("date")
g, st, summ = rq3.evaluate(sec, w.loc[[x for x in D.DEV if x in w.index]].mean().to_dict())
cmp("rq3_groups", g, OUT / "rq3_groups.csv"); cmp("rq3_stocks", st, OUT / "rq3_stocks.csv")
print("rq3_stock_summary:", "일치" if json.loads(json.dumps(summ, ensure_ascii=False)) == json.loads((OUT / "rq3_stock_summary.json").read_text()) else "불일치")
