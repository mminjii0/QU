"""Phase 1 단계 2: 다시 학습한 fold 의 초 단위 예측을 기존 산출물(b3·m3)과 대조한다.

비교 항목: 같은 초·같은 열의 예측값 최대 절대 차이, 과제 B′ IC (taskb_sec.metrics_from), QI 효과 ΔIC (G0+G1+G2 − G0+G1).
판정: LightGBM 은 같은 CPU·스레드·seed 이므로 예측 차이 0 을 기대한다. 선형은 BLAS 스레드 수가 원래 실행과 달라
부동소수점 차이를 허용한다 (예측 1e-6 bp, IC 1e-9).

사용: python retrain_check.py --fold 0  → analysis/phase1/retrain_check_f{fold}.csv, .json
"""
import argparse
import json

import numpy as np
import pandas as pd

from fv_analysis import OUT
from taskb_sec import DIRECT, block_sums, metrics_from

TOL = {"lgbm": (0.0, 0.0), "linear": (1e-6, 1e-9)}     # (예측 bp, IC)
KEYS = ["h", "time"]


def compare(new, old, cols):
    m = new[KEYS + cols].merge(old[KEYS + cols], on=KEYS, suffixes=("_new", "_old"), how="outer", indicator=True)
    assert (m._merge == "both").all(), f"초 집합이 다름: {m._merge.value_counts().to_dict()}"
    return {c: float(np.nanmax(np.abs(m[f"{c}_new"].to_numpy(float) - m[f"{c}_old"].to_numpy(float)))) for c in cols}


def ic(sec, model, group):
    return {int(h): float(metrics_from(block_sums(s, model, group, 0.0)[0].sum(0))["ic"]) for h, s in sec.groupby("h")}


def check(fold):
    rows = []
    pairs = [("retrain_b3", "b3", "pe|", "pn|"), ("retrain_m3", "m3", "pd|", None)]
    for new_name, old_name, p1, p2 in pairs:
        new = pd.read_parquet(OUT / "phase1" / f"{new_name}_f{fold}_sec.parquet")
        old = pd.read_parquet(OUT / f"{old_name}_f{fold}_sec.parquet")
        cols = [c for c in new.columns if c.startswith(p1) or (p2 and c.startswith(p2))]
        assert set(cols) <= set(old.columns), sorted(set(cols) - set(old.columns))
        diff = compare(new, old, cols)
        groups = sorted({(c.split("|")[1], c.split("|")[2]) for c in cols})
        for model, g in groups:
            name = g + (DIRECT if p1 == "pd|" else "")
            a, b = ic(new, model, name), ic(old, model, name)
            pred = max(v for c, v in diff.items() if c.split("|")[1:] == [model, g])
            for h in a:
                rows.append({"source": old_name, "model": model, "group": name, "h": h, "max_abs_pred_diff_bp": pred,
                             "ic_new": a[h], "ic_old": b[h], "ic_diff": a[h] - b[h]})
    t = pd.DataFrame(rows)
    t["pass"] = [abs(r.max_abs_pred_diff_bp) <= TOL[r.model][0] and abs(r.ic_diff) <= TOL[r.model][1] for r in t.itertuples()]
    dic = []
    for (src, model, h), s in t[t.source == "b3"].groupby(["source", "model", "h"]):
        g = s.set_index("group")
        dic.append({"model": model, "h": int(h), "dIC_new": float(g.ic_new["G0+G1+G2"] - g.ic_new["G0+G1"]),
                    "dIC_old": float(g.ic_old["G0+G1+G2"] - g.ic_old["G0+G1"])})
    dic = pd.DataFrame(dic).assign(diff=lambda d: d.dIC_new - d.dIC_old)
    return t, dic


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=0)
    a = p.parse_args(argv)
    t, dic = check(a.fold)
    status = "verified_retrain_one_fold" if t["pass"].all() else "retrain_mismatch"
    t.to_csv(OUT / "phase1" / f"retrain_check_f{a.fold}.csv", index=False)
    (OUT / "phase1" / f"retrain_check_f{a.fold}.json").write_text(json.dumps(
        {"fold": a.fold, "status": status, "tolerance": TOL, "qi_delta_ic": dic.to_dict("records")},
        ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    print(dic.to_string(index=False))
    print(status)


if __name__ == "__main__":
    main()
