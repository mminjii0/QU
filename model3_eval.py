"""③ 우리 모델 후보 평가와 선택 (docs/superpowers/specs/2026-10-31-model3-design.md 3절).

입력: run_baselines.py --tasks B --direct 의 {runs}_f0.._f5_sec.parquet (LightGBM, 후보 5개 × 분해/직접)
기준: C1 분해 (G0+G1+G2). 후보마다 짝지은 부트스트랩(30분 블록 / 검증일)으로 IC 차이, fold 별 차이·이긴 fold 수.
채택: 전체 구간 IC 차이 두 단위 구간 모두 > 0, 차이 ≥ MIN_GAIN, 이긴 fold ≥ MIN_WINS.
여러 개면 feature 수 → 전체 IC → 직접 학습 순. 없으면 C1 분해.

사용: python model3_eval.py --runs m3  → analysis/m3_candidates.csv, analysis/m3_bootstrap.csv, analysis/m3_choice.json
"""
import argparse
import json

import numpy as np
import pandas as pd

from fv_analysis import OUT
from taskb_sec import DIRECT, SUBSETS, block_sums, metrics_from, paired

MODEL = "lgbm"
BASE = "G0+G1+G2"
CANDIDATES = {"C1 Base": BASE, "C2 +동조": BASE + "+G4a", "C3 +변화": BASE + "+G4b", "C4 +QI×괴리": BASE + "+G4c",
              "C5 +전체": BASE + "+G4a+G4b+G4c"}
MIN_GAIN, MIN_WINS = 0.005, 4


def fold_ic(sums, folds):
    return {f: float(metrics_from(sums[folds == f].sum(0))["ic"]) for f in np.unique(folds)}


def evaluate(sec, n_feat):
    rows, boots = [], []
    for h, s in sec.groupby("h"):
        for sub, zmin in SUBSETS.items():
            base, folds = block_sums(s, MODEL, BASE, zmin)
            base_fold = fold_ic(base, folds)
            for cname, g in CANDIDATES.items():
                for method, label in (("분해", g), ("직접", g + DIRECT)):
                    sums, f2 = block_sums(s, MODEL, label, zmin)
                    assert (f2 == folds).all()
                    m = metrics_from(sums.sum(0))
                    fold = fold_ic(sums, folds)
                    wins = sum(fold[f] > base_fold[f] for f in fold)
                    row = {"h": h, "구간": sub, "후보": cname, "방식": method, "group": g, "n_feat": n_feat[g],
                           "ic": float(m["ic"]), "err_red": float(m["err_red"]), "wins": wins, "folds": len(fold)}
                    is_base = cname == "C1 Base" and method == "분해"
                    for unit in ("block", "day"):
                        if is_base:
                            row |= {f"diff": 0.0, f"lo_{unit}": 0.0, f"hi_{unit}": 0.0}
                            continue
                        r = paired(sums, base, folds, unit)
                        d, lo, hi, p = r["ic"]
                        row |= {"diff": d, f"lo_{unit}": lo, f"hi_{unit}": hi}
                        de, loe, hie, _ = r["err_red"]
                        boots.append({"h": h, "구간": sub, "후보": cname, "방식": method, "unit": unit,
                                      "ic_diff": d, "ic_lo": lo, "ic_hi": hi, "ic_p_gt0": p,
                                      "err_diff": de, "err_lo": loe, "err_hi": hie})
                    rows.append(row)
    t = pd.DataFrame(rows)
    t["pass"] = (t.lo_block > 0) & (t.lo_day > 0) & (t["diff"] >= MIN_GAIN) & (t.wins >= MIN_WINS)
    return t, pd.DataFrame(boots)


def choose(t, h):
    """전체 구간 기준, h 별 선택."""
    c = t[(t.h == h) & (t["구간"] == "전체") & t["pass"]]
    if c.empty:
        return {"h": int(h), "후보": "C1 Base", "방식": "분해", "reason": "채택 조건을 만족한 후보 없음"}
    c = c.assign(direct=(c["방식"] == "직접").astype(int)).sort_values(["n_feat", "ic", "direct"],
                                                                     ascending=[True, False, False])
    r = c.iloc[0]
    return {"h": int(h), "후보": r["후보"], "방식": r["방식"], "ic": float(r.ic), "diff": float(r["diff"]),
            "passed": [f"{a} {b}" for a, b in zip(c["후보"], c["방식"])]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="m3")
    a = p.parse_args(argv)
    sec = pd.concat([pd.read_parquet(OUT / f"{a.runs}_f{i}_sec.parquet") for i in range(6)])
    n_feat = json.loads((OUT / f"{a.runs}_f0_n_feat.json").read_text())
    t, boots = evaluate(sec, n_feat)
    choice = [choose(t, h) for h in sorted(t.h.unique())]
    t.to_csv(OUT / f"{a.runs}_candidates.csv", index=False)
    boots.to_csv(OUT / f"{a.runs}_bootstrap.csv", index=False)
    (OUT / f"{a.runs}_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    print(json.dumps(choice, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
