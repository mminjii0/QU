"""개발 OOF 에서 CTRADE × QI 상호작용 (M11 − M01) − (M10 − M00) 의 짝지은 부트스트랩 구간 (exploratory_dev_interaction).

Phase 1 고정 C1 예측 (analysis/phase1/fixed_c1_f{i}_sec.parquet) 을 taskb_sec 의 과제 B′ 채점 그대로 쓴다.
네 묶음에 같은 재표본(30분 블록 / 날짜, 2000회, seed 0)을 쓰고, 재표본마다 상호작용을 직접 계산한다 (두 구간을 따로 빼지 않음).
결과가 어떻든 feature·모델·Phase 2 프로토콜은 바꾸지 않는다.

사용: python interaction_ci.py  → analysis/phase1/dev_interaction.csv
"""
import numpy as np
import pandas as pd

from bootstrap_ci import N_BOOT
from fv_analysis import OUT
from taskb_sec import block_sums, metrics_from, resample_weights

SETS = ("M11", "M01", "M10", "M00")
STATUS = "exploratory_dev_interaction"


def interaction(ic):
    return (ic["M11"] - ic["M01"]) - (ic["M10"] - ic["M00"])


def evaluate(sec, model="lgbm", method="decomposed", n_boot=N_BOOT, seed=0):
    suffix = "" if method == "decomposed" else "@직접"
    rows = []
    for h, s in sec.groupby("h"):
        sums, folds = {}, None
        for g in SETS:
            sums[g], f = block_sums(s, model, g + suffix, 0.0)
            assert folds is None or (f == folds).all()      # 네 묶음이 같은 블록 순서
            folds = f
        point = {g: metrics_from(sums[g].sum(0))["ic"] for g in SETS}
        days = np.unique(folds)
        one = {int(d): float(interaction({g: metrics_from(sums[g][folds == d].sum(0))["ic"] for g in SETS})) for d in days}
        lodo = {int(d): float(interaction({g: metrics_from(sums[g][folds != d].sum(0))["ic"] for g in SETS})) for d in days}
        r = {"h": int(h), "model": model, "method": method, "구간": "전체", "status": STATUS,
             "dIC_qi_no_ctrade": float(point["M10"] - point["M00"]), "dIC_qi_with_ctrade": float(point["M11"] - point["M01"]),
             "interaction": float(interaction(point)), "positive_days": sum(v > 0 for v in one.values()),
             "lodo_min": min(lodo.values()), "lodo_max": max(lodo.values()), "n_boot": n_boot, "seed": seed}
        for unit in ("block", "day"):
            w = resample_weights(folds, unit, n_boot, seed)
            draws = interaction({g: metrics_from(w @ sums[g])["ic"] for g in SETS})
            draws = draws[np.isfinite(draws)]
            lo, hi = np.percentile(draws, [2.5, 97.5])
            r |= {f"lo_{unit}": float(lo), f"hi_{unit}": float(hi), f"p_gt0_{unit}": float((draws > 0).mean())}
        rows.append(r | {f"day{d}": v for d, v in one.items()})
    return pd.DataFrame(rows)


def main():
    sec = pd.concat([pd.read_parquet(OUT / "phase1" / f"fixed_c1_f{i}_sec.parquet") for i in range(6)], ignore_index=True)
    t = evaluate(sec)
    t.to_csv(OUT / "phase1" / "dev_interaction.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
