"""v2 기준선 묶음 비교의 불확실성 (NOTES '평가 기준': 과제 B 는 이벤트 풀링 + 부트스트랩).

비교 (결과를 보기 전에 정함): QI 효과 G0+G1+G2 − G0+G1, 선물 효과 G0+G1+G3 − G0+G1,
                            선물이 있을 때 QI 효과 G0+G1+G2+G3 − G0+G1+G3. 모델 × h 마다.
과제 B (v2_b_f*_events.csv): 같은 재표본을 두 묶음에 쓰는 짝지은 부트스트랩으로 차이의 95% 구간
  - event: 검증일(fold)마다 이벤트 수를 유지한 채 이벤트를 복원 추출
  - day  : 검증일 6개를 통째로 복원 추출 (같은 날 이벤트끼리의 상관까지 반영, 더 보수적)
과제 A (v2_a_f*_folds.csv): fold 별 macro F1 만 있어 6 fold 차이의 평균·이긴 fold 수만 낸다.

사용: python bootstrap_ci.py  → analysis/v2_bootstrap_b.csv, analysis/v2_bootstrap_a.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from fv_analysis import OUT
from taskb import L2

COMPARISONS = [("QI", "G0+G1+G2", "G0+G1"), ("선물", "G0+G1+G3", "G0+G1"), ("선물+QI", "G0+G1+G2+G3", "G0+G1+G3")]
N_BOOT = 2000


def metric(e, name):
    if name == "label1_auc":
        return roc_auc_score(e.y1, e.score1) if e.y1.nunique() == 2 else np.nan
    return f1_score(e.y2, e.pred2, labels=L2, average="macro", zero_division=0)


def paired_bootstrap(a, b, name, unit, n_boot=N_BOOT, seed=0):
    """a, b: 같은 이벤트(같은 순서)의 두 묶음 예측. 반환: (점 추정 차이, 2.5%, 97.5%, 차이 > 0 비율)."""
    assert (a.fold.to_numpy() == b.fold.to_numpy()).all() and (a.time.to_numpy() == b.time.to_numpy()).all()
    rng = np.random.default_rng(seed)
    folds = a.fold.to_numpy()
    groups = {f: np.flatnonzero(folds == f) for f in np.unique(folds)}
    diffs = []
    for _ in range(n_boot):
        if unit == "event":
            idx = np.concatenate([rng.choice(g, len(g)) for g in groups.values()])
        else:
            keys = list(groups)
            idx = np.concatenate([groups[keys[k]] for k in rng.integers(len(keys), size=len(keys))])
        d = metric(a.iloc[idx], name) - metric(b.iloc[idx], name)
        if np.isfinite(d):
            diffs.append(d)
    diffs = np.array(diffs)
    return metric(a, name) - metric(b, name), *np.percentile(diffs, [2.5, 97.5]), float((diffs > 0).mean())


def task_b(events):
    rows = []
    for (h, model), e in events.groupby(["h", "model"]):
        by = {g: x.sort_values(["fold", "time"]).reset_index(drop=True) for g, x in e.groupby("group")}
        for label, new, base in COMPARISONS:
            for name in ("label1_auc", "label2_macro_f1"):
                for unit in ("event", "day"):
                    d, lo, hi, p = paired_bootstrap(by[new], by[base], name, unit)
                    rows.append({"h": h, "model": model, "비교": label, "new": new, "base": base, "metric": name,
                                 "unit": unit, "diff": d, "ci_lo": lo, "ci_hi": hi, "p_gt0": p, "n": len(by[new])})
    return pd.DataFrame(rows)


def task_a(folds):
    a = folds[(folds.task == "A") & (folds.metric == "macro_f1")].pivot_table(
        index=["h", "model", "fold"], columns="group", values="value")
    rows = []
    for (h, model), t in a.groupby(level=["h", "model"]):
        for label, new, base in COMPARISONS:
            d = t[new] - t[base]
            rows.append({"h": h, "model": model, "비교": label, "new": new, "base": base, "mean_diff": d.mean(),
                         "min": d.min(), "max": d.max(), "wins": int((d > 0).sum()), "folds": len(d)})
    return pd.DataFrame(rows)


def main():
    events = pd.concat([pd.read_csv(OUT / f"v2_b_f{i}_events.csv") for i in range(6)])
    folds = pd.concat([pd.read_csv(OUT / f"v2_a_f{i}_folds.csv") for i in range(6)])
    b, a = task_b(events), task_a(folds)
    b.to_csv(OUT / "v2_bootstrap_b.csv", index=False)
    a.to_csv(OUT / "v2_bootstrap_a.csv", index=False)
    pd.set_option("display.width", 220)
    print("[과제 B] 차이 (95% 구간), p_gt0 = 재표본 중 차이 > 0 비율")
    print(b.round(4).to_string(index=False))
    print("\n[과제 A] fold 별 macro F1 차이")
    print(a.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
