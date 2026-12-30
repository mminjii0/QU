"""평가 표 (NOTES '평가 기준', 2026-10-30): 판정 규칙 없이 모델끼리 비교, 항상 "찍기" 행 포함.

과제 A: fold 별 검증일 macro F1 의 평균 (baselines_folds.csv) + 찍기 = 검증 라벨 최빈 클래스를 항상 예측
과제 B: 6 fold 검증일 이벤트 예측을 모아 한 번에 채점 (baselines_events.csv)
        라벨① AUC (찍기 = 0.5), 라벨② macro F1 (찍기 = 항상 "안 닫힘")

사용: python pooled_eval.py  → analysis/eval_table.csv (기준선 + 선물 실행 결과를 합쳐 한 표로)
      python pooled_eval.py --a v2_a_f0 ... --b v2_b_f0 ... --out v2_eval_table
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import dataset as D
from fv_analysis import OUT
from taskb import L2

GUESS = "찍기"


def task_a_table(folds, horizons=(10, 30)):
    a = folds[(folds.task == "A") & (folds.metric == "macro_f1")]
    t = a.groupby(["h", "model", "group"]).value.mean().reset_index()
    guess = []
    for h in horizons:
        f1s = []
        for f in D.WALK_FORWARD:
            y = pd.read_parquet(D.SRC / f"{f['val'][0]}.parquet", columns=[f"label_{h}"])[f"label_{h}"].dropna()
            mode = y.mode().iloc[0]
            f1s.append(f1_score(y, np.full(len(y), mode), average="macro"))
        guess.append({"h": h, "model": GUESS, "group": "-", "value": float(np.mean(f1s))})
    return pd.concat([pd.DataFrame(guess), t]).assign(task="A", metric="macro_f1")


def task_b_table(events):
    """event_set 열이 있으면 이벤트 집합(진입 문턱)별로 따로 채점한다 (없으면 기존과 같은 단일 집합)."""
    if "event_set" not in events.columns:
        events = events.assign(event_set="2.0")
    else:                                   # 예전 실행 결과(열 없음)는 기본 설정 2σ 로 간주
        events = events.assign(event_set=events.event_set.fillna("2.0").astype(str))
    rows = []
    for (es, h, model, group), e in events.groupby(["event_set", "h", "model", "group"]):
        rows += [{"event_set": es, "h": h, "model": model, "group": group, "metric": "label1_auc",
                  "value": roc_auc_score(e.y1, e.score1) if e.y1.nunique() == 2 else np.nan, "n": len(e)},
                 {"event_set": es, "h": h, "model": model, "group": group, "metric": "label2_macro_f1",
                  "value": f1_score(e.y2, e.pred2, labels=L2, average="macro", zero_division=0), "n": len(e)}]
    # 찍기 행: 이벤트 집합은 모델·묶음과 무관하므로 아무 조합 하나에서 정답만 사용
    for (es, h), e in events.groupby(["event_set", "h"]):
        one = e[(e.model == e.model.iloc[0]) & (e.group == e.group.iloc[0])]
        rows += [{"event_set": es, "h": h, "model": GUESS, "group": "-", "metric": "label1_auc", "value": 0.5, "n": len(one)},
                 {"event_set": es, "h": h, "model": GUESS, "group": "-", "metric": "label2_macro_f1",
                  "value": f1_score(one.y2, np.full(len(one), "안 닫힘"), labels=L2, average="macro",
                                    zero_division=0), "n": len(one)}]
    return pd.DataFrame(rows).assign(task="B")


def _load(names, suffix):
    """여러 실행 결과를 합친다. 같은 설정의 중복 묶음(예: 두 실행의 G0+G1)은 먼저 나온 것만 쓴다."""
    frames = [pd.read_csv(OUT / f"{n}_{suffix}.csv") for n in names if (OUT / f"{n}_{suffix}.csv").exists()]
    df = pd.concat(frames)
    key = (["fold", "h", "model", "group"] + (["event_set"] if "event_set" in df.columns else [])
           + (["task", "metric"] if suffix == "folds" else ["time"]))
    return df.drop_duplicates(key, keep="first")


def main(a_runs=("baselines", "baselines_fut_a"), b_runs=("baselines_b", "baselines_fut_b"), out="eval_table"):
    folds = _load(a_runs, "folds")
    events = _load(b_runs, "events")
    table = pd.concat([task_a_table(folds), task_b_table(events)])
    table.to_csv(OUT / f"{out}.csv", index=False)
    pd.set_option("display.width", 200)
    for (task, metric), t in table.groupby(["task", "metric"], sort=False):
        print(f"\n[과제 {task}] {metric}")
        idx = (["event_set"] if "event_set" in t.columns and t.event_set.notna().any() else []) + ["model", "group"]
        print(t.pivot_table(index=idx, columns="h", values="value").round(4).to_string())
    print("\n과제 B 이벤트 수(h별):", table[(table.task == "B") & (table.model == GUESS)]
          .drop_duplicates("h").set_index("h").n.to_dict())


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--a", nargs="+", default=["baselines", "baselines_fut_a"], help="과제 A 실행 이름들")
    p.add_argument("--b", nargs="+", default=["baselines_b", "baselines_fut_b"], help="과제 B 실행 이름들")
    p.add_argument("--out", default="eval_table")
    a = p.parse_args()
    main(a.a, a.b, a.out)
