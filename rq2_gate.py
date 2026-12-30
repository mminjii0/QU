"""RQ2 관문: 과제 B 에서 G0+G1+G2 가 G0+G1 보다 fold 6개 중 5개 이상 우위 (라벨① AUC, 라벨② macro F1 각각).

사용: python rq2_gate.py [out 이름, 기본 baselines]  → analysis/{out}_rq2_verdict.csv
"""
import sys

import pandas as pd

from fv_analysis import OUT

MIN_WINS = 5


def gate(res, model, h, min_wins=MIN_WINS):
    sub = res[(res.task == "B") & (res.model == model) & (res.h == h)]
    wins = {}
    for metric in ("label1_auc", "label2_macro_f1"):
        p = sub[sub.metric == metric].pivot(index="fold", columns="group", values="value")
        wins[metric] = int((p["G0+G1+G2"] > p["G0+G1"]).sum())   # NaN 비교는 우위 아님
    return {"wins_auc": wins["label1_auc"], "wins_f1": wins["label2_macro_f1"], "n_folds": int(len(p)),
            "pass": wins["label1_auc"] >= min_wins and wins["label2_macro_f1"] >= min_wins}


def main(out="baselines"):
    res = pd.read_csv(OUT / f"{out}_folds.csv")
    rows = [{"model": m, "h": h, **gate(res, m, h)}
            for m in sorted(res.model.unique()) for h in sorted(res[res.task == "B"].h.unique())]
    verdict = pd.DataFrame(rows)
    verdict.to_csv(OUT / f"{out}_rq2_verdict.csv", index=False)
    print(verdict.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
