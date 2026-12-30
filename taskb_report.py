"""과제 B 풀링 채점표: 이벤트 집합(진입 문턱)별로 6 fold 검증일 이벤트 예측을 모아 라벨① AUC · 라벨② macro F1 을 계산하고,
QI 유무·선물 유무의 paired 차이에 이벤트 단위 부트스트랩 구간을 붙인다 (NOTES '평가 기준': 풀링 + 찍기 행, 판정 규칙 없음).

사용: python taskb_report.py [--run task_b_main]   → analysis/<run>_table.csv, <run>_paired.csv
주의: 같은 날 안의 이벤트는 서로 상관돼 이벤트 단위 부트스트랩 구간이 실제보다 좁을 수 있다 (날짜 클러스터가 6개뿐이라 날짜 단위는 쓰지 않음).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from event_labels import L2
from fv_analysis import OUT
from pooled_eval import task_b_table

PAIRS = (("G0+G1+G2", "G0+G1", "QI 추가"), ("G0+G1", "G0", "구성종목 OFI 추가"),
         ("G0+G3", "G0+G1", "선물 대 현물"), ("G0+G1+G2+G3", "G0+G1+G3", "QI 추가(선물 포함)"))
N_BOOT = 1000


def metrics(e):
    auc = roc_auc_score(e.y1, e.score1) if e.y1.nunique() == 2 else np.nan
    f1 = f1_score(e.y2, e.pred2, labels=L2, average="macro", zero_division=0)
    return auc, f1


def paired(ea, eb, rng):
    """같은 이벤트(time·fold)에서 두 묶음의 지표 차이와 부트스트랩 구간."""
    m = ea.merge(eb, on=["fold", "time"], suffixes=("_a", "_b"))
    ya1, yb1 = m.y1_a.to_numpy(), m.y1_b.to_numpy()
    assert (ya1 == yb1).all()
    d = {}
    base = {}
    for nm, fn in (("auc", lambda s: roc_auc_score(ya1[s], m.score1_a.to_numpy()[s]) - roc_auc_score(ya1[s], m.score1_b.to_numpy()[s])),
                   ("f1", lambda s: f1_score(m.y2_a.to_numpy()[s], m.pred2_a.to_numpy()[s], labels=L2, average="macro", zero_division=0)
                    - f1_score(m.y2_a.to_numpy()[s], m.pred2_b.to_numpy()[s], labels=L2, average="macro", zero_division=0))):
        allidx = np.arange(len(m))
        try:
            base[nm] = fn(allidx)
        except ValueError:
            d[nm] = (np.nan, np.nan, np.nan)
            continue
        bs = []
        for _ in range(N_BOOT):
            s = rng.integers(0, len(m), len(m))
            try:
                bs.append(fn(s))
            except ValueError:               # 표본에 한 클래스만 있으면 건너뜀
                pass
        d[nm] = (base[nm], *np.percentile(bs, [2.5, 97.5])) if len(bs) > 100 else (base[nm], np.nan, np.nan)
    return len(m), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="task_b_main")
    a = ap.parse_args()
    ev = pd.read_csv(OUT / f"{a.run}_events.csv")
    table = task_b_table(ev)
    table.to_csv(OUT / f"{a.run}_table.csv", index=False)
    pd.set_option("display.width", 220)
    for es in ["cost", "1.0", "1.5", "2.0"]:
        for metric in ("label1_auc", "label2_macro_f1"):
            t = table[(table.event_set.astype(str) == es) & (table.metric == metric)]
            if t.empty:
                continue
            n = t[t.model == "찍기"].drop_duplicates("h").set_index("h").n.to_dict()
            print(f"\n[이벤트 집합 {es}] {metric}  (이벤트 수 {n})")
            print(t.pivot_table(index=["model", "group"], columns="h", values="value").round(4).to_string())
    rng = np.random.default_rng(0)
    rows = []
    for es, e_es in ev.assign(event_set=ev.event_set.astype(str)).groupby("event_set"):
        for h, e_h in e_es.groupby("h"):
            for model, e_m in e_h.groupby("model"):
                for ga, gb, name in PAIRS:
                    ea, eb = e_m[e_m.group == ga], e_m[e_m.group == gb]
                    if ea.empty or eb.empty:
                        continue
                    n, d = paired(ea, eb, rng)
                    rows.append({"event_set": es, "h": h, "model": model, "비교": f"{name} ({ga} − {gb})", "n": n,
                                 "AUC 차이": d["auc"][0], "AUC 95%하": d["auc"][1], "AUC 95%상": d["auc"][2],
                                 "F1 차이": d["f1"][0], "F1 95%하": d["f1"][1], "F1 95%상": d["f1"][2]})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / f"{a.run}_paired.csv", index=False)
    print("\n[paired 차이, 풀링 이벤트 부트스트랩 95% 구간 (0 을 포함하면 구분 안 됨)]")
    for es in ["cost", "1.0", "1.5", "2.0"]:
        sub = P[(P.event_set == es) & (P.비교.str.startswith("QI 추가 (G0+G1+G2 − G0+G1)"))]
        print(f"\n이벤트 집합 {es} — QI 추가 (G0+G1+G2 − G0+G1)")
        print(sub[["h", "model", "n", "AUC 차이", "AUC 95%하", "AUC 95%상", "F1 차이", "F1 95%하", "F1 95%상"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
