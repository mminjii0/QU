import pandas as pd

from pooled_eval import GUESS, task_b_table


def _events():
    rows = []
    for model in ("lgbm", "linear"):
        for t in range(8):
            y1 = t % 2
            rows.append({"h": 10, "group": "G0", "model": model, "time": t, "y1": y1,
                         "y2": "안 닫힘" if t < 6 else "ETF 이동",
                         "score1": float(y1) if model == "lgbm" else -float(y1),
                         "pred2": "안 닫힘"})
    return pd.DataFrame(rows)


def test_pooled_scores_and_guess_rows():
    t = task_b_table(_events()).set_index(["model", "metric"]).value
    assert t[("lgbm", "label1_auc")] == 1.0          # 완벽한 순서
    assert t[("linear", "label1_auc")] == 0.0        # 정반대 순서
    assert t[(GUESS, "label1_auc")] == 0.5
    # 항상 "안 닫힘": 해당 클래스 F1 = 2*6/(6+8)=0.857, 나머지 3클래스 0 → macro = 0.857/4
    assert abs(t[(GUESS, "label2_macro_f1")] - (12 / 14) / 4) < 1e-9
    assert t[("lgbm", "label2_macro_f1")] == t[(GUESS, "label2_macro_f1")]
