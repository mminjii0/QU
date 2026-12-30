import pandas as pd

from rq2_gate import gate


def test_gate_requires_both_metrics():
    rows = []
    for fold in range(6):
        for metric, (base, qi) in {"label1_auc": (0.60, 0.62), "label2_macro_f1": (0.30, 0.29 if fold < 2 else 0.31)}.items():
            rows += [{"task": "B", "model": "lgbm", "h": 30, "fold": fold, "metric": metric, "group": "G0+G1", "value": base},
                     {"task": "B", "model": "lgbm", "h": 30, "fold": fold, "metric": metric, "group": "G0+G1+G2", "value": qi}]
    res = gate(pd.DataFrame(rows), "lgbm", 30)
    assert res == {"wins_auc": 6, "wins_f1": 4, "n_folds": 6, "pass": False}
