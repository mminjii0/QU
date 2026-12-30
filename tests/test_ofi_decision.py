import pandas as pd

from ofi_decision import decide


def _res(values):
    return pd.DataFrame({"fold": range(len(values)), "task": "A", "metric": "macro_f1", "value": values})


def test_decide_cont_needs_five_wins():
    paper = _res([0.40] * 6)
    assert decide(paper, _res([0.41, 0.41, 0.41, 0.41, 0.41, 0.39]))["choice"] == "cont"
    assert decide(paper, _res([0.41, 0.41, 0.41, 0.41, 0.39, 0.39]))["choice"] == "paper"
