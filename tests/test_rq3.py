import numpy as np
import pandas as pd

from dataset import STOCKS
from features import build_day, select
from rq3 import info_groups, permute, stock_cols
from test_features import _fake_day


def test_info_groups_partition_frozen_features():
    df, dev = _fake_day()
    cols = list(select(build_day(df, dev), "G0+G1+G2").columns)
    g = info_groups(cols)
    assert sum(len(v) for v in g.values()) == len(cols)
    assert len(stock_cols(cols, STOCKS[0])) == 11


def test_permute_moves_rows_together_and_keeps_others():
    X = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) * 2, "c": np.arange(100.0)})
    P = permute(X, ["a", "b"], np.random.default_rng(0))
    assert (P.b == 2 * P.a).all() and (P.c == X.c).all() and not (P.a == X.a).all()
    assert sorted(P.a) == sorted(X.a)
