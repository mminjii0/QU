import numpy as np
import pandas as pd

from dataset import STOCKS
from features import build_day, select


def _fake_day(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"etf_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
    cols |= {"etf_qi": rng.uniform(-1, 1, n), "etf_spread_bps": rng.uniform(1, 5, n),
             "etf_trade_imb": rng.normal(size=n), "etf_lp_share": rng.uniform(0, 1, n),
             "wsum_ofi_1": rng.normal(size=n), "wsum_qi": rng.normal(size=n),
             "micro_mid_bps": rng.normal(size=n)}
    for tk in STOCKS:
        cols |= {f"{tk}_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
        cols[f"{tk}_qi"] = rng.uniform(-1, 1, n)
        cols[f"{tk}_w"] = np.full(n, 1 / len(STOCKS))
        cols[f"{tk}_halted"] = np.zeros(n)
    idx = pd.date_range("2026-09-01 09:05", periods=n, freq="s")
    return pd.DataFrame(cols, index=idx), pd.Series(rng.normal(size=n), index=idx)


def test_no_lookahead():
    df, dev = _fake_day()
    x1 = build_day(df, dev)
    df2, dev2 = df.copy(), dev.copy()
    df2.iloc[100:] = 999.0
    dev2.iloc[100:] = 999.0
    x2 = build_day(df2, dev2)
    pd.testing.assert_frame_equal(x1.iloc[:100], x2.iloc[:100])


def test_groups_and_select():
    df, dev = _fake_day()
    x = build_day(df, dev)
    assert x.dtypes.eq("float32").all() and not x.isna().any().any()
    assert set(c.split("__")[0] for c in x.columns) == {"G0", "G1", "G2", "G4a", "G4b", "G4c"}
    g01 = select(x, "G0+G1")
    assert all(c.startswith(("G0__", "G1__")) for c in g01.columns)
    assert "G2__micro_mid_bps" in select(x, "G0+G1+G2").columns
    assert f"G1__{STOCKS[0]}_ofi_1_r30" in g01.columns


def test_select_rejects_unknown_group():
    import pytest
    df, dev = _fake_day()
    x = build_day(df, dev)
    with pytest.raises(ValueError):
        select(x, "G0+G9")


def test_build_day_rejects_misaligned_dev():
    import pytest
    df, dev = _fake_day()
    with pytest.raises(AssertionError):
        build_day(df, dev.set_axis(dev.index + pd.Timedelta(days=1)))


def _fake_fut(idx, seed=1):
    rng = np.random.default_rng(seed)
    cols = {f"k200f_ofi_{i}": rng.normal(size=len(idx)) for i in range(1, 6)}
    for tk in STOCKS[:3]:
        cols |= {f"{tk}F_ofi_{i}": rng.normal(size=len(idx)) for i in range(1, 6)}
    return pd.DataFrame(cols, index=idx)


def test_g3_futures_masked_and_no_lookahead():
    df, dev = _fake_day()
    for tk in STOCKS:
        df[f"{tk}_w"] = 0.0
    df[f"{STOCKS[0]}_w"] = 0.5                      # 첫 종목만 그날 PDF 에 있음
    fut = _fake_fut(df.index)
    x = build_day(df, dev, fut)
    assert (x[f"G3__{STOCKS[1]}F_ofi_1_r5"] == 0).all()          # PDF 밖 종목 선물은 0
    assert (x[f"G3__{STOCKS[0]}F_ofi_1_r5"] != 0).any()
    assert "G3__k200f_ofi_1_r30" in select(x, "G0+G3").columns
    fut2 = fut.copy(); fut2.iloc[100:] = 999.0
    pd.testing.assert_frame_equal(x.iloc[:100], build_day(df, dev, fut2).iloc[:100])


def test_common_qi_keeps_direction():
    from features import common_qi
    q1, q2 = pd.Series([0.5, -0.5, 0.5, 0.2]), pd.Series([0.3, -0.8, -0.3, 0.0])
    assert common_qi(q1, q2).tolist() == [0.3, -0.5, 0.0, 0.0]


def test_g4_renormalizes_over_valid_stocks():
    from features import group_g4
    df, dev = _fake_day(n=10)
    for tk in STOCKS:
        df[f"{tk}_qi"] = 0.5
    df.loc[:, f"{STOCKS[0]}_qi"] = np.nan                 # 결측 종목
    df.loc[:, f"{STOCKS[1]}_halted"] = 1                   # 거래정지 종목
    df.loc[:, f"{STOCKS[2]}_w"] = 0.0                      # PDF 밖
    df.loc[:, f"{STOCKS[2]}_qi"] = -1.0
    a, b, c = group_g4(df, dev)
    assert np.allclose(a.wqi_renorm, 0.5) and np.allclose(a.signed_breadth, 1) and np.allclose(a.agreement, 1)
    n = len(STOCKS)
    assert np.allclose(a.qi_coverage, (n - 3) / (n - 1))
    assert np.allclose(c.shift_ratio.abs().max(), min(5, c.shift_ratio.abs().max()))
