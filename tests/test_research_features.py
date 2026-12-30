import numpy as np
import pandas as pd
import pytest

import features
from dataset import STOCKS
from research_features import FEATURE_SETS, build_day, select_blocks


def _fake_day(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"etf_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
    cols |= {"etf_qi": rng.uniform(-1, 1, n), "etf_spread_bps": rng.uniform(1, 5, n),
             "etf_trade_imb": rng.normal(size=n), "etf_lp_share": rng.uniform(0, 1, n),
             "wsum_ofi_1": rng.normal(size=n), "wsum_qi": rng.normal(size=n),
             "wsum_trade_imb": rng.normal(size=n), "micro_mid_bps": rng.normal(size=n)}
    for tk in STOCKS:
        cols |= {f"{tk}_ofi_{i}": rng.normal(size=n) for i in range(1, 6)}
        cols[f"{tk}_qi"] = rng.uniform(-1, 1, n)
        cols[f"{tk}_trade_imb"] = rng.normal(size=n)
        cols[f"{tk}_w"] = np.full(n, 1 / len(STOCKS))
        cols[f"{tk}_halted"] = np.zeros(n)
    idx = pd.date_range("2026-09-01 09:05", periods=n, freq="s")
    df = pd.DataFrame(cols, index=idx)
    df.iloc[5, 0] = np.nan                                  # fillna(0) 경로도 확인
    return df, pd.Series(rng.normal(size=n), index=idx)


def test_blocks_and_members():
    df, dev = _fake_day()
    x = build_day(df, dev)
    assert x.dtypes.eq("float32").all() and not x.isna().any().any()
    assert set(c.split("__")[0] for c in x.columns) == {"HIST", "ETF", "COFI", "CQI", "CTRADE"}
    assert "CQI__micro_mid_bps" in x
    assert f"COFI__{STOCKS[0]}_ofi_1_r30" in x
    assert f"CTRADE__{STOCKS[0]}_trade_imb_r30" in x
    assert "CTRADE__wsum_trade_imb_r5" in x
    assert not any("qi" in c or "micro" in c for c in select_blocks(x, FEATURE_SETS["M01"]).columns
                   if not c.startswith("ETF__"))


def test_no_lookahead():
    df, dev = _fake_day()
    x1 = build_day(df, dev)
    df2, dev2 = df.copy(), dev.copy()
    df2.iloc[100:] = 999.0
    dev2.iloc[100:] = 999.0
    x2 = build_day(df2, dev2)
    pd.testing.assert_frame_equal(x1.iloc[:100], x2.iloc[:100])


@pytest.mark.parametrize("name, legacy", [("M00", "G0+G1"), ("M10", "G0+G1+G2")])
def test_confirmatory_sets_equal_legacy_groups_in_order(name, legacy):
    """확증 비교 M10 − M00 은 기존 B′ 의 G0+G1+G2 − G0+G1 과 열 순서·값까지 같아야 한다 (LightGBM 열 샘플링이 순서에 의존)."""
    df, dev = _fake_day()
    new = select_blocks(build_day(df, dev), FEATURE_SETS[name])
    old = features.select(features.build_day(df, dev), legacy)
    np.testing.assert_array_equal(new.to_numpy(), old.to_numpy())
    assert [c.split("__", 1)[1] for c in new.columns] == [c.split("__", 1)[1] for c in old.columns]


def test_ctrade_sets_append_only_ctrade():
    df, dev = _fake_day()
    x = build_day(df, dev)
    for a, b in (("M01", "M00"), ("M11", "M10")):
        extra = [c for c in select_blocks(x, FEATURE_SETS[a]).columns if c not in select_blocks(x, FEATURE_SETS[b]).columns]
        assert extra and all(c.startswith("CTRADE__") for c in extra)


def test_unknown_block_rejected():
    df, dev = _fake_day()
    with pytest.raises(ValueError):
        select_blocks(build_day(df, dev), ["HIST", "FOO"])
