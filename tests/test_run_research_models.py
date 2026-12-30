import numpy as np
import pandas as pd
import pytest

from run_research_models import assemble_outputs, main

EXPECTED = {"time", "date", "fold", "h", "model", "feature_set", "target", "y", "pred", "candidate_id"}


def _sec(fold=0, n=50):
    rng = np.random.default_rng(fold)
    t = pd.DataFrame({"h": 10, "time": pd.date_range("2026-09-11 09:05", periods=n, freq="s"),
                      "r_etf": rng.normal(size=n), "r_nav": rng.normal(size=n), "z": rng.normal(size=n),
                      "fold": fold, "val_date": "20260911"})
    for s in ("M00", "M10"):
        pe, pn = rng.normal(size=n), rng.normal(size=n)
        t[f"pe|lgbm|{s}"], t[f"pn|lgbm|{s}"] = pe, pn
        t[f"pd|lgbm|{s}"] = pe - pn + 0.25
    return t


def test_oof_schema_and_targets():
    oof, cons = assemble_outputs([_sec(0), _sec(1)])
    assert EXPECTED <= set(oof.columns)
    assert set(oof.target) == {"delta_gap", "r_etf", "r_nav"}
    assert len(oof) == 2 * 50 * 2 * 3
    d = oof[oof.target == "delta_gap"]
    np.testing.assert_allclose(d.y, (oof[oof.target == "r_etf"].y.to_numpy() - oof[oof.target == "r_nav"].y.to_numpy()))


def test_consistency_error_is_direct_minus_decomposed():
    oof, cons = assemble_outputs([_sec(0)])
    assert set(cons.feature_set) == {"M00", "M10"}
    np.testing.assert_allclose(cons.mean_error, 0.25, atol=1e-12)
    np.testing.assert_allclose(cons.mean_abs_error, 0.25, atol=1e-12)


def test_runner_rejects_non_development_stage():
    with pytest.raises(SystemExit):
        main(["--stage", "september_evaluation"])
