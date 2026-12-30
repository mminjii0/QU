from baselines import LGBM_PARAMS
from phase2_config import Phase2Config, assert_frozen_phase1_contract


def test_phase2_contract_matches_frozen_c1():
    cfg = Phase2Config()
    assert cfg.horizons == (10, 30)
    assert cfg.primary_horizon == 10
    assert cfg.n_jobs == 8
    assert cfg.seed == 0
    assert cfg.stationary_block_seconds == 1800
    assert cfg.stationary_sensitivity_seconds == (600, 3600)
    assert cfg.feature_sets == ("M00", "M10", "M01", "M11")
    assert cfg.primary_protocol == {"H1": "fixed", "H2-1": "expanding", "H2-2": "expanding"}
    assert LGBM_PARAMS["n_estimators"] == 300
    assert_frozen_phase1_contract()
