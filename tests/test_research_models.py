import numpy as np

import baselines
from research_models import FIXED_C1, LGBM_CANDIDATES, TrainQuantileClipper, make_regressor


def test_clipper_uses_training_quantiles_only():
    train = np.arange(1000.0).reshape(-1, 1)
    clip = TrainQuantileClipper().fit(train)
    transformed = clip.transform([[1e9]])
    assert transformed[0, 0] == clip.upper_[0]
    assert clip.upper_[0] < 1000


def test_lgbm_grid_is_fixed_at_twelve_candidates():
    assert len(LGBM_CANDIDATES) == 12
    assert {p["num_leaves"] for p in LGBM_CANDIDATES} == {7, 15, 31}
    assert len({p["candidate_id"] for p in LGBM_CANDIDATES}) == 12


def test_factories_create_regressors():
    assert hasattr(make_regressor("ridge", {"alpha": 1.0}), "fit")
    assert hasattr(make_regressor("lgbm", LGBM_CANDIDATES[0]), "fit")


def test_fixed_c1_reproduces_legacy_models():
    """주 분석(고정 C1)은 기존 B′ 의 make_model 과 같은 예측을 내야 한다."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6)); X[0, 0] = 1e6
    y = X[:, 1] - 0.5 * X[:, 2] + rng.normal(size=3000)
    for new, old in ((make_regressor("lgbm", FIXED_C1["lgbm"]), baselines.make_model("lgbm", "reg")),
                     (make_regressor("ridge", FIXED_C1["ridge"]), baselines.make_model("linear", "reg"))):
        np.testing.assert_array_equal(new.fit(X, y).predict(X), old.fit(X, y).predict(X))
    assert FIXED_C1["lgbm"] == baselines.LGBM_PARAMS
