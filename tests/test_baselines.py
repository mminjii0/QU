import numpy as np

from baselines import fit, make_model


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype("float32")
    y_clf = np.digitize(X[:, 0], [-0.5, 0.5])          # 0/1/2, 첫 feature 로 결정
    y_reg = 3 * X[:, 1] + rng.normal(0, 0.1, n)
    return X, y_clf, y_reg


def test_classifiers_learn_simple_rule():
    X, y, _ = _data()
    for name in ("linear", "lgbm"):
        m = fit(make_model(name, "clf"), X[:2000], y[:2000], "clf")
        assert (m.predict(X[2000:]) == y[2000:]).mean() > 0.85, name


def test_regressors_learn_simple_rule():
    X, _, y = _data()
    for name in ("linear", "lgbm"):
        m = fit(make_model(name, "reg"), X[:2000], y[:2000], "reg")
        assert np.corrcoef(m.predict(X[2000:]), y[2000:])[0, 1] > 0.95, name


def test_stack_rows_matches_concat_iloc():
    import pandas as pd
    from run_baselines import stack_rows
    X = {d: pd.DataFrame({"a": np.arange(n) + 100 * k}) for k, (d, n) in enumerate([("d1", 7), ("d2", 5), ("d3", 9)])}
    idx = np.array([0, 2, 6, 7, 11, 12, 20])
    expected = pd.concat([X[d] for d in ["d1", "d2", "d3"]]).iloc[idx]
    pd.testing.assert_frame_equal(stack_rows(X, ["d1", "d2", "d3"], idx), expected)


def test_linear_clips_inputs_outside_training_range():
    X, _, y = _data()
    m = fit(make_model("linear", "reg"), X[:2000], y[:2000], "reg")
    far = X[2000:2001].copy()
    far[0, 1] = 1e4                                     # 학습 범위 밖 (327σ 같은 값)
    edge = far.copy()
    edge[0, 1] = np.quantile(X[:2000, 1], 0.999)
    assert np.isclose(m.predict(far), m.predict(edge))
