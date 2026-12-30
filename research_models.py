"""Phase 1 모델 정의: 학습 구간 분위수 자르기, 고정 C1 (주 분석), 사전 지정 12개 LightGBM 후보와 Ridge 후보 (탐색적 보조분석).

주 분석(확증 M10 − M00, 강건성 M11 − M01)은 FIXED_C1 만 쓴다. 이는 기존 과제 B′ 의 baselines.LGBM_PARAMS 와 선형 기준선
(자르기 → 표준화 → Ridge α = 1) 그대로다. 12개 후보 탐색은 feature 효과와 섞지 않고 별도 표로만 보고한다 (설계안 7.2절).
"""
from itertools import product

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import LGBM_PARAMS


class TrainQuantileClipper(TransformerMixin, BaseEstimator):
    """학습 데이터의 [lower, upper] 분위수 밖 값을 경계값으로 자른다 (경계는 fit 한 데이터로만 정함)."""

    def __init__(self, lower=0.001, upper=0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        self.lower_, self.upper_ = np.nanquantile(np.asarray(X, float), [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lower_, self.upper_)


FIXED_C1 = {"lgbm": dict(LGBM_PARAMS), "ridge": {"alpha": 1.0}}

COMPLEXITY = (
    {"num_leaves": 7, "min_child_samples": 2000, "reg_lambda": 10.0},
    {"num_leaves": 15, "min_child_samples": 1000, "reg_lambda": 1.0},
    {"num_leaves": 31, "min_child_samples": 500, "reg_lambda": 1.0},
)
LEARNING_RATES = (0.03, 0.05)
FEATURE_FRACTIONS = (0.8, 1.0)
COMMON = {"n_estimators": 2000, "subsample": 0.8, "subsample_freq": 1, "random_state": 0, "n_jobs": 8, "verbose": -1}
LGBM_CANDIDATES = tuple(
    {"candidate_id": f"lgbm_L{c['num_leaves']}_lr{lr}_ff{ff}"} | c | {"learning_rate": lr, "colsample_bytree": ff} | COMMON
    for c, lr, ff in product(COMPLEXITY, LEARNING_RATES, FEATURE_FRACTIONS))
RIDGE_CANDIDATES = tuple({"candidate_id": f"ridge_a{a:g}", "alpha": float(a)} for a in (0.01, 0.1, 1, 10, 100, 1000))


def make_regressor(name, params):
    p = {k: v for k, v in params.items() if k != "candidate_id"}
    if name == "lgbm":
        return LGBMRegressor(**p)
    if name == "ridge":
        return make_pipeline(TrainQuantileClipper(), StandardScaler(), Ridge(alpha=p["alpha"]))
    raise ValueError(f"unknown model {name}")
