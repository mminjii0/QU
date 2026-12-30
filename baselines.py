"""기준선 모델: 선형(분류 = 로지스틱, 회귀 = Ridge) 과 LightGBM. 분류는 논문 4.1 클래스 가중치.

선형은 입력을 학습 데이터의 0.1%~99.9% 분위수로 자른 뒤 표준화한다 (2026-10-31: 9/11 구성종목 OFI 가중합이 학습 표준편차의
327배로 튀어 선형 예측이 폭주한 문제, NOTES '선형 기준선 입력 자르기'). LightGBM 은 나무 모델이라 자르지 않는다.
"""
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import class_weights

LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.5,
                   subsample=0.8, subsample_freq=1, min_child_samples=200, random_state=0, n_jobs=8, verbose=-1)

CLIP_Q = 0.001


class QuantileClipper(TransformerMixin, BaseEstimator):
    """학습 데이터 분위수 [q, 1 − q] 밖의 값을 경계값으로 자른다."""

    def __init__(self, q=CLIP_Q):
        self.q = q

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanquantile(np.asarray(X, float), [self.q, 1 - self.q], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def make_model(name, kind):
    if name == "linear":
        est = LogisticRegression(max_iter=2000) if kind == "clf" else Ridge(alpha=1.0)
        return make_pipeline(QuantileClipper(), StandardScaler(), est)     # 자르기·스케일러는 fold 학습 데이터로만 fit
    if name == "lgbm":
        return (LGBMClassifier if kind == "clf" else LGBMRegressor)(**LGBM_PARAMS)
    raise ValueError(f"unknown model {name}")


def fit(model, X, y, kind):
    if kind != "clf":
        return model.fit(X, y)
    w = class_weights(y)
    sw = np.array([w[v] for v in np.asarray(y).tolist()])
    if hasattr(model, "named_steps"):
        return model.fit(X, y, logisticregression__sample_weight=sw)
    return model.fit(X, y, sample_weight=sw)
