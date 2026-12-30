"""공통 지표."""
import numpy as np


def hit_rate(pred, actual):
    """방향 적중률. 실제 값이 0 이거나 NaN 인 시점은 제외한다 (예측 0 은 오답)."""
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    k = np.isfinite(pred) & np.isfinite(actual) & (actual != 0)
    if not k.any():
        return float("nan")
    return float((np.sign(pred[k]) == np.sign(actual[k])).mean())


def class_weights(y):
    """논문 4.1: w_c = (C / √N_c) / Σ_i 1/√N_i. 합이 클래스 수 C 가 된다."""
    vals, counts = np.unique(np.asarray(y), return_counts=True)
    inv = 1 / np.sqrt(counts)
    w = len(vals) * inv / inv.sum()
    return dict(zip(vals.tolist(), w.tolist()))
