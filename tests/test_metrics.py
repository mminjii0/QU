import math

from metrics import class_weights, hit_rate


def test_hit_rate_excludes_zero_actual_and_counts_zero_pred_as_miss():
    # 3번째는 실제 0 → 제외, 4번째는 예측 0 vs 실제 5 → 오답
    assert hit_rate([1, -1, 1, 0], [2, -3, 0, 5]) == 2 / 3


def test_hit_rate_ignores_nan_and_returns_nan_when_empty():
    assert hit_rate([1, float("nan")], [1, 1]) == 1.0
    assert math.isnan(hit_rate([1, 2], [0, 0]))


def test_class_weights_inverse_sqrt_sum_to_n_classes():
    w = class_weights([0] * 100 + [1] * 25)
    assert abs(w[0] - 2 / 3) < 1e-9
    assert abs(w[1] - 4 / 3) < 1e-9
    assert abs(sum(w.values()) - 2) < 1e-9
