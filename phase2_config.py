"""Phase 2 계약: 날짜, 시계, feature 묶음 이름, 모델 설정, 예측 schema, gate 상수 (docs/research/plans/2026-11-05-phase2-*.md).

동결된 Phase 1 인터페이스 (복사하지 않고 그대로 가져온다):
  baselines.LGBM_PARAMS                    고정 C1 LightGBM 파라미터 (research_models.FIXED_C1["lgbm"] 과 같음)
  research_features.FEATURE_SETS           M00/M10/M01/M11 블록 구성과 열 순서
  run_research_models.run_fold, TARGETS    Phase 1 초 단위 예측 경로 (pe|/pn|/pd| = r_etf/r_nav/delta_gap)
  taskb_sec.block_sums, metrics_from, paired, resample_weights
                                           과제 B′ 채점 (pooled within-day rank IC, 30분 블록·날짜 짝지은 부트스트랩)
  continuous_metrics.point_metrics         같은 IC 정의의 행 단위 계산
"""
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

from baselines import LGBM_PARAMS
from research_features import FEATURE_SETS as _PHASE1_FEATURE_SETS

FEATURE_SETS = tuple(_PHASE1_FEATURE_SETS)
PREDICTION_COLUMNS = (
    "date", "timestamp", "origin", "protocol", "model_kind",
    "feature_set", "target", "horizon", "y_true", "y_pred",
    "z", "row_id",
)


@dataclass(frozen=True)
class Phase2Config:
    dev_start: date = date(2026, 9, 1)
    dev_end: date = date(2026, 9, 18)
    test_start: date = date(2026, 9, 21)
    test_end: date = date(2026, 9, 30)
    horizons: tuple[int, ...] = (10, 30)
    primary_horizon: int = 10
    feature_sets: tuple[str, ...] = FEATURE_SETS
    targets: tuple[str, ...] = ("delta_gap", "r_etf", "r_nav")
    seed: int = 0
    n_jobs: int = 8
    stationary_block_seconds: int = 1800
    stationary_sensitivity_seconds: tuple[int, ...] = (600, 3600)
    allow_test_env: str = "QU_ALLOW_SEPTEMBER_EVAL"
    primary_protocol: MappingProxyType = MappingProxyType({"H1": "fixed", "H2-1": "expanding", "H2-2": "expanding"})


FROZEN_LGBM_PARAMS = MappingProxyType(dict(LGBM_PARAMS))


def assert_frozen_phase1_contract() -> None:
    expected = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "colsample_bytree": 0.5,
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 200,
        "random_state": 0,
        "n_jobs": 8,
        "verbose": -1,
    }
    if dict(LGBM_PARAMS) != expected:
        raise AssertionError(f"frozen C1 mismatch: {dict(LGBM_PARAMS)}")
