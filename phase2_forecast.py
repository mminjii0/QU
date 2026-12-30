"""Phase 2 예측 adapter: 동결된 Phase 1 경로(run_research_models.run_fold)를 그대로 불러 원점(origin)별 예측을 만든다.

run_fold 는 fold 번호로 D.WALK_FORWARD 에서 학습·평가일을 꺼내고, 안에서 D.stock_scales → D.load_days 로 학습일을 다시 읽는다.
Phase 1 파일을 고치지 않고 원점을 넘기기 위해, scoped_origin 이 run_fold 를 부르는 동안에만
  D.WALK_FORWARD = [{"train": 학습일, "val": [평가일]}]
  D.load_days    = 접근 검사(check)를 먼저 거친 뒤 같은 parquet 를 읽는 loader
로 바꾸고 finally 에서 원래 객체로 되돌린다. 모델링 로직(feature·clipping·stride·파라미터)은 복사하지 않는다.
전역값을 잠시 바꾸므로 한 프로세스에서 한 번에 한 원점만 실행한다 (원점마다 별도 프로세스).

canonical 예측 schema 는 phase2_config.PREDICTION_COLUMNS.
"""
from contextlib import contextmanager

import numpy as np
import pandas as pd

import dataset as D
import run_research_models as RRM
from fv_analysis import all_deviations
from phase2_access import assert_access, record_attempt
from phase2_config import PREDICTION_COLUMNS
from taskb import REF

MODEL_KIND = {"lgbm": "lightgbm", "ridge": "ridge"}
_ACTIVE = False


def development_check(dates):
    """개발 단계 학습일 읽기 판정 (허용·거부 모두 기록)."""
    assert_access("development", dates, "train")


@contextmanager
def scoped_origin(train_dates, score_date, check):
    """run_fold 한 번 동안만 D.WALK_FORWARD·D.load_days 를 원점용으로 바꾼다."""
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError("scoped_origin is not re-entrant: run one origin per process")
    saved_wf, saved_load = D.WALK_FORWARD, D.load_days

    def guarded_load_days(dates, columns=None, stage="development"):
        dates = list(dates)
        record_attempt(source="processed", targets=[f"{d}.parquet" for d in dates], dates=dates)  # 판정 전에 시도 기록
        check(dates)                                                     # 파일을 열기 전에 검사·기록
        return {d: pd.read_parquet(D.SRC / f"{d}.parquet", columns=columns) for d in dates}

    _ACTIVE = True
    D.WALK_FORWARD = [{"train": list(train_dates), "val": [score_date]}]
    D.load_days = guarded_load_days
    try:
        yield
    finally:
        D.WALK_FORWARD, D.load_days = saved_wf, saved_load
        _ACTIVE = False


def run_origin(raw, devs, train_dates, score_date, models, horizons, stride, sets, check=development_check):
    """원점 하나: train_dates 로 학습하고 score_date 의 모든 초를 채점한 Phase 1 형식 초 단위 예측."""
    if max(train_dates) >= score_date:
        raise AssertionError("forecast-origin leakage")
    with scoped_origin(train_dates, score_date, check):
        return RRM.run_fold(0, raw, devs, models, horizons, stride, sets)


def to_canonical(sec, protocol, origin):
    """Phase 1 형식 (pe|/pn|/pd| 열) → canonical 긴 표."""
    t = pd.to_datetime(sec.time)
    date = t.dt.strftime("%Y%m%d").to_numpy()
    base = pd.DataFrame({"date": date, "timestamp": t.to_numpy(), "origin": origin, "protocol": protocol,
                         "horizon": sec.h.to_numpy(), "z": sec.z.to_numpy(float),
                         "row_id": (pd.Series(date) + "T" + t.dt.strftime("%H:%M:%S").to_numpy()).to_numpy()})
    y = {"r_etf": sec.r_etf.to_numpy(float), "r_nav": sec.r_nav.to_numpy(float),
         "delta_gap": (sec.r_etf - sec.r_nav).to_numpy(float)}
    parts = []
    for col in [c for c in sec.columns if c.startswith(("pe|", "pn|", "pd|"))]:
        p, model, fs = col.split("|")
        target = RRM.TARGETS[p]
        parts.append(base.assign(model_kind=MODEL_KIND[model], feature_set=fs, target=target, y_true=y[target],
                                 y_pred=sec[col].to_numpy(float)))
    return pd.concat(parts, ignore_index=True)[list(PREDICTION_COLUMNS)]


def validate_prediction_frame(frame: pd.DataFrame) -> None:
    missing = set(PREDICTION_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"missing prediction columns: {sorted(missing)}")
    key = ["row_id", "protocol", "model_kind", "feature_set", "target", "horizon"]
    if frame.duplicated(key).any():
        raise ValueError("duplicate prediction rows")
    if frame[["y_true", "y_pred", "z"]].isna().any().any():
        raise ValueError("missing prediction values")
    # feature set 사이 같은 표본: 같은 protocol·model·target·horizon 안에서 행 집합과 실제값이 같아야 한다
    for k, g in frame.groupby(["protocol", "model_kind", "target", "horizon"]):
        ref = None
        for fs, s in g.groupby("feature_set"):
            cur = s.sort_values("row_id")[["row_id", "y_true", "z"]].reset_index(drop=True)
            if ref is not None and not cur.equals(ref):
                raise ValueError(f"feature sets do not share the same sample: {k}")
            ref = cur


def fit_predict_origin(*, daily_frames: dict, split, feature_set: str, target: str, horizon: int, model_kind: str,
                       stride: int = 2, check=development_check):
    """Fit on split.train_dates and score every eligible second of split.score_date.

    괴리는 전날 평균을 쓰므로 daily_frames 에 9/1부터 이어지는 날짜를 모두 넘겨야 Phase 1과 같은 값이 나온다.
    """
    fmt = lambda d: d.strftime("%Y%m%d") if hasattr(d, "strftime") else str(d)
    train, score = [fmt(d) for d in split.train_dates], fmt(split.score_date)
    assert max(train) < score
    assert stride == 2
    assert feature_set in {"M00", "M10", "M01", "M11"}
    assert target in {"delta_gap", "r_etf", "r_nav"}
    assert horizon in {10, 30}
    assert model_kind in {"lightgbm", "ridge"}
    model = {v: k for k, v in MODEL_KIND.items()}[model_kind]
    raw = dict(sorted(daily_frames.items()))
    devs = all_deviations(raw, REF)
    sec = run_origin(raw, devs, train, score, [model], [horizon], stride, [feature_set], check)
    out = to_canonical(sec, split.protocol, score)
    out = out[out.target == target].reset_index(drop=True)
    validate_prediction_frame(out)
    return out
