import numpy as np
import pandas as pd
import pytest

import dataset as D
import phase2_forecast as P2
from phase2_forecast import run_origin, scoped_origin, to_canonical, validate_prediction_frame


def _row(**kw):
    r = {"date": "20260911", "timestamp": pd.Timestamp("2026-09-11 09:05:00"), "origin": "20260911", "protocol": "dev",
         "model_kind": "lightgbm", "feature_set": "M10", "target": "delta_gap", "horizon": 10, "y_true": 0.2,
         "y_pred": 0.1, "z": 1.0, "row_id": "20260911T09:05:00"}
    return r | kw


def test_prediction_frame_requires_unique_rows_and_frozen_schema():
    frame = pd.DataFrame([_row()])
    validate_prediction_frame(frame)
    with pytest.raises(ValueError, match="duplicate"):
        validate_prediction_frame(pd.concat([frame, frame], ignore_index=True))
    with pytest.raises(ValueError, match="missing prediction columns"):
        validate_prediction_frame(frame.drop(columns="z"))


def test_feature_sets_must_share_the_same_sample():
    ok = pd.DataFrame([_row(feature_set="M00"), _row(feature_set="M10", y_pred=0.3)])
    validate_prediction_frame(ok)
    bad = pd.DataFrame([_row(feature_set="M00"), _row(feature_set="M10", row_id="20260911T09:05:01")])
    with pytest.raises(ValueError, match="same sample"):
        validate_prediction_frame(bad)


def test_scoped_origin_restores_globals_even_on_error():
    wf, load = D.WALK_FORWARD, D.load_days
    with pytest.raises(RuntimeError, match="boom"):
        with scoped_origin(["20260901"], "20260902", P2.development_check):
            assert D.WALK_FORWARD == [{"train": ["20260901"], "val": ["20260902"]}]
            assert D.load_days is not load
            raise RuntimeError("boom")
    assert D.WALK_FORWARD is wf and D.load_days is load and not P2._ACTIVE


def test_scoped_origin_is_not_reentrant():
    with scoped_origin(["20260901"], "20260902", P2.development_check):
        with pytest.raises(RuntimeError, match="re-entrant"):
            with scoped_origin(["20260901"], "20260903", P2.development_check):
                pass


def test_guarded_loader_checks_before_reading(monkeypatch):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    read = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: read.append(a) or pd.DataFrame())
    with scoped_origin(D.DEV[:2], D.DEV[2], P2.development_check):
        with pytest.raises(PermissionError):
            D.load_days([D.TEST[0]])
    assert read == []                                                    # 거부되면 파일을 열지 않음


def test_run_origin_rejects_leaky_split():
    with pytest.raises(AssertionError, match="leakage"):
        run_origin({}, {}, ["20260911"], "20260911", ["lgbm"], [10], 2, ["M10"])


def test_to_canonical_schema():
    sec = pd.DataFrame({"h": [10, 10], "time": pd.date_range("2026-09-11 09:05", periods=2, freq="s"),
                        "r_etf": [1.0, 2.0], "r_nav": [0.5, 0.5], "z": [0.1, -0.2], "fold": 0, "val_date": "20260911",
                        "pe|lgbm|M10": [0.1, 0.2], "pn|lgbm|M10": [0.0, 0.1], "pd|lgbm|M10": [0.1, 0.1]})
    out = to_canonical(sec, "dev", "20260911")
    validate_prediction_frame(out)
    assert set(out.target) == {"r_etf", "r_nav", "delta_gap"}
    np.testing.assert_allclose(out[out.target == "delta_gap"].y_true, [0.5, 1.5])


@pytest.mark.skipif(not (D.ROOT / "analysis/phase1/fixed_c1_f0_sec.parquet").exists(), reason="Phase 1 OOF 없음")
def test_adapter_reproduces_phase1_fold0_lightgbm_exactly():
    from fv_analysis import all_deviations
    from run_baselines import needed_columns
    from taskb import REF
    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns(), stage="development").items()}
    f = D.WALK_FORWARD[0]
    new = run_origin(raw, all_deviations(raw, REF), f["train"], f["val"][0], ["lgbm"], [10], 2, ["M10"])
    old = pd.read_parquet(D.ROOT / "analysis/phase1/fixed_c1_f0_sec.parquet")
    old = old[old.h == 10].reset_index(drop=True)
    assert (new.time.to_numpy() == old.time.to_numpy()).all()
    for p in ("pe", "pn", "pd"):
        assert (new[f"{p}|lgbm|M10"].to_numpy() == old[f"{p}|lgbm|M10"].to_numpy()).all()


def test_guarded_loader_records_attempt_and_decision_before_reading(monkeypatch):
    from phase2_access import ACCESS_LOG
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pd.DataFrame())
    ACCESS_LOG.clear()
    with scoped_origin(D.DEV[:2], D.DEV[2], P2.development_check):
        with pytest.raises(PermissionError):
            D.load_days([D.TEST[0]])
        D.load_days(D.DEV[:1])
    kinds = [(e.get("event"), e.get("allowed")) for e in ACCESS_LOG]
    assert kinds == [("attempt", None), (None, False), ("attempt", None), (None, True)]
    assert ACCESS_LOG[0]["targets"] == [f"{D.TEST[0]}.parquet"] and ACCESS_LOG[1]["role"] == "train"
    ACCESS_LOG.clear()
