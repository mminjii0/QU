"""phase2_pipeline·결과 내용 검증기 (합성 입력만, 평가 파일 없음)."""
import json

import numpy as np
import pandas as pd
import pytest

import dataset as D
import phase2_access as PA
import phase2_pipeline as PP
import run_research_models as RRM
import verify_phase2 as V
from phase2_scientific_eval import build_scientific_tables
from test_phase2_scientific_eval import make_complete_panel


@pytest.fixture(autouse=True)
def fresh_log():
    PA.ACCESS_LOG.clear()
    yield
    PA.ACCESS_LOG.clear()


# ---------------------------------------------------------------- 원점

def test_dev_origins_match_phase1_folds_and_fixed_trains_once():
    jobs = PP.origin_jobs("dev")
    exp = [j for j in jobs if j.protocol == "expanding"]
    assert [j.score_dates for j in exp] == [(f["val"][0],) for f in D.WALK_FORWARD]
    assert [list(j.train_dates) for j in exp] == [f["train"] for f in D.WALK_FORWARD]
    (fixed,) = [j for j in jobs if j.protocol == "fixed"]
    assert fixed.train_dates == tuple(D.DEV[:8]) and fixed.score_dates == tuple(D.DEV[8:])
    assert not set().union(*[set(j.train_dates) | set(j.score_dates) for j in jobs]) & set(D.TEST)


def test_test_origins_use_prior_dates_only():
    jobs = PP.origin_jobs("test")
    (fixed,) = [j for j in jobs if j.protocol == "fixed"]
    assert fixed.train_dates == tuple(D.DEV) and fixed.score_dates == tuple(D.TEST)
    for j in jobs:
        if j.protocol == "expanding":
            d = j.score_dates[0]
            assert j.train_dates == tuple(x for x in (*D.DEV, *D.TEST) if x < d) and j.origin == d


def test_read_processed_records_and_checks_before_reading(monkeypatch):
    read = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: read.append(a) or pd.DataFrame({"x": [1.0]}))
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    job = [j for j in PP.origin_jobs("test") if j.protocol == "expanding"][1]
    with pytest.raises(PermissionError):
        PP.read_processed(job.score_dates, check=PP.check_for(job, "score"), role="score")
    assert read == [] and PA.ACCESS_LOG[0]["event"] == "attempt" and PA.ACCESS_LOG[1]["allowed"] is False
    dev = PP.origin_jobs("dev")[0]
    out = PP.read_processed(dev.train_dates[:1], check=PP.check_for(dev, "train"), role="train")
    assert list(out) == [D.DEV[0]] and out[D.DEV[0]].x.dtype == np.float32


def test_prequential_score_check_rejects_other_dates(monkeypatch):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    job = [j for j in PP.origin_jobs("test") if j.protocol == "expanding"][1]
    PP.check_for(job, "score")([job.score_dates[0]])
    PP.check_for(job, "train")(list(job.train_dates))
    for bad, role in (([D.TEST[2]], "score"), ([job.score_dates[0]], "train"), ([D.TEST[3]], "train")):
        with pytest.raises(PermissionError):
            PP.check_for(job, role)(bad)


# ---------------------------------------------------------------- fit 기록·재사용

class _Est:
    fits = 0

    def __init__(self, k=1.0):
        self.k = k

    def get_params(self, deep=True):
        return {"k": self.k}

    def fit(self, X, y):
        _Est.fits += 1
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def test_recorded_fits_reuse_identical_training_data_only(monkeypatch):
    monkeypatch.setattr(RRM, "make_regressor", lambda name, params: _Est(params["k"]))
    original = RRM.make_regressor
    _Est.fits = 0
    log = []
    X, y = np.arange(6.0).reshape(3, 2), np.array([1.0, 2.0, 3.0])
    with PP.recorded_fits(log, reuse=True):
        a = RRM.make_regressor("lgbm", {"k": 1}).fit(X, y).predict(X)
        b = RRM.make_regressor("lgbm", {"k": 1}).fit(X, y).predict(X[:2])
        RRM.make_regressor("lgbm", {"k": 1}).fit(X, y + 1)
        RRM.make_regressor("lgbm", {"k": 2}).fit(X, y)
        with pytest.raises(RuntimeError, match="re-entrant"):
            with PP.recorded_fits([], reuse=False):
                pass
    assert RRM.make_regressor is original
    assert _Est.fits == 3 and [f["reused"] for f in log] == [False, True, False, False]
    assert a[0] == b[0] == 2.0 and log[0]["code_params"] == {"k": 1} and log[0]["get_params"] == {"k": 1}
    _Est.fits = 0
    with PP.recorded_fits(log, reuse=False):                             # expanding: 재사용 없음
        RRM.make_regressor("lgbm", {"k": 1}).fit(X, y)
        RRM.make_regressor("lgbm", {"k": 1}).fit(X, y)
    assert _Est.fits == 2


# ---------------------------------------------------------------- 과학 평가표 병렬 = 순차

@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    pred = make_complete_panel()
    path = tmp_path_factory.mktemp("p") / "predictions.parquet"
    pred.to_parquet(path, index=False)
    return pred, path


@pytest.fixture(scope="module")
def serial_tables(panel):
    return build_scientific_tables(panel[0], n_boot=40)


def _sorted(df):
    return df.sort_values(list(df.columns), kind="stable", na_position="last").reset_index(drop=True)


@pytest.mark.parametrize("workers", [0, 1, 2, 3])
def test_parallel_scientific_tables_equal_serial_for_any_worker_count(panel, serial_tables, workers, tmp_path):
    """bootstrap 병렬화는 계산 순서만 바꾼다: worker 수와 무관하게 순차 결과와 정확히 같다 (정렬 전·후 모두)."""
    pred, path = panel
    par = PP.scientific_tables(pred, path, out_dir=tmp_path / "sci", workers=workers, n_boot=40)
    for name in ("primary", "path", "classification", "daily"):
        a, b = getattr(par, name), getattr(serial_tables, name)
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
        pd.testing.assert_frame_equal(_sorted(a), _sorted(b), check_dtype=False, check_exact=True)
    keys = [V._key(r) for _, r in par.primary.iterrows()]
    assert len(keys) == len(set(keys))                                        # 행 중복 없음
    assert set(keys) == {V._key(r) for _, r in serial_tables.primary.iterrows()}   # 행 누락 없음
    n_jobs = len(PP.scientific_jobs(pred))
    assert len(list((tmp_path / "sci" / "parts").glob("*.pkl"))) == n_jobs
    assert not list((tmp_path / "sci" / "parts").glob(".*.tmp"))
    log = [json.loads(l) for l in (tmp_path / "sci" / "jobs.jsonl").read_text().splitlines()]
    done = [r for r in log if r["event"] == "done"]
    assert sorted(r["index"] for r in done) == list(range(n_jobs))
    for r in done:
        assert {"job", "pid", "seed", "started_kst", "finished_kst", "seconds", "peak_rss_bytes",
                "n_boot_requested_max", "n_boot_valid_min", "n_boot_dropped_max"} <= set(r)
        assert r["seed"] == 0 and r["n_boot"] == 40


def test_bootstrap_worker_threads_limited_to_one(tmp_path):
    jobs = [PP.BootJob(f"t{i}", _thread_probe, (), 0, 1) for i in range(2)]
    for r in PP.run_bootstrap_jobs(jobs, tmp_path / "b", workers=2):
        assert r["env"] == {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        assert r["max_threads"] == 1


def test_bootstrap_workers_capped_by_cpu_memory_and_jobs():
    gib = 2 ** 30
    assert PP.bootstrap_workers(100, cpus=56, mem_available=1000 * gib)[0] == 34
    assert PP.bootstrap_workers(100, cpus=8, mem_available=1000 * gib)[0] == 8
    assert PP.BOOT_WORKER_PEAK_GIB == 7.0
    assert PP.bootstrap_workers(100, cpus=56, mem_available=50 * gib)[0] == int(50 * 0.8 // 7)
    assert PP.bootstrap_workers(3, cpus=56, mem_available=1000 * gib)[0] == 3
    with pytest.raises(RuntimeError, match="no safe worker count"):
        PP.bootstrap_workers(10, cpus=56, mem_available=1 * gib)


@pytest.mark.parametrize("workers", [0, 2])
def test_failed_bootstrap_job_fails_whole_run_without_tables(tmp_path, workers):
    jobs = [PP.BootJob("ok0", _ok_job, (0,), 0, 1), PP.BootJob("bad", _bad_job, (), 0, 1),
            PP.BootJob("ok2", _ok_job, (2,), 0, 1)]
    with pytest.raises((RuntimeError, ValueError)):
        PP.run_bootstrap_jobs(jobs, tmp_path / "b", workers=workers)
    assert not (tmp_path / "b" / "parts" / "001-bad.pkl").exists()
    log = [json.loads(l) for l in (tmp_path / "b" / "jobs.jsonl").read_text().splitlines()]
    assert any(r["event"] == "failed" and r["job"] == "bad" for r in log)


def test_missing_or_extra_part_refuses_to_merge(tmp_path):
    jobs = [PP.BootJob(f"j{i}", _ok_job, (i,), 0, 1) for i in range(3)]
    assert [r["primary"].x.iloc[0] for r in PP.run_bootstrap_jobs(jobs, tmp_path / "b", workers=0)] == [0, 1, 2]
    (tmp_path / "b" / "parts" / "001-j1.pkl").unlink()
    with pytest.raises(RuntimeError, match="missing=.*001-j1"):
        PP.collect_bootstrap_parts(jobs, tmp_path / "b")
    with pytest.raises(FileExistsError):                                      # 같은 출력 폴더 재사용 거부
        PP.run_bootstrap_jobs(jobs, tmp_path / "b", workers=0)


def test_pipeline_writes_no_tables_when_bootstrap_fails(tmp_path, monkeypatch):
    pred = make_complete_panel()
    monkeypatch.setattr(PP, "forecast", lambda *a, **k: (pred, []))
    def boom(*a, **k):
        raise RuntimeError("bootstrap job failed: x")
    monkeypatch.setattr(PP, "scientific_tables", boom)
    with pytest.raises(RuntimeError, match="bootstrap job failed"):
        PP.run_pipeline("dev", "r", tmp_path / "run", tmp_path / "log", breakpoints=[], commit="c", workers=0)
    assert not (tmp_path / "run" / "tables").exists()


def test_parallel_qi_intervals_equal_serial(tmp_path):
    from test_phase2_trade_eval import qi_grid, trade_panel
    from phase2_trade_eval import fit_signal_breakpoints, qi_decile_spread_interval
    pan = trade_panel()
    bp = fit_signal_breakpoints(trade_panel(seed=4).rename(columns={"signal_time": "timestamp"}))
    grid = qi_grid(pan)
    serial = pd.concat([qi_decile_spread_interval(pan, bp, grid, mean_block=b, n_boot=30, seed=0)
                        for b in PP.QI_BLOCKS], ignore_index=True)
    for w in (0, 3):
        par = PP.qi_intervals(pan, bp, grid, out_dir=tmp_path / f"qi{w}", workers=w, n_boot=30)
        pd.testing.assert_frame_equal(par, serial, check_exact=True)


def _ok_job(i):
    return {"primary": pd.DataFrame({"x": [i], "n_boot_requested": [1], "n_boot_valid": [1], "n_boot_dropped": [0]})}


def _bad_job():
    raise ValueError("boom")


def _thread_probe():
    import os
    from threadpoolctl import threadpool_info
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return {"env": env, "max_threads": max([i["num_threads"] for i in threadpool_info()] or [1])}


# ---------------------------------------------------------------- breakpoint 동결

def _oof():
    rows = []
    rng = np.random.default_rng(0)
    for model in ("lgbm", "ridge"):
        for fs in ("M00", "M10", "M01", "M11"):
            for h in (10, 30):
                t = pd.date_range("2026-09-11 09:05", periods=50, freq="s")
                for target in ("r_etf", "r_nav", "delta_gap"):
                    rows.append(pd.DataFrame({"time": t, "fold": 0, "h": h, "date": "20260911", "model": model,
                                              "feature_set": fs, "target": target, "y": rng.normal(size=50),
                                              "pred": rng.normal(size=50), "candidate_id": "fixed_c1"}))
    return pd.concat(rows, ignore_index=True)


def test_breakpoints_frozen_with_metadata_and_hash(tmp_path, monkeypatch):
    src = tmp_path / "analysis" / "phase1"
    src.mkdir(parents=True)
    oof = _oof()
    oof.to_parquet(tmp_path / PP.PHASE1_OOF, index=False)
    payload = PP.build_breakpoints(oof, commit="abc", root=tmp_path)
    recs = payload["breakpoints"]
    assert {(r["feature_set"], r["horizon"], r["signal_name"]) for r in recs} == {
        (fs, h, s) for fs in ("M00", "M10") for h in (10, 30) for s in ("r_etf_hat", "hybrid_nav_plus_direct_delta")}
    assert recs == sorted(recs, key=lambda r: (r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"],
                                               r["breakpoint_type"], r["quantile"]))
    meta = payload["metadata"]
    assert meta["searchsorted_side"] == "right" and meta["generating_commit"] == "abc" and len(meta["quantiles"]) == 9
    path = tmp_path / "bp.json"
    sha = PP.write_frozen_breakpoints(payload, path)
    assert PP.load_frozen_breakpoints(path, sha) == recs
    path.write_text(path.read_text().replace('"right"', '"left"'))
    with pytest.raises(RuntimeError, match="freeze manifest hash"):
        PP.load_frozen_breakpoints(path, sha)


# ---------------------------------------------------------------- 결과 내용 검증

@pytest.fixture(scope="module")
def primary(panel):
    pred, _ = panel
    return build_scientific_tables(pred, n_boot=40).primary


def _roundtrip(t, tmp_path):
    t.to_csv(tmp_path / "p.csv", index=False)
    return pd.read_csv(tmp_path / "p.csv", dtype={"date": str})


def test_primary_validator_accepts_complete_table(primary, tmp_path):
    assert V.check_primary(_roundtrip(primary, tmp_path), ["20260921", "20260922"]) == []


def test_primary_validator_rejects_missing_rows_and_role_or_gate_errors(primary, tmp_path):
    dates = ["20260921", "20260922"]
    t = _roundtrip(primary, tmp_path)
    neg = t[t.estimate < 0].index[0]                                    # 음의 효과 행을 빼면 누락으로 잡힌다
    assert any("missing row" in e for e in V.check_primary(t.drop(index=neg), dates))
    bad = t.copy()
    bad.loc[bad.analysis_role == "robustness", "analysis_role"] = "confirmatory"
    assert any("confirmatory role" in e for e in V.check_primary(bad, dates))
    bad = t.copy()
    i = bad.index[bad.variation_tags == "primary_confirmatory_legacy"][0]
    bad.loc[i, "decision_pass"] = (not bool(bad.loc[i, "decision_pass"]))
    assert any("decision_pass" in e for e in V.check_primary(bad, dates))
    bad = t.copy()
    bad.loc[bad.hypothesis == "H1", "gate_passed"] = True
    assert any("gate_passed" in e for e in V.check_primary(bad, dates))
    bad = t.copy()
    j = bad.index[(bad.hypothesis == "H1") & (bad.region == "abs_z_ge_2")][0]
    bad.loc[j, "estimable"] = False                                     # 사유 없이 not estimable
    assert any("not-estimable" in e for e in V.check_primary(bad, dates))
    bad.loc[j, ["estimate", "lower", "upper"]] = np.nan
    bad["not_estimable_reason"] = bad["not_estimable_reason"].astype(object)
    bad.loc[j, "not_estimable_reason"] = "no_rows"
    assert not any("not-estimable" in e for e in V.check_primary(bad, dates))
    bad = t.copy()
    bad.loc[bad.index[0], "analysis_role"] = "primary"
    assert any("analysis_role outside" in e for e in V.check_primary(bad, dates))


def test_spread_validator_requires_every_series_and_exclusion_count():
    import phase2_trade_eval as TE
    from itertools import product
    series = list(product(V.PROTOCOLS, V.MODEL_KINDS, V.HORIZONS, (TE.PRIMARY_SIGNAL, TE.HYBRID_SIGNAL),
                          TE.SIGNAL_SETS))
    rows = []
    for p, m, h, s, fs in series:
        tags = TE.role_tags(p, m, h, s)
        base = {"protocol": p, "model_kind": m, "horizon": h, "signal_name": s, "feature_set": fs, **tags}
        for w in TE.WEIGHTS:
            rows += [base | {"table": "decile", "weight": w, "decile": d} for d in range(1, 11)]
            rows += [base | {"table": "coverage", "weight": w} for _ in range(36)]
        rows.append(base | {"table": "signal_exclusions", "reason": "eligible", "n": 1})
    tags = TE.role_tags(*TE.PRIMARY_CELL.values())
    rows += [dict(TE.PRIMARY_CELL) | tags | {"table": "qi_interval", "feature_set": "M10", "mean_block_seconds": b}
             for b in (600, 1800, 3600)]
    dates = ["20260921"]
    rows += [{"table": "quote_exclusions", "date": "20260921", "horizon": h, "reason": "eligible", "n": 3}
             for h in ("10", "30")]
    t = pd.DataFrame(rows)
    for c in ("decision_pass", "gate_hypothesis", "gate_passed"):
        t[c] = pd.NA
    t.loc[t.table.isin(["quote_exclusions", "signal_exclusions"]), "confirmatory_eligible"] = pd.NA
    assert V.check_spread(t, dates) == []
    assert any("quote exclusion" in e for e in V.check_spread(t, ["20260921", "20260922"]))
    drop = t.index[(t.table == "decile") & (t.signal_name == TE.HYBRID_SIGNAL)][:10]
    assert any("decile" in e for e in V.check_spread(t.drop(index=drop), dates))
    bad = t.copy()
    bad.loc[bad.table == "decile", "confirmatory_eligible"] = True
    assert any("must not be confirmatory" in e for e in V.check_spread(bad, dates))


def test_verify_results_requires_run_manifest(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (tmp_path / "TEST_OPENED.json").write_text("{}")
    art = tmp_path / "art"
    art.mkdir()
    for t in V.RESULT_TABLES:
        (art / t).write_text("x")
    errs = V.verify_results("r", phase2_dir=tmp_path, artifacts=art)
    assert "run-manifest.json missing" in errs


# ---------------------------------------------------------------- 보완: 0행 민감도 작업 제거·실패 기록·dev-results

def test_sensitivity_jobs_only_for_target_cells_and_removed_jobs_are_empty(panel, tmp_path):
    """제거한 민감도 작업은 0행이다 → 제거 전후 최종 결과표가 같다 (순차 전체 = 병렬 축소, 위 동등성 테스트)."""
    from phase2_config import Phase2Config
    import phase2_scientific_eval as SE
    pred, path = panel
    cells = list(SE._cells(pred))
    kept = [c for k, c, e in PP.scientific_jobs(pred) if k == "h2" and e[1]]
    removed = [c for c in cells if not PP.has_primary_cell(*c)]
    assert removed and set(kept) == {c for c in cells if PP.has_primary_cell(*c)}
    assert len(kept) == len(Phase2Config().stationary_sensitivity_seconds) * (len(cells) - len(removed))
    for c in removed:
        for b in Phase2Config().stationary_sensitivity_seconds:
            assert len(PP.run_scientific_job("h2", c, (b, True), path, 0, 40)["primary"]) == 0


def test_full_job_list_equals_reduced_job_list_after_sort(panel, tmp_path, monkeypatch):
    pred, path = panel
    reduced = PP.scientific_tables(pred, path, out_dir=tmp_path / "r", workers=0, n_boot=40)
    monkeypatch.setattr(PP, "has_primary_cell", lambda *c: True)                # 제거 전 (모든 셀)
    full = PP.scientific_tables(pred, path, out_dir=tmp_path / "f", workers=0, n_boot=40)
    assert len(PP.scientific_jobs(pred)) > len(list((tmp_path / "r" / "parts").iterdir()))
    for name in ("primary", "path", "classification", "daily"):
        pd.testing.assert_frame_equal(_sorted(getattr(reduced, name)), _sorted(getattr(full, name)),
                                      check_dtype=False, check_exact=True)


def _slow_job(sec):
    import time
    time.sleep(sec)
    return {"primary": pd.DataFrame({"x": [sec]})}


def test_pool_failure_lists_completed_cancelled_incomplete_and_does_not_wait(tmp_path):
    import time
    jobs = [PP.BootJob("ok0", _ok_job, (0,), 0, 1), PP.BootJob("slow", _slow_job, (120,), 0, 1),
            PP.BootJob("bad", _bad_job, (), 0, 1)] + [PP.BootJob(f"later{i}", _ok_job, (i,), 0, 1) for i in range(4)]
    t0 = time.perf_counter()
    with pytest.raises(PP.BootstrapJobsFailed) as ei:
        PP.run_bootstrap_jobs(jobs, tmp_path / "b", workers=3)
    assert time.perf_counter() - t0 < 60                                     # 실행 중 작업을 기다리지 않음
    e = ei.value
    assert e.failed == "bad" and "boom" in e.error and "slow" in e.incomplete
    assert set(e.completed) | set(e.cancelled) | set(e.incomplete) | {"bad"} == {j.name for j in jobs}
    assert not set(e.completed) & set(e.cancelled)


def test_serial_failure_record_has_all_fields(tmp_path):
    jobs = [PP.BootJob("ok0", _ok_job, (0,), 0, 1), PP.BootJob("bad", _bad_job, (), 0, 1),
            PP.BootJob("ok2", _ok_job, (2,), 0, 1)]
    run = tmp_path / "run"
    with pytest.raises(PP.BootstrapJobsFailed) as ei:
        PP.run_bootstrap_jobs(jobs, run / "bootstrap" / "scientific", workers=0)
    rec = PP.failure_record(run, ei.value, run_id="r", kind="dev", commit="abc")
    assert rec["official_result"] is False and rec["commit"] == "abc" and rec["failed_kst"]
    assert (rec["failed_job"], rec["completed_jobs"], rec["cancelled_jobs"], rec["incomplete_jobs"]) == \
        ("bad", ["ok0"], [], ["ok2"])
    st = rec["bootstrap_stages"]["scientific"]
    assert st["jobs_jsonl_sha256"] and st["workers_json_sha256"] and st["logged_failed"] == ["bad"]


def _spread_stub():
    """검증기가 오류를 보고할 수 있을 만큼의 형식 (내용은 불완전 → 오류 목록이 나온다)."""
    import phase2_trade_eval as TE
    base = {"protocol": "expanding", "model_kind": "lightgbm", "horizon": 10, "signal_name": TE.PRIMARY_SIGNAL,
            "feature_set": "M10", "date": "20260911", "reason": "eligible", "confirmatory_eligible": False,
            "decision_pass": pd.NA, "gate_hypothesis": pd.NA, "gate_passed": pd.NA, "analysis_role": "secondary",
            "mean_block_seconds": 1800}
    return pd.DataFrame([{**base, "table": t} for t in ("decile", "qi_interval", "quote_exclusions",
                                                         "signal_exclusions")])


def test_dev_results_reads_only_stored_outputs(tmp_path, monkeypatch, serial_tables):
    """--mode dev-results: 원자료·평가기간 파일·모델 학습을 부르지 않고 run 폴더 파일만 읽는다."""
    import phase2_raw_io as RIO
    run = tmp_path / "dev_runs" / "dev-x"
    (run / "tables").mkdir(parents=True)
    for k, f in PP.TABLE_FILES.items():
        frame = getattr(serial_tables, k) if k != "spread" else _spread_stub()
        frame.to_csv(run / "tables" / f, index=False)
    pd.DataFrame({"date": ["20260911"]}).to_parquet(run / "predictions.parquet")
    (run / "run-manifest.json").write_text(json.dumps({"kind": "dev", "score_dates": [], "prediction_hashes": {},
                                                       "table_hashes": {}}))
    def forbidden(*a, **k):
        raise AssertionError("forbidden call")
    for mod, names in ((RIO, ("load_fill_frame", "load_quote_frame", "read_raw_zip_member", "list_raw_zip_members")),
                       (D, ("load_days",)), (RRM, ("make_regressor",))):
        for n in names:
            monkeypatch.setattr(mod, n, forbidden)
    reads = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (reads.append(str(p)), real(p, *a, **k))[1])
    errors = V.verify_dev_results("dev-x", phase2_dir=tmp_path)
    assert errors == V.validate_result_contents(run, run / "tables")              # 같은 함수, 별도 판정 없음
    assert all(str(run) in r for r in reads) and not PA.ACCESS_LOG
    (rec,) = list(run.glob("revalidation-*.json"))
    assert json.loads(rec.read_text())["errors"] == errors
