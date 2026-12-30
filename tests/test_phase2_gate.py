"""Phase 2 one-shot gate·개발 날짜 거부·CLI (실제 평가 파일·실제 Git tag 를 건드리지 않음)."""
import json
from dataclasses import replace

import pytest

import dataset as D
import phase2_access as PA
import run_phase2_dev as DEV
import run_phase2_test as T
from phase2_config import Phase2Config
from run_phase2_test import assert_test_gate


@pytest.fixture(autouse=True)
def no_sink():
    PA.close_access_sink()
    yield
    PA.close_access_sink()


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")


def test_gate_rejects_missing_unlock(monkeypatch, clean_freeze_fixture):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(RuntimeError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_test_gate(clean_freeze_fixture)


def test_gate_rejects_dirty_tree(monkeypatch, dirty_freeze_fixture):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    with pytest.raises(RuntimeError, match="dirty"):
        assert_test_gate(dirty_freeze_fixture)


def test_gate_rejects_existing_run(monkeypatch, opened_freeze_fixture):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    with pytest.raises(RuntimeError, match="already opened"):
        assert_test_gate(opened_freeze_fixture)


def test_gate_requires_exact_unlock_value(monkeypatch, clean_freeze_fixture):
    for value in ("true", "01", " 1", ""):
        monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", value)
        with pytest.raises(RuntimeError, match="QU_ALLOW_SEPTEMBER_EVAL"):
            assert_test_gate(clean_freeze_fixture)


def test_gate_checks_in_order(unlocked, clean_freeze_fixture):
    """여러 조건이 함께 틀리면 계획 순서상 앞선 것으로 거부한다."""
    all_bad = replace(clean_freeze_fixture, dirty=True, freeze_tag_commit="zzz", hashes_match=False,
                      test_receipt_matches=False, output_exists=True, opened_marker_exists=True)
    steps = [("dirty", {"dirty": False}), ("annotated tag", {"freeze_tag_commit": "abc123"}),
             ("hashes", {"hashes_match": True}), ("receipt", {"test_receipt_matches": True}),
             ("run directory already exists", {"output_exists": False}), ("already opened", {"opened_marker_exists": False})]
    probe = all_bad
    for message, fix in steps:
        with pytest.raises(RuntimeError, match=message):
            assert_test_gate(probe)
        probe = replace(probe, **fix)
    assert_test_gate(probe)                                              # 모두 고치면 통과


def test_gate_rejects_missing_or_lightweight_tag(unlocked, clean_freeze_fixture):
    with pytest.raises(RuntimeError, match="annotated tag"):
        assert_test_gate(replace(clean_freeze_fixture, freeze_tag_commit=None))


def test_report_only_requires_existing_open_run(monkeypatch, clean_freeze_fixture):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)       # report-only 는 환경변수 불필요
    opened = replace(clean_freeze_fixture, opened_marker_exists=True, output_exists=True, prediction_hashes_match=True)
    T.assert_report_only_gate(opened)
    for change, message in (({"opened_marker_exists": False}, "TEST_OPENED"), ({"output_exists": False}, "run directory"),
                            ({"prediction_hashes_match": False}, "prediction hashes"), ({"dirty": True}, "dirty"),
                            ({"freeze_tag_commit": "zzz"}, "annotated tag"), ({"hashes_match": False}, "hashes"),
                            ({"test_receipt_matches": False}, "receipt")):
        with pytest.raises(RuntimeError, match=message):
            T.assert_report_only_gate(replace(opened, **change))


def test_unlock_required_for_first_open_and_correction_only(monkeypatch, clean_freeze_fixture):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(RuntimeError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        T.assert_correction_gate(replace(clean_freeze_fixture, opened_marker_exists=True, reason_sha256="f" * 64), "t")
    with pytest.raises(RuntimeError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_test_gate(clean_freeze_fixture)


def test_correction_gate_requires_prior_opening_and_reason(unlocked, clean_freeze_fixture):
    ok = replace(clean_freeze_fixture, opened_marker_exists=True, reason_sha256="f" * 64)
    T.assert_correction_gate(ok, "phase2-freeze-correction-1")
    for change, message in (({"opened_marker_exists": False}, "nothing was opened"),
                            ({"reason_sha256": None}, "reason-file"), ({"output_exists": True}, "already exists"),
                            ({"correction_marker_exists": True}, "correction marker"),
                            ({"freeze_tag_commit": "other"}, "phase2-freeze-correction-1")):
        with pytest.raises(RuntimeError, match=message):
            T.assert_correction_gate(replace(ok, **change), "phase2-freeze-correction-1")


# ---------------------------------------------------------------- CLI

@pytest.mark.parametrize("argv,mode", [
    (["--run-id", "sept-oos-v1"], "first"),
    (["--run-id", "sept-oos-v1", "--report-only"], "report"),
    (["--correction-run-id", "sept-oos-v2", "--reason-file", "r.md"], "correction"),
    (["--correction-run-id", "sept-oos-v2", "--reason-file", "r.md", "--freeze-tag", "phase2-freeze-correction-1"],
     "correction"),
])
def test_cli_accepts_only_three_modes(argv, mode):
    assert T.parse_args(argv).mode == mode


@pytest.mark.parametrize("argv", [
    [], ["--report-only"], ["--run-id", "a", "--freeze-tag", "t"], ["--run-id", "a", "--reason-file", "r.md"],
    ["--correction-run-id", "b"], ["--correction-run-id", "b", "--reason-file", "r.md", "--report-only"],
    ["--run-id", "a", "--correction-run-id", "b", "--reason-file", "r.md"],
    ["--run-id", "a", "--dates", "20260921"], ["--run-id", "a", "--horizon", "30"], ["--run-id", "a", "--seed", "1"],
    ["--run-id", "../escape"], ["--run-id", "/abs"], ["--run-id", ""], ["--run-id", "a/b"], ["--run-id", "a\\b"],
    ["--run-id", "a..b"], ["--run-id", ".hidden"], ["--run-id", "a\n"], ["--run-id", "x" * 65],
    ["--correction-run-id", "../v2", "--reason-file", "r.md"], ["--correction-run-id", "v..2", "--reason-file", "r.md"],
])
def test_cli_rejects_overrides_and_bad_combinations(argv):
    with pytest.raises(SystemExit):
        T.parse_args(argv)


# ---------------------------------------------------------------- main: 거부는 아무것도 읽거나 만들지 않는다

def _boom(*a, **k):
    raise AssertionError("data loader called")


def test_rejection_happens_before_any_loader_or_marker(tmp_path, monkeypatch, opened_freeze_fixture):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    for probe in (replace(opened_freeze_fixture, opened_marker_exists=False), opened_freeze_fixture):
        with pytest.raises(RuntimeError):
            T.main(["--run-id", "sept-oos-v1"], probe=probe, pipeline=_boom, report=_boom, phase2_dir=tmp_path)
        monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    assert list(tmp_path.iterdir()) == []                               # marker·log·run dir 없음


def test_first_open_creates_marker_and_log_before_pipeline(tmp_path, unlocked, clean_freeze_fixture):
    manifest = tmp_path / "freeze-manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    probe = replace(clean_freeze_fixture, run_dir=tmp_path / "runs" / "sept-oos-v1")
    seen = {}

    def pipeline(args, run_dir):
        seen["marker"] = json.loads((tmp_path / "TEST_OPENED.json").read_text(encoding="utf-8"))
        seen["sink"] = PA._SINK is not None and run_dir.exists()
        raise RuntimeError("late failure")

    with pytest.raises(RuntimeError, match="late failure"):
        T.main(["--run-id", "sept-oos-v1"], probe=probe, pipeline=pipeline, phase2_dir=tmp_path,
               manifest_path=manifest)
    assert seen["sink"] and seen["marker"]["run_id"] == "sept-oos-v1"
    assert set(seen["marker"]) == {"run_id", "mode", "utc", "kst", "commit", "freeze_tag", "command",
                                   "manifest_sha256", "operator_host"}
    assert (tmp_path / "TEST_OPENED.json").exists()                     # 실패해도 marker 는 남는다
    assert (tmp_path / "logs" / "sept-oos-v1" / "access.jsonl").exists() and PA._SINK is None
    with pytest.raises(FileExistsError):                                 # 배타적 생성: 덮어쓰지 않음
        T.PM.write_json_exclusive(tmp_path / "TEST_OPENED.json", {})
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_correction_run_records_reason_hash_before_pipeline(tmp_path, unlocked, clean_freeze_fixture, monkeypatch):
    manifest = tmp_path / "freeze-manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(T.PM, "relpath", lambda p, root=None: "docs/research/artifacts/phase2/corrections/c1.md")
    probe = replace(clean_freeze_fixture, opened_marker_exists=True, reason_sha256="a" * 64,
                    run_dir=tmp_path / "runs" / "sept-oos-v2")
    out = T.main(["--correction-run-id", "sept-oos-v2", "--reason-file", "c1.md"], probe=probe,
                 pipeline=lambda args, run_dir: "ran", phase2_dir=tmp_path, manifest_path=manifest)
    marker = json.loads((tmp_path / "CORRECTION_sept-oos-v2.json").read_text(encoding="utf-8"))
    assert out == "ran" and marker["reason_sha256"] == "a" * 64 and marker["mode"] == "correction"
    assert not (tmp_path / "TEST_OPENED.json").exists()                  # 원래 marker 는 건드리지 않음


def test_report_only_never_creates_marker_or_calls_loaders(tmp_path, monkeypatch, clean_freeze_fixture):
    import dataset as D_
    import phase2_raw_io as RIO
    import research_models as RM
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    for mod, name in ((RIO, "read_raw_zip_member"), (RIO, "load_fill_frame"), (RIO, "load_quote_frame"),
                      (D_, "load_days"), (RM, "make_regressor")):
        monkeypatch.setattr(mod, name, _boom)
    probe = replace(clean_freeze_fixture, opened_marker_exists=True, output_exists=True, prediction_hashes_match=True)
    assert T.main(["--run-id", "sept-oos-v1", "--report-only"], probe=probe, pipeline=_boom,
                  report=lambda args, run_dir: "report", phase2_dir=tmp_path) == "report"
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RuntimeError, match="prediction hashes"):        # 저장 산출물 무결성이 깨지면 거부
        T.main(["--run-id", "sept-oos-v1", "--report-only"], probe=replace(probe, prediction_hashes_match=False),
               pipeline=_boom, report=_boom, phase2_dir=tmp_path)


def test_prediction_hash_check(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    assert T.prediction_hash_mismatches(run)                             # manifest 없음
    (run / "predictions.parquet").write_bytes(b"abc")
    (run / "run-manifest.json").write_text(json.dumps(
        {"prediction_hashes": {"predictions.parquet": T.PM.sha256_bytes(b"abc")}}), encoding="utf-8")
    assert T.prediction_hash_mismatches(run) == []
    (run / "predictions.parquet").write_bytes(b"abd")
    assert T.prediction_hash_mismatches(run) == ["prediction changed: predictions.parquet"]


# ---------------------------------------------------------------- 개발 runner

def test_dev_only_rejects_evaluation_dates():
    cfg = Phase2Config()
    DEV.assert_dev_only(D.DEV, cfg)
    with pytest.raises(RuntimeError, match="evaluation dates"):
        DEV.assert_dev_only([*D.DEV, D.TEST[0]], cfg)
    with pytest.raises(RuntimeError, match="20260919"):                  # 개발 종료일 바로 다음도
        DEV.assert_dev_only(["20260919"], cfg)


def test_dev_main_rejects_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(DEV, "development_dates", lambda cfg: [*D.DEV, D.TEST[0]])
    with pytest.raises(RuntimeError, match="evaluation dates"):
        DEV.main(["--run-id", "dev-x"], pipeline=_boom, phase2_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_dev_main_logs_and_refuses_existing_run(tmp_path):
    out = DEV.main(["--run-id", "dev-x"], pipeline=lambda run_id, dates, cfg, run_dir: (run_id, dates),
                   phase2_dir=tmp_path)
    assert out == ("dev-x", list(D.DEV)) and (tmp_path / "logs" / "dev-x" / "access.jsonl").exists()
    with pytest.raises(RuntimeError, match="already exists"):
        DEV.main(["--run-id", "dev-x"], pipeline=_boom, phase2_dir=tmp_path)


@pytest.mark.parametrize("argv", [["--run-id", "a", "--dates", "20260921"], ["--run-id", "a", "--end", "20260930"], []])
def test_dev_cli_accepts_only_run_id(argv):
    with pytest.raises(SystemExit):
        DEV.parse_args(argv)


def test_valid_run_ids():
    for ok in ("sept-oos-v1", "dev-freeze-v1", "a", "A.b_c-1", "x" * 64):
        assert DEV.valid_run_id(ok) == ok


# ---------------------------------------------------------------- 보완: 게시 조건·실패 기록

def _stub_dev(monkeypatch, tmp_path):
    import pandas as pd
    import phase2_manifest as PM
    import phase2_pipeline as PP
    import verify_phase2 as V
    monkeypatch.setattr(PM, "git_state", lambda *a, **k: {"commit": "c0", "dirty": False})
    monkeypatch.setattr(PM, "source_hashes", lambda *a, **k: {})
    monkeypatch.setattr(PP, "phase1_oof", lambda: pd.DataFrame())
    monkeypatch.setattr(PP, "build_breakpoints", lambda oof, commit: {"metadata": {"source_sha256": "s"},
                                                                     "breakpoints": []})
    def run_pipeline(kind, run_id, run_dir, log_dir, **k):
        (run_dir / "tables").mkdir()
        (run_dir / "origins").mkdir()
        (run_dir / "origins" / "o-fits.json").write_text("[]")
        pd.DataFrame({"analysis_role": ["secondary"]}).to_csv(run_dir / "tables" / "primary-results.csv", index=False)
        pd.DataFrame({"x": [1]}).to_parquet(run_dir / "predictions.parquet")
        return {"origins": [{"job": {"name": "o"}}], "prediction_hashes": {"predictions.parquet": "h"},
                "table_hashes": {}, "access": {"attempted": []}, "identity_max_error_bp": 0.0}
    monkeypatch.setattr(PP, "run_pipeline", run_pipeline)
    monkeypatch.setattr(PP, "overlap_parity", lambda pred, oof: pd.DataFrame(
        {"model_kind": ["lightgbm", "ridge"], "max_abs_diff_bp": [0.0, 0.0], "passed": [True, True]}))
    monkeypatch.setattr(V, "validate_result_contents", lambda *a: [])
    monkeypatch.setattr(DEV, "dev_checks", lambda *a: [{"check": "x", "value": 0, "passed": True}])
    monkeypatch.setattr(DEV, "feature_names_from_fits", lambda fits: {})
    monkeypatch.setattr(DEV, "input_metadata", lambda dates: {})
    monkeypatch.setattr(PM, "build_freeze_manifest", lambda **k: {"breakpoints_path": str(k["breakpoints_path"])})
    art = tmp_path / "artifacts"
    return art


def test_trial_writes_all_outputs_to_run_folder_only(tmp_path, monkeypatch):
    art = _stub_dev(monkeypatch, tmp_path)
    run = tmp_path / "dev_runs" / "dev-trial-x"
    run.mkdir(parents=True)
    out = DEV.run_dev_pipeline("dev-trial-x", D.DEV, Phase2Config(), run, artifacts=art,
                               receipt_path=tmp_path / "none.json")
    assert out["official"] is False and not art.exists()
    for n in ("signal-breakpoints.json", "dev-dry-run-summary.csv", "freeze-manifest.candidate.json"):
        assert (run / n).exists()
    m = json.loads((run / "freeze-manifest.candidate.json").read_text())
    assert m["publication"] == {"official": False, "run_id": "dev-trial-x"} and str(run) in m["breakpoints_path"]


def test_official_run_refused_without_valid_receipt(tmp_path):
    problems = lambda: DEV.official_publish_problems(artifacts=tmp_path / "art", receipt_path=tmp_path / "none.json")
    with pytest.raises(RuntimeError, match="refused.*test receipt missing"):
        DEV.main(["--run-id", "dev-freeze-v1"], pipeline=_boom, phase2_dir=tmp_path, publish_problems=problems)
    assert not (tmp_path / "dev_runs").exists() and not (tmp_path / "logs").exists()


def test_official_publish_problems_checks_receipt_hashes_and_existing(tmp_path, monkeypatch):
    import phase2_manifest as PM
    monkeypatch.setattr(PM, "source_hashes", lambda *a, **k: {"a.py": "1"})
    receipt = {"count": 5, "failed": 0, "commit": "c", "command": "x", "started_utc": "s", "finished_utc": "f",
               "pytest_version": "8", "source_hashes": {"a.py": "1"}}
    rp, art = tmp_path / "r.json", tmp_path / "art"
    rp.write_text(json.dumps(receipt))
    assert DEV.official_publish_problems(artifacts=art, receipt_path=rp) == []
    rp.write_text(json.dumps({**receipt, "source_hashes": {"a.py": "2"}}))
    assert any("a.py" in p for p in DEV.official_publish_problems(artifacts=art, receipt_path=rp))
    rp.write_text(json.dumps({**receipt, "failed": 1}))
    assert any("not passing" in p for p in DEV.official_publish_problems(artifacts=art, receipt_path=rp))
    rp.write_text(json.dumps(receipt))
    art.mkdir()
    (art / "freeze-manifest.json").write_text("{}")
    assert DEV.official_publish_problems(artifacts=art, receipt_path=rp) == ["already published: freeze-manifest.json"]


def test_official_run_publishes_only_after_checks_with_receipt(tmp_path, monkeypatch):
    art = _stub_dev(monkeypatch, tmp_path)
    run = tmp_path / "dev_runs" / "dev-freeze-v1"
    run.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="official publish refused"):          # receipt 없으면 게시 안 함
        DEV.run_dev_pipeline("dev-freeze-v1", D.DEV, Phase2Config(), run, artifacts=art,
                             receipt_path=tmp_path / "none.json")
    assert not art.exists()
    monkeypatch.setattr(DEV, "official_publish_problems", lambda **k: [])
    run2 = tmp_path / "dev_runs2" / "dev-freeze-v1"
    run2.mkdir(parents=True)
    out = DEV.run_dev_pipeline("dev-freeze-v1", D.DEV, Phase2Config(), run2, artifacts=art)
    assert out["official"] is True
    assert sorted(p.name for p in art.iterdir()) == sorted(DEV.PUBLISHED)
    m = json.loads((art / "freeze-manifest.json").read_text())
    assert m["publication"]["official"] is True and str(art) in m["breakpoints_path"]
    assert (art / "signal-breakpoints.json").read_bytes() == (run2 / "signal-breakpoints.json").read_bytes()


def test_dev_checks_failure_leaves_failed_json_and_no_success_manifest(tmp_path, monkeypatch):
    art = _stub_dev(monkeypatch, tmp_path)
    import phase2_manifest as PM
    real_pipeline = __import__("phase2_pipeline").run_pipeline
    monkeypatch.setattr(DEV, "dev_checks", lambda *a: [{"check": "x", "value": 1, "passed": False}])
    pipe = lambda run_id, dates, cfg, run_dir: DEV.run_dev_pipeline(run_id, dates, cfg, run_dir, artifacts=art)
    with pytest.raises(RuntimeError, match="checks failed"):
        DEV.main(["--run-id", "dev-trial-f"], pipeline=pipe, phase2_dir=tmp_path)
    run = tmp_path / "dev_runs" / "dev-trial-f"
    assert not (run / "run-manifest.json").exists() and (run / "run-manifest.failed.json").exists()
    assert not (run / "freeze-manifest.candidate.json").exists() and not art.exists()
    rec = json.loads((run / "FAILED.json").read_text())
    assert rec["official_result"] is False and rec["commit"] == "c0" and "checks failed" in rec["error"]


def test_bootstrap_failure_in_pipeline_leaves_only_failed_json(tmp_path, monkeypatch):
    import phase2_pipeline as PP
    def pipe(run_id, dates, cfg, run_dir):
        raise PP.BootstrapJobsFailed("h23-x", "ValueError('boom')", ["a"], ["c"], ["b"], run_dir / "bootstrap" / "s")
    monkeypatch.setattr(__import__("phase2_manifest"), "git_state", lambda *a, **k: {"commit": "c1", "dirty": False})
    with pytest.raises(PP.BootstrapJobsFailed):
        DEV.main(["--run-id", "dev-trial-b"], pipeline=pipe, phase2_dir=tmp_path)
    run = tmp_path / "dev_runs" / "dev-trial-b"
    assert sorted(p.name for p in run.iterdir()) == ["FAILED.json"]
    rec = json.loads((run / "FAILED.json").read_text())
    assert (rec["failed_job"], rec["completed_jobs"], rec["cancelled_jobs"], rec["incomplete_jobs"]) == \
        ("h23-x", ["a"], ["c"], ["b"])
    assert rec["official_result"] is False and rec["commit"] == "c1"
