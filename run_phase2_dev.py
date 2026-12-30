"""Phase 2 개발기간 전용 실행 (구현계획 Task 9 Step 4, 본체는 Task 10 Step 0).

어떤 파일을 읽기 전에 입력 날짜를 모두 정하고 개발 종료일(9/18) 뒤 날짜가 하나라도 있으면 거부한다.
CLI 는 --run-id 만 받는다: 날짜·feature·horizon·파라미터·경로는 phase2_config 와 환경변수에서만 온다.
모든 파일 접근은 analysis/phase2/logs/<run-id>/access.jsonl 에 append-only 로 남는다.

시험 실행 (run-id ≠ dev-freeze-v1): 모든 산출물 (breakpoint, summary, freeze-manifest.candidate.json) 을 run 폴더에만 쓴다.
공식 실행 (run-id = dev-freeze-v1): 시작 전에 유효한 test receipt (source hash 가 지금 tree 와 일치) 가 있어야 하고,
  모든 검사를 통과한 뒤에만 중앙 docs/research/artifacts/phase2/ 에 breakpoint·summary·freeze-manifest.json 을 배타적으로 게시한다.
실패하면 성공용 run manifest 와 게시 파일은 없고 run 폴더에 FAILED.json (official_result=false) 만 남는다.

사용: python run_phase2_dev.py --run-id dev-trial-3      (시험)
      python run_phase2_dev.py --run-id dev-freeze-v1    (공식 freeze candidate, receipt 필요)
"""
import argparse
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path

import phase2_access as PA
import phase2_manifest as PM
from phase2_config import Phase2Config

ROOT = Path(__file__).resolve().parent
PHASE2_DIR = ROOT / "analysis" / "phase2"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
OFFICIAL_RUN_ID = "dev-freeze-v1"
ARTIFACTS = ROOT / "docs" / "research" / "artifacts" / "phase2"
TEST_RECEIPT = ARTIFACTS / "test-receipt.json"
PUBLISHED = ("signal-breakpoints.json", "dev-dry-run-summary.csv", "freeze-manifest.json")


def as_date(d) -> date:
    return d if isinstance(d, date) else datetime.strptime(str(d), "%Y%m%d").date()


def assert_dev_only(dates, cfg):
    forbidden = [d for d in dates if as_date(d) > cfg.dev_end]
    if forbidden:
        raise RuntimeError(f"development run requested evaluation dates: {forbidden}")


def valid_run_id(run_id: str) -> str:
    if not RUN_ID.fullmatch(run_id) or ".." in run_id:                       # 경로에 쓰이므로 /, \, .., 빈 문자열 거부
        raise argparse.ArgumentTypeError(f"invalid run id: {run_id!r}")
    return run_id


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Phase 2 development-only run (dates/params come from frozen config)")
    ap.add_argument("--run-id", required=True, type=valid_run_id)
    return ap.parse_args(argv)


def development_dates(cfg) -> list[str]:
    """개발 날짜: dataset 의 개발 목록 그대로 (파일을 열지 않고 정한다)."""
    import dataset as D
    return list(D.DEV)


def dev_checks(summary, parity, breakpoints, content_errors, test_dates) -> list[dict]:
    """Task 10 Step 2 의 기대값."""
    exposed = sorted(set(summary["access"]["attempted"]) & set(test_dates))
    bp_keys = {(r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"]) for r in breakpoints}
    need = {(m, fs, h, "r_etf_hat") for m in ("lightgbm", "ridge") for fs in ("M00", "M10") for h in (10, 30)}
    rows = [
        {"check": "no_evaluation_date_access", "value": json.dumps(exposed), "passed": not exposed},
        {"check": "phase1_overlap_parity_lightgbm_max_abs_diff_bp",
         "value": float(parity[parity.model_kind == "lightgbm"].max_abs_diff_bp.max()),
         "passed": bool(parity[parity.model_kind == "lightgbm"].passed.all())},
        {"check": "phase1_overlap_parity_ridge_max_abs_diff_bp",
         "value": float(parity[parity.model_kind == "ridge"].max_abs_diff_bp.max()),
         "passed": bool(parity[parity.model_kind == "ridge"].passed.all())},
        {"check": "spread_identity_max_error_bp", "value": summary["identity_max_error_bp"],
         "passed": summary["identity_max_error_bp"] <= 1e-10},
        {"check": "breakpoints_cover_m00_m10_h10_h30_r_etf_hat", "value": json.dumps(sorted(need - bp_keys)),
         "passed": need <= bp_keys},
        {"check": "result_content_validation", "value": json.dumps(content_errors[:20], ensure_ascii=False),
         "passed": not content_errors},
    ]
    return rows


def feature_names_from_fits(fits) -> dict:
    """run_fold 의 fit 순서 (h → feature set → model → target) 에서 feature set 별 실제 열 이름과 순서."""
    from phase2_config import FEATURE_SETS
    seen = []
    for f in fits:
        if f["columns"] not in seen:
            seen.append(f["columns"])
        if len(seen) == len(FEATURE_SETS):
            break
    if len(seen) != len(FEATURE_SETS) or not all(seen):
        raise RuntimeError("could not recover feature names from the fit log")
    return dict(zip(FEATURE_SETS, seen))


def input_metadata(dates, root=ROOT) -> dict:
    """개발일 processed 파일 hash 와 원자료 ZIP 크기·수정 시각 (평가일 파일은 열지 않는다)."""
    import dataset as D
    import phase2_raw_io as RIO
    z = RIO.etf_zip_path()
    return {"processed": {f"${{QU_PROCESSED_DIR}}/{d}.parquet": PM.sha256_file(D.SRC / f"{d}.parquet") for d in dates},
            "processed_meta": {f"${{QU_PROCESSED_DIR}}/{n}": PM.sha256_file(D.SRC / n)
                               for n in ("meta.json", "pdf_weights.csv") if (D.SRC / n).exists()},
            "raw_zip": {f"${{QU_RAW_DIR}}/{z.name}": {"size": z.stat().st_size, "mtime": z.stat().st_mtime}}}


def is_official(run_id) -> bool:
    return run_id == OFFICIAL_RUN_ID


def official_publish_problems(*, artifacts=ARTIFACTS, receipt_path=TEST_RECEIPT, root=ROOT) -> list[str]:
    """공식 게시 조건: 유효한 test receipt (완전·통과·source hash 일치) 와 아직 게시되지 않은 중앙 경로."""
    out = []
    if not Path(receipt_path).exists():
        out.append("test receipt missing")
    else:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        out += PM.receipt_mismatches(receipt, PM.source_hashes(root))
    out += [f"already published: {n}" for n in PUBLISHED if (Path(artifacts) / n).exists()]
    return out


def publish_exclusive(src, dst) -> str:
    """중앙 경로에 배타적 복사 (임시 파일 → os.link, 기존 파일이 있으면 FileExistsError)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    with open(tmp, "xb") as f:
        f.write(Path(src).read_bytes())
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, dst)
    finally:
        tmp.unlink()
    if PM.sha256_file(dst) != PM.sha256_file(src):
        raise RuntimeError(f"published copy differs: {dst}")
    return PM.sha256_file(dst)


def run_dev_pipeline(run_id, dates, cfg, run_dir, *, workers=None, artifacts=ARTIFACTS, receipt_path=TEST_RECEIPT):
    """개발 dry run → freeze candidate. 산출물은 run 폴더에 먼저 쓰고, 공식 실행이 모든 검사를 통과했을 때만 게시한다."""
    import pandas as pd
    import phase2_pipeline as PP
    import verify_phase2 as V
    import dataset as D
    state = PM.git_state()
    if state["dirty"]:
        raise RuntimeError("development freeze run requires a clean git tree")
    state["source_hashes"] = PM.source_hashes()
    oof_dates = sorted(PP.score_dates("dev"))
    PA.record_attempt(source="phase1_oof", targets=[PP.PHASE1_OOF], dates=oof_dates, role="train")
    PA.assert_access("development", oof_dates, "train")
    oof = PP.phase1_oof()
    payload = PP.build_breakpoints(oof, commit=state["commit"])
    run_dir = Path(run_dir)
    official = is_official(run_id)
    bp_path = run_dir / "signal-breakpoints.json"
    bp_sha = PP.write_frozen_breakpoints(payload, bp_path)
    log_dir = Path(run_dir).parent.parent / "logs" / run_id
    summary = PP.run_pipeline("dev", run_id, run_dir, log_dir, breakpoints=payload["breakpoints"],
                              commit=state["commit"], workers=PP.MAX_WORKERS if workers is None else workers)
    pred = pd.read_parquet(Path(run_dir) / "predictions.parquet")
    parity = PP.overlap_parity(pred, oof)
    parity.to_csv(Path(run_dir) / "phase1-overlap-parity.csv", index=False)
    summary |= {"breakpoints_sha256": bp_sha, "parity_sha256": PM.sha256_file(Path(run_dir) / "phase1-overlap-parity.csv")}
    PM.write_json_exclusive(Path(run_dir) / "run-manifest.json", summary)
    errors = V.validate_result_contents(run_dir, Path(run_dir) / "tables")
    checks = dev_checks(summary, parity, payload["breakpoints"], errors, list(D.TEST))
    primary = pd.read_csv(Path(run_dir) / "tables" / "primary-results.csv")
    conf = primary[primary.analysis_role == "confirmatory"]
    rows = [{"section": "check", **c} for c in checks] + [
        {"section": "confirmatory_cell", "check": f"{r.hypothesis}|{r.protocol}|h{r.horizon}|{r.model_kind}|{r.method}",
         "value": json.dumps({k: r[k] for k in ("estimate", "lower", "upper", "lower_day", "upper_day", "n_rows")},
                             default=float), "passed": pd.NA}
        for _, r in conf.iterrows()]
    summary_path = run_dir / "dev-dry-run-summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    failed = [c["check"] for c in checks if not c["passed"]]
    if failed:
        raise RuntimeError(f"development dry run checks failed: {failed} (see {summary_path.name})")
    fits = json.loads((run_dir / "origins" / f"{summary['origins'][0]['job']['name']}-fits.json").read_text())
    if official:                                                         # 게시 직전에 receipt 를 다시 확인
        problems = official_publish_problems(artifacts=artifacts, receipt_path=receipt_path)
        if problems:
            raise RuntimeError(f"official publish refused: {problems}")
        publish_exclusive(bp_path, Path(artifacts) / "signal-breakpoints.json")
        publish_exclusive(summary_path, Path(artifacts) / "dev-dry-run-summary.csv")
        bp_ref, summary_ref = Path(artifacts) / "signal-breakpoints.json", Path(artifacts) / "dev-dry-run-summary.csv"
    else:
        bp_ref, summary_ref = bp_path, summary_path
    manifest = PM.build_freeze_manifest(
        run_id=run_id, breakpoints_path=bp_ref,
        dev_prediction_hashes={"phase1_oof": {"path": PP.PHASE1_OOF, "sha256": payload["metadata"]["source_sha256"]},
                               "dev_run_predictions": summary["prediction_hashes"]["predictions.parquet"]},
        output_hashes={"tables": summary["table_hashes"], "dev_dry_run_summary": PM.sha256_file(summary_ref)},
        feature_names=feature_names_from_fits(fits), input_metadata=input_metadata(D.DEV), state=state)
    manifest["publication"] = {"official": official, "run_id": run_id}
    if official:
        PM.write_json_exclusive(Path(artifacts) / "freeze-manifest.json", manifest)
        return {"checks": checks, "manifest": "freeze-manifest.json", "official": True}
    PM.write_json_exclusive(run_dir / "freeze-manifest.candidate.json", manifest)
    return {"checks": checks, "manifest": "freeze-manifest.candidate.json", "official": False}


def record_failure(run_dir, exc, run_id):
    """성공 manifest 는 남기지 않고 (있으면 run-manifest.failed.json 으로 이름 변경) FAILED.json 을 쓴다."""
    import phase2_pipeline as PP
    run_dir = Path(run_dir)
    if (run_dir / "run-manifest.json").exists():
        (run_dir / "run-manifest.json").rename(run_dir / "run-manifest.failed.json")
    try:
        commit = PM.git_state()["commit"]
    except Exception:                                                    # noqa: BLE001 — 감사 기록은 항상 남긴다
        commit = None
    rec = PP.failure_record(run_dir, exc, run_id=run_id, kind="dev", commit=commit)
    PM.write_json_exclusive(run_dir / "FAILED.json", rec)
    return rec


def main(argv=None, *, pipeline=None, phase2_dir=PHASE2_DIR, publish_problems=None):
    args = parse_args(argv)
    cfg = Phase2Config()
    dates = development_dates(cfg)
    assert_dev_only(dates, cfg)                                          # 파일을 하나도 읽기 전에
    run_dir = Path(phase2_dir) / "dev_runs" / args.run_id
    if run_dir.exists():
        raise RuntimeError(f"run directory already exists: {run_dir.name} (choose a new --run-id)")
    if is_official(args.run_id):                                         # 공식 실행은 receipt 없이 시작하지 않는다
        problems = (publish_problems or official_publish_problems)()
        if problems:
            raise RuntimeError(f"official run {OFFICIAL_RUN_ID} refused: {problems}")
    PA.set_access_sink(Path(phase2_dir) / "logs" / args.run_id / "access.jsonl")
    try:
        run_dir.mkdir(parents=True)
        try:
            return (pipeline or run_dev_pipeline)(args.run_id, dates, cfg, run_dir)
        except BaseException as e:
            record_failure(run_dir, e, args.run_id)
            raise
    finally:
        PA.close_access_sink()


if __name__ == "__main__":
    main()
    sys.exit(0)
