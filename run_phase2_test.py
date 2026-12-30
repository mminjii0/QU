"""Phase 2 one-shot 평가 runner (구현계획 Task 9 Step 5·6, 본체는 Task 10 Step 0).

CLI 는 세 모드만 허용한다 (날짜·feature·horizon·파라미터·경로 인자는 없다):
  1. --run-id X                    first-open: gate 1~7 모두
  2. --run-id X --report-only      gate 2~5 (환경변수 불필요: 원자료를 읽지 않음) + TEST_OPENED.json·run directory·
                                   prediction·run-manifest hash 가 이미 있고 일치. 원자료 loader·모델 학습 없음
  3. --correction-run-id Y --reason-file F [--freeze-tag T]
                                   gate 1~6 은 tag T 기준, 7 은 반대로 TEST_OPENED.json 이 이미 있어야 통과.
                                   원자료 로드 전에 reason hash 를 담은 CORRECTION_<Y>.json 을 원자적으로 만든다.

gate 순서 (평가 파일을 읽기 전에):
  1. QU_ALLOW_SEPTEMBER_EVAL == "1"   2. git tree clean   3. HEAD == annotated tag 의 commit
  4. 소스·모델·breakpoint hash 일치    5. 완전한 pytest receipt 의 source hash 가 지금 tree 와 일치
  6. run directory 없음               7. analysis/phase2/TEST_OPENED.json 없음

GateProbe 는 Git·manifest·receipt·파일 시스템 검사 결과를 담은 불변 객체다. 판정 함수는 probe 만 보고 셸·파일을 건드리지 않는다.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import phase2_access as PA
import phase2_manifest as PM
from run_phase2_dev import valid_run_id

ROOT = Path(__file__).resolve().parent
PHASE2_DIR = ROOT / "analysis" / "phase2"
ARTIFACTS = ROOT / "docs" / "research" / "artifacts" / "phase2"
FREEZE_MANIFEST = ARTIFACTS / "freeze-manifest.json"
TEST_RECEIPT = ARTIFACTS / "test-receipt.json"
FREEZE_TAG = "phase2-freeze"
ENV = "QU_ALLOW_SEPTEMBER_EVAL"


@dataclass(frozen=True)
class GateProbe:
    dirty: bool
    head: str
    freeze_tag_commit: str | None
    hashes_match: bool
    test_receipt_matches: bool
    output_exists: bool
    opened_marker_exists: bool
    run_dir: Path
    prediction_hashes_match: bool = False                                # report-only 에서만 본다
    correction_marker_exists: bool = False                               # correction 에서만 본다
    reason_sha256: str | None = None                                     # correction 에서만 본다
    details: tuple = ()                                                  # 불일치 내용 (오류 메시지용)


def _unlock_gate():
    """gate 1: 평가기간 원자료 접근의 명시적 허용 (첫 개봉·correction 만)."""
    if os.environ.get(ENV) != "1":
        raise RuntimeError(f"{ENV} must equal 1 (set it only after freeze review)")


def _integrity_gate(probe, tag=FREEZE_TAG):
    """gate 2~5."""
    if probe.dirty:
        raise RuntimeError("git tree is dirty")
    if probe.freeze_tag_commit is None or probe.head != probe.freeze_tag_commit:
        raise RuntimeError(f"HEAD {probe.head} is not the commit of annotated tag {tag}: {probe.freeze_tag_commit}")
    if not probe.hashes_match:
        raise RuntimeError(f"source/model/breakpoint hashes do not match the freeze manifest: {list(probe.details)}")
    if not probe.test_receipt_matches:
        raise RuntimeError(f"complete test receipt missing or its source hashes do not match: {list(probe.details)}")


def assert_test_gate(probe: GateProbe, tag=FREEZE_TAG):
    """first-open: gate 1~7 을 순서대로."""
    _unlock_gate()
    _integrity_gate(probe, tag)
    if probe.output_exists:
        raise RuntimeError(f"run directory already exists: {probe.run_dir}")
    if probe.opened_marker_exists:
        raise RuntimeError("test set already opened (TEST_OPENED.json exists): use the correction protocol")


def assert_report_only_gate(probe: GateProbe, tag=FREEZE_TAG):
    """report-only: gate 2~5 (환경변수 불필요), 그리고 첫 개봉의 결과물이 이미 있고 prediction hash 가 맞아야 한다."""
    _integrity_gate(probe, tag)
    if not probe.opened_marker_exists:
        raise RuntimeError("report-only requires an existing TEST_OPENED.json")
    if not probe.output_exists:
        raise RuntimeError(f"report-only requires an existing run directory: {probe.run_dir}")
    if not probe.prediction_hashes_match:
        raise RuntimeError("stored prediction hashes do not match the run manifest")


def assert_correction_gate(probe: GateProbe, tag):
    """correction: gate 1~6 은 tag 기준, 7 은 반대 (이미 개봉됐어야 한다)."""
    _unlock_gate()
    _integrity_gate(probe, tag)
    if probe.output_exists:
        raise RuntimeError(f"run directory already exists: {probe.run_dir}")
    if not probe.opened_marker_exists:
        raise RuntimeError("correction run requires an existing TEST_OPENED.json (nothing was opened yet)")
    if probe.correction_marker_exists:
        raise RuntimeError("correction marker for this run id already exists")
    if not probe.reason_sha256:
        raise RuntimeError("correction run requires a non-empty --reason-file")


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Phase 2 one-shot September evaluation (all settings frozen)")
    ap.add_argument("--run-id", type=valid_run_id)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--correction-run-id", type=valid_run_id)
    ap.add_argument("--reason-file")
    ap.add_argument("--freeze-tag")
    a = ap.parse_args(argv)
    if a.run_id and not (a.correction_run_id or a.reason_file or a.freeze_tag):
        a.mode = "report" if a.report_only else "first"
    elif a.correction_run_id and a.reason_file and not (a.run_id or a.report_only):
        a.mode = "correction"
    else:
        ap.error("allowed: --run-id X | --run-id X --report-only | "
                 "--correction-run-id Y --reason-file F [--freeze-tag T]")
    a.tag = a.freeze_tag or FREEZE_TAG
    a.target_run = a.correction_run_id or a.run_id
    return a


# ---------------------------------------------------------------- probe (실제 Git·파일 검사)

def _tag_commit(tag, root):
    try:
        if PM.git("cat-file", "-t", f"refs/tags/{tag}", root=root) != "tag":         # annotated 만
            return None
        return PM.git("rev-parse", f"{tag}^{{commit}}", root=root)
    except subprocess.CalledProcessError:
        return None


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def prediction_hash_mismatches(run_dir) -> list[str]:
    m = _load_json(Path(run_dir) / "run-manifest.json")
    if m is None or not m.get("prediction_hashes"):
        return ["run-manifest.json or its prediction_hashes missing"]
    actual = {rel: PM.sha256_file(Path(run_dir) / rel) for rel in m["prediction_hashes"]
              if (Path(run_dir) / rel).exists()}
    return PM.hash_mismatches(m["prediction_hashes"], actual, "prediction")


def probe_from_repo(args, *, root=ROOT, phase2_dir=PHASE2_DIR, manifest_path=FREEZE_MANIFEST,
                    receipt_path=TEST_RECEIPT) -> GateProbe:
    details = []
    manifest = _load_json(manifest_path)
    if manifest is None:
        details.append("freeze manifest missing")
    else:
        details += PM.verify_freeze_manifest(manifest, root)
    hashes_ok = not details
    receipt = _load_json(receipt_path)
    r_bad = ["test receipt missing"] if receipt is None else PM.receipt_mismatches(receipt, PM.source_hashes(root))
    run_dir = Path(phase2_dir) / "runs" / args.target_run
    reason = None
    if args.mode == "correction" and Path(args.reason_file).is_file() and Path(args.reason_file).stat().st_size:
        reason = PM.sha256_file(args.reason_file)
    return GateProbe(
        dirty=PM.git_state(root)["dirty"], head=PM.git("rev-parse", "HEAD", root=root),
        freeze_tag_commit=_tag_commit(args.tag, root), hashes_match=hashes_ok, test_receipt_matches=not r_bad,
        output_exists=run_dir.exists(), opened_marker_exists=(Path(phase2_dir) / "TEST_OPENED.json").exists(),
        run_dir=run_dir,
        prediction_hashes_match=args.mode == "report" and run_dir.exists() and not prediction_hash_mismatches(run_dir),
        correction_marker_exists=(Path(phase2_dir) / f"CORRECTION_{args.target_run}.json").exists(),
        reason_sha256=reason, details=tuple(details + r_bad))


def marker_payload(args, probe, manifest_path=FREEZE_MANIFEST):
    now = datetime.now(timezone.utc)
    return {"run_id": args.target_run, "mode": args.mode, "utc": now.isoformat(timespec="seconds"),
            "kst": now.astimezone(PM.KST).isoformat(timespec="seconds"), "commit": probe.head,
            "freeze_tag": args.tag, "command": " ".join(["python", "run_phase2_test.py", *sys.argv[1:]]),
            "manifest_sha256": PM.sha256_file(manifest_path), "operator_host": PM.operator_host()}


def frozen_breakpoints(manifest_path=FREEZE_MANIFEST):
    """동결 manifest 의 hash 와 맞는 breakpoint 파일만 읽는다 (평가 데이터를 읽기 전)."""
    import phase2_pipeline as PP
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return PP.load_frozen_breakpoints(ROOT / m["breakpoints"]["path"], m["breakpoints"]["sha256"]), m


def publish_results(run_dir, tables_dir, summary, artifacts=ARTIFACTS):
    """평가 결과표를 docs artifacts 로 복사하고 result-manifest.json 을 쓴다 (이미 있으면 실패)."""
    import shutil
    artifacts.mkdir(parents=True, exist_ok=True)
    for name in summary["table_hashes"]:
        if (artifacts / name).exists():
            raise FileExistsError(f"result table already published: {name}")
        shutil.copyfile(Path(tables_dir) / name, artifacts / name)
    PM.write_json_exclusive(artifacts / "result-manifest.json",
                            {k: summary[k] for k in ("run_id", "kind", "commit", "score_dates", "prediction_hashes",
                                                     "table_hashes", "n_boot")}
                            | {"run_manifest_sha256": PM.sha256_file(Path(run_dir) / "run-manifest.json")})


def run_test_pipeline(args, run_dir):
    import phase2_pipeline as PP
    import verify_phase2 as V
    breakpoints, manifest = frozen_breakpoints()
    summary = PP.run_pipeline("test", args.target_run, run_dir, PHASE2_DIR / "logs" / args.target_run,
                              breakpoints=breakpoints, commit=manifest["source_commit"])
    summary["breakpoints_sha256"] = manifest["breakpoints"]["sha256"]
    PM.write_json_exclusive(Path(run_dir) / "run-manifest.json", summary)
    errors = V.validate_result_contents(run_dir, Path(run_dir) / "tables")
    if errors:                                                           # 실패도 보존: 표·manifest 는 그대로 둔다
        raise RuntimeError(f"result content validation failed: {errors[:10]}")
    publish_results(run_dir, Path(run_dir) / "tables", summary)
    return summary


def run_report(args, run_dir):
    """저장된 예측·체결 행만으로 표를 다시 만든다. 원자료 loader 와 모델 학습은 부르지 않는다."""
    import pandas as pd
    import phase2_pipeline as PP
    import verify_phase2 as V
    breakpoints, _ = frozen_breakpoints()
    m = json.loads((Path(run_dir) / "run-manifest.json").read_text(encoding="utf-8"))
    pred = pd.read_parquet(Path(run_dir) / "predictions.parquet")
    trades = pd.read_parquet(Path(run_dir) / "trade_metrics.parquet")
    quote_excl = pd.read_csv(Path(run_dir) / "tables" / "spread-impact-results.csv", dtype={"date": str})
    quote_excl = quote_excl[quote_excl.table == "quote_exclusions"][["horizon", "reason", "n", "date"]]
    out = Path(run_dir) / f"report-{datetime.now(PM.KST).strftime('%Y%m%dT%H%M%S')}"
    sci = PP.scientific_tables(pred, Path(run_dir) / "predictions.parquet", out_dir=out / "bootstrap" / "scientific",
                               n_boot=m["n_boot"])
    tt = PP.trade_tables(trades, pred, breakpoints, out_dir=out / "bootstrap" / "qi", n_boot=m["n_boot"])
    hashes = PP.write_tables(out, sci, PP.spread_impact_results(tt, quote_excl))
    diff = {k: (v, m["table_hashes"].get(k)) for k, v in hashes.items() if v != m["table_hashes"].get(k)}
    errors = V.validate_tables(out, V.expected_dates(m["kind"]))
    (out / "report.json").write_text(PM.canonical_json({"table_hashes": hashes, "differs_from_run": diff,
                                                        "content_errors": errors}), encoding="utf-8")
    if errors:
        raise RuntimeError(f"report content validation failed: {errors[:10]}")
    return {"report_dir": out.name, "differs_from_run": diff}


def main(argv=None, *, probe=None, pipeline=None, report=None, phase2_dir=PHASE2_DIR, manifest_path=FREEZE_MANIFEST):
    args = parse_args(argv)
    probe = probe or probe_from_repo(args, phase2_dir=phase2_dir, manifest_path=manifest_path)
    phase2_dir = Path(phase2_dir)
    if args.mode == "report":
        assert_report_only_gate(probe, args.tag)
        return (report or run_report)(args, probe.run_dir)
    if args.mode == "first":
        assert_test_gate(probe, args.tag)
    else:
        assert_correction_gate(probe, args.tag)
    PA.set_access_sink(phase2_dir / "logs" / args.target_run / "access.jsonl")
    try:
        payload = marker_payload(args, probe, manifest_path)
        if args.mode == "first":
            PM.write_json_exclusive(phase2_dir / "TEST_OPENED.json", payload)          # 평가 행을 읽기 전에
        else:
            PM.write_json_exclusive(phase2_dir / f"CORRECTION_{args.target_run}.json",
                                    payload | {"reason_file": PM.relpath(args.reason_file),
                                               "reason_sha256": probe.reason_sha256})
        probe.run_dir.mkdir(parents=True)                                # 이미 있으면 실패 (덮어쓰지 않음)
        return (pipeline or run_test_pipeline)(args, probe.run_dir)
    finally:
        PA.close_access_sink()


if __name__ == "__main__":
    main()
    sys.exit(0)
