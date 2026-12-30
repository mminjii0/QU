"""Phase 2 동결 manifest: 환경·소스·모델·breakpoint·Phase 1 산출물·출력 hash (구현계획 Task 9).

경로는 절대 경로 대신 환경변수 이름(${REPO_ROOT}, ${QU_PROCESSED_DIR}, ${QU_RAW_DIR})과 상대 경로로만 남긴다.
평가기간(9/21~9/30) 파일은 hash 를 위해서도 열지 않는다: 입력 메타데이터는 개발일 파일과 ZIP 크기·수정 시각만.

test receipt (gate 5번): pytest 통과·실패 수, commit, 명령, 시작·종료 시각, pytest 버전, source_hashes
(git 이 추적하는 모든 *.py, tests 포함, 경로순 SHA-256).

사용: python phase2_manifest.py receipt --out docs/research/artifacts/phase2/test-receipt.json
"""
import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
KST = ZoneInfo("Asia/Seoul")
PHASE1_MANIFEST = "analysis/phase1/freeze_manifest.json"
PHASE1_ARTIFACTS = "docs/research/artifacts/phase1"
PATH_VARS = ("REPO_ROOT", "QU_PROCESSED_DIR", "QU_RAW_DIR")
LIBRARIES = ("lightgbm", "numpy", "pandas", "scipy", "sklearn")
N_BOOT = 2000


# ---------------------------------------------------------------- hash·JSON

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj) -> str:
    """key 정렬·고정 들여쓰기: 같은 내용이면 같은 바이트."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, default=_jsonable) + "\n"


def _jsonable(x):
    if hasattr(x, "item"):                                               # numpy scalar
        return x.item()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    return repr(x)


def write_json(path, obj):
    """덮어써도 되는 산출물 (개발 단계 manifest 등)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(canonical_json(obj), encoding="utf-8")


def write_json_exclusive(path, obj):
    """원자적·배타적 생성: 임시 파일을 다 쓴 뒤 os.link. 같은 이름이 있으면 FileExistsError (덮어쓰지 않음)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        f.write(canonical_json(obj))
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    return sha256_file(path)


def relpath(path, root=ROOT) -> str:
    """저장소 기준 상대 경로 (밖이면 오류: manifest 에 절대 경로를 남기지 않는다)."""
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


# ---------------------------------------------------------------- git·소스

def git(*args, root=ROOT) -> str:
    return subprocess.check_output(["git", *args], text=True, cwd=root).strip()


def tracked_python_files(root=ROOT) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=root)
    return sorted(p for p in out.decode().split("\0") if p)


def source_hashes(root=ROOT, files=None) -> dict:
    files = tracked_python_files(root) if files is None else files
    return {f: sha256_file(Path(root) / f) for f in sorted(files)}


def hash_mismatches(expected: dict, actual: dict, label: str) -> list[str]:
    out = [f"{label} changed: {k}" for k in sorted(expected.keys() & actual.keys()) if expected[k] != actual[k]]
    out += [f"{label} missing: {k}" for k in sorted(expected.keys() - actual.keys())]
    out += [f"{label} added: {k}" for k in sorted(actual.keys() - expected.keys())]
    return out


def git_state(root=ROOT) -> dict:
    return {"commit": git("rev-parse", "HEAD", root=root),
            "dirty": bool(git("status", "--porcelain", root=root))}


# ---------------------------------------------------------------- 환경·모델

def library_versions() -> dict:
    import importlib
    return {name: importlib.import_module(name).__version__ for name in LIBRARIES} | {
        "python": platform.python_version()}


def environment() -> dict:
    from phase2_config import Phase2Config
    cfg = Phase2Config()
    return {"versions": library_versions(), "platform": platform.platform(), "machine": platform.machine(),
            "device": "cpu", "n_jobs": cfg.n_jobs, "seed": cfg.seed,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def _params(est) -> dict:
    return json.loads(json.dumps(est.get_params(deep=True), default=_jsonable, sort_keys=True))


def model_spec() -> dict:
    """동결 C1 파라미터, 추정기 get_params(), clipping 경계, feature 묶음 구성."""
    from baselines import LGBM_PARAMS
    from research_features import BLOCKS, FEATURE_SETS
    from research_models import FIXED_C1, TrainQuantileClipper, make_regressor
    clip = TrainQuantileClipper()
    return {"lgbm_params": dict(LGBM_PARAMS), "fixed_c1": FIXED_C1,
            "lgbm_get_params": _params(make_regressor("lgbm", FIXED_C1["lgbm"])),
            "ridge_get_params": _params(make_regressor("ridge", FIXED_C1["ridge"])),
            "clip_quantiles": [clip.lower, clip.upper],
            "blocks": list(BLOCKS), "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()}}


def path_vars() -> dict:
    """경로는 변수 이름만 (값은 남기지 않는다). 설정 여부만 기록."""
    return {k: {"ref": f"${{{k}}}", "set": k in os.environ} for k in PATH_VARS}


def phase1_hashes(root=ROOT) -> dict:
    from freeze_manifest import verify_manifest
    root = Path(root)
    art = sorted(p for p in (root / PHASE1_ARTIFACTS).rglob("*") if p.is_file())
    return {"freeze_manifest": {"path": PHASE1_MANIFEST, "sha256": sha256_file(root / PHASE1_MANIFEST)},
            "freeze_manifest_mismatches": verify_manifest(root / PHASE1_MANIFEST),
            "artifacts": {relpath(p, root): sha256_file(p) for p in art}}


def config_spec() -> dict:
    from phase2_config import Phase2Config
    cfg = Phase2Config()
    return {"dev_start": cfg.dev_start.isoformat(), "dev_end": cfg.dev_end.isoformat(),
            "test_start": cfg.test_start.isoformat(), "test_end": cfg.test_end.isoformat(),
            "horizons": list(cfg.horizons), "primary_horizon": cfg.primary_horizon,
            "feature_sets": list(cfg.feature_sets), "targets": list(cfg.targets),
            "primary_protocol": dict(cfg.primary_protocol),
            "bootstrap": {"seed": cfg.seed, "n_boot": N_BOOT, "h1": "legacy_30m_and_date",
                          "h2_mean_block_seconds": cfg.stationary_block_seconds,
                          "h2_sensitivity_seconds": list(cfg.stationary_sensitivity_seconds)}}


# ---------------------------------------------------------------- freeze manifest

def build_freeze_manifest(*, run_id, breakpoints_path, dev_prediction_hashes, output_hashes, feature_names,
                          input_metadata, root=ROOT, state=None) -> dict:
    """Task 10 dev dry run 이 부른다. 모든 경로는 상대 경로·변수 이름.
    state: dry run 시작 때의 git 상태 (실행 중 생기는 동결 산출물 때문에 끝에서 다시 재지 않는다). 없으면 지금 상태."""
    state = state or git_state(root)
    if state["dirty"]:
        raise RuntimeError("freeze manifest requires a clean git tree (dirty=false)")
    return {"kind": "phase2_freeze_manifest", "run_id": run_id, "source_commit": state["commit"], "dirty": False,
            "created_kst": datetime.now(KST).isoformat(timespec="seconds"),
            "environment": environment(), "model": model_spec(), "feature_names": feature_names,
            "config": config_spec(), "paths": path_vars(), "phase1": phase1_hashes(root),
            "breakpoints": {"path": relpath(breakpoints_path, root), "sha256": sha256_file(breakpoints_path)},
            "source_hashes": state.get("source_hashes") or source_hashes(root), "input_metadata": input_metadata,
            "dev_prediction_hashes": dev_prediction_hashes, "output_hashes": output_hashes}


def verify_freeze_manifest(manifest: dict, root=ROOT) -> list[str]:
    """동결 이후 바뀐 것: 소스·모델·breakpoint·Phase 1 hash, 라이브러리 버전. 빈 목록이면 변경 없음."""
    root = Path(root)
    out = hash_mismatches(manifest["source_hashes"], source_hashes(root), "source")
    bp = manifest["breakpoints"]
    if not (root / bp["path"]).exists():
        out.append(f"breakpoints missing: {bp['path']}")
    elif sha256_file(root / bp["path"]) != bp["sha256"]:
        out.append(f"breakpoints changed: {bp['path']}")
    if json.loads(json.dumps(model_spec(), default=_jsonable)) != manifest["model"]:
        out.append("model spec changed")
    if library_versions() != manifest["environment"]["versions"]:
        out.append(f"library versions changed: {library_versions()} != {manifest['environment']['versions']}")
    p1 = phase1_hashes(root)
    if p1["freeze_manifest_mismatches"]:
        out.append(f"phase1 freeze manifest mismatches: {p1['freeze_manifest_mismatches']}")
    if p1["freeze_manifest"]["sha256"] != manifest["phase1"]["freeze_manifest"]["sha256"]:
        out.append("phase1 freeze manifest file changed")
    out += hash_mismatches(manifest["phase1"]["artifacts"], p1["artifacts"], "phase1 artifact")
    return out


# ---------------------------------------------------------------- test receipt

SUMMARY = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)")


def parse_pytest_summary(text: str) -> dict:
    """pytest -q 마지막 요약 줄의 수 (passed/failed/error/skipped...)."""
    lines = [l for l in text.strip().splitlines() if " in " in l and SUMMARY.search(l)]
    if not lines:
        raise ValueError("no pytest summary line")
    counts = {k: 0 for k in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}
    for n, kind in SUMMARY.findall(lines[-1]):
        counts["error" if kind.startswith("error") else kind] += int(n)
    return counts


def make_receipt(*, counts, command, started, finished, pytest_version, root=ROOT) -> dict:
    return {"kind": "phase2_test_receipt", "commit": git("rev-parse", "HEAD", root=root),
            "count": counts["passed"], "failed": counts["failed"] + counts["error"], "counts": counts,
            "command": command, "started_utc": started, "finished_utc": finished, "pytest_version": pytest_version,
            "source_hashes": source_hashes(root)}


def receipt_mismatches(receipt: dict, current_hashes: dict) -> list[str]:
    """gate 5번: 완전한 receipt (실패 0, 통과 > 0) 이고 source hash 가 지금 tree 와 정확히 같아야 한다."""
    out = []
    for key in ("count", "failed", "commit", "command", "started_utc", "finished_utc", "pytest_version",
                "source_hashes"):
        if key not in receipt:
            out.append(f"receipt incomplete: {key}")
    if out:
        return out
    if receipt["failed"] != 0 or receipt["count"] <= 0:
        out.append(f"receipt not passing: count={receipt['count']} failed={receipt['failed']}")
    return out + hash_mismatches(receipt["source_hashes"], current_hashes, "receipt source")


def run_receipt(out_path, root=ROOT):
    import pytest
    if git_state(root)["dirty"]:
        raise RuntimeError("receipt requires a clean git tree")
    command = [sys.executable, "-m", "pytest", "-q"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    proc = subprocess.run(command, cwd=root, text=True, capture_output=True)
    finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sys.stdout.write(proc.stdout[-2000:])
    counts = parse_pytest_summary(proc.stdout)
    receipt = make_receipt(counts=counts, command="python -m pytest -q", started=started, finished=finished,
                           pytest_version=pytest.__version__, root=root)
    write_json(out_path, receipt)
    return receipt


def operator_host() -> str:
    return socket.gethostname()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("receipt")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    receipt = run_receipt(a.out)
    print(f"receipt: passed={receipt['count']} failed={receipt['failed']} -> {a.out}")
    return 0 if receipt["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
