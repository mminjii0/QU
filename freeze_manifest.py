"""Phase 1 동결 manifest: 코드·설정·입력 메타데이터·개발 산출물의 SHA-256 과 실행 설정.

큰 원자료 zip 은 전체 해시 대신 크기·수정 시각만 남긴다. verify 는 해시가 달라졌거나 없어진 파일의 상대 경로를 돌려준다.

사용: python freeze_manifest.py --out analysis/phase1/freeze_manifest.json
      python freeze_manifest.py --verify analysis/phase1/freeze_manifest.json
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
CODE = ["research_protocol.py", "dataset.py", "data_audit.py", "path_targets.py", "continuous_metrics.py",
        "research_features.py", "research_models.py", "run_research_models.py", "retrain_check.py", "verify_artifacts.py",
        "freeze_manifest.py",
        # 주 분석이 그대로 불러 쓰는 기존 코드
        "features.py", "baselines.py", "run_baselines.py", "taskb.py", "taskb_sec.py", "fv_analysis.py", "event_labels.py",
        "bootstrap_ci.py", "preprocess.py"]
TESTS = ["test_research_protocol.py", "test_dataset_split.py", "test_data_audit.py", "test_path_targets.py",
         "test_continuous_metrics.py", "test_research_features.py", "test_research_models.py",
         "test_run_research_models.py", "test_freeze_manifest.py", "test_features.py", "test_taskb_sec.py"]
INPUT_META = ["processed/meta.json", "processed/pdf_weights.csv"]
OUTPUT_GLOBS = ["analysis/phase1/fixed_c1_*.csv", "analysis/phase1/fixed_c1_*.parquet", "analysis/phase1/fixed_c1_env_*.json",
                "analysis/phase1/data_audit*", "analysis/phase1/retrain_check_*", "analysis/phase1/retrain_f0_env.json"]
ZIPS = ["KODEX 반도체.zip", "koscom_nav.zip", "KODEX반도체_선물.zip"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root, paths):
    root = Path(root).resolve()
    files = {}
    for p in sorted({Path(p).resolve() for p in paths}):
        files[p.relative_to(root).as_posix()] = {"sha256": sha256(p), "size": p.stat().st_size}
    return {"root": str(root), "files": files}


def write_manifest(path, manifest):
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


def verify_manifest(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(m["root"])
    return [rel for rel, v in m["files"].items() if not (root / rel).exists() or sha256(root / rel) != v["sha256"]]


def phase1_manifest():
    from research_models import FIXED_C1, TrainQuantileClipper
    git = lambda *a: subprocess.check_output(["git", *a], text=True, cwd=ROOT).strip()
    outputs = sorted({p for g in OUTPUT_GLOBS for p in ROOT.glob(g)})
    m = build_manifest(ROOT, [ROOT / c for c in CODE] + [ROOT / "tests" / t for t in TESTS]
                       + [ROOT / p for p in INPUT_META] + outputs)
    clip = TrainQuantileClipper()
    m |= {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
          "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
          "zips": {z: {"size": (ROOT / z).stat().st_size, "mtime": (ROOT / z).stat().st_mtime}
                   for z in ZIPS if (ROOT / z).exists()},
          "config": {"spec": "fixed_c1", "params": FIXED_C1, "horizons": [10, 30], "stride": 2,
                     "quantile_bounds": [clip.lower, clip.upper], "random_seed": FIXED_C1["lgbm"]["random_state"],
                     "device": "cpu", "target_kind": "simple"},
          "created": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")}
    return m


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--verify")
    a = p.parse_args(argv)
    if a.out:
        m = phase1_manifest()
        write_manifest(a.out, m)
        print(f"{len(m['files'])}개 파일, commit {m['git_commit'][:7]}, dirty={m['git_dirty']} → {a.out}")
        return
    changed = verify_manifest(a.verify)
    print("변경 없음" if not changed else "변경됨: " + ", ".join(changed))
    raise SystemExit(1 if changed else 0)


if __name__ == "__main__":
    main()
