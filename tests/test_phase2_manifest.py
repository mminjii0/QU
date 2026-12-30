"""phase2_manifest: hash·JSON·receipt·freeze manifest 검증 (임시 git 저장소, 평가 파일 없음)."""
import hashlib
import json
import subprocess

import pytest

import phase2_manifest as PM
from baselines import LGBM_PARAMS


def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / "a.py").write_text("x = 1\n")
    (r / "tests").mkdir()
    (r / "tests" / "test_a.py").write_text("def test(): pass\n")
    (r / "notes.md").write_text("not python\n")
    git(r, "add", ".")
    git(r, "commit", "-qm", "init")
    return r


def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"\x00" * (3 * 1024 * 1024 + 7))
    assert PM.sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest() == PM.sha256_bytes(p.read_bytes())


def test_canonical_json_is_order_independent():
    assert PM.canonical_json({"b": 1, "a": [1, 2]}) == PM.canonical_json({"a": [1, 2], "b": 1})
    assert PM.canonical_json({"k": "반도체"}).endswith("\n") and "반도체" in PM.canonical_json({"k": "반도체"})


def test_exclusive_write_never_overwrites(tmp_path):
    p = tmp_path / "m" / "TEST_OPENED.json"
    digest = PM.write_json_exclusive(p, {"run_id": "a"})
    assert digest == PM.sha256_file(p)
    with pytest.raises(FileExistsError):
        PM.write_json_exclusive(p, {"run_id": "b"})
    assert json.loads(p.read_text())["run_id"] == "a"
    assert [q.name for q in p.parent.iterdir()] == ["TEST_OPENED.json"]  # 임시 파일 남지 않음


def test_relpath_rejects_outside_root(tmp_path):
    assert PM.relpath(PM.ROOT / "dataset.py") == "dataset.py"
    with pytest.raises(ValueError):
        PM.relpath(tmp_path / "x")


def test_source_hashes_cover_tracked_python_only_and_detect_changes(repo):
    h = PM.source_hashes(repo)
    assert list(h) == ["a.py", "tests/test_a.py"]
    assert PM.git_state(repo)["dirty"] is False
    (repo / "a.py").write_text("x = 2\n")
    (repo / "b.py").write_text("y = 1\n")
    git(repo, "add", "b.py")
    assert PM.git_state(repo)["dirty"] is True
    assert PM.hash_mismatches(h, PM.source_hashes(repo), "source") == ["source changed: a.py", "source added: b.py"]
    (repo / "tests" / "test_a.py").unlink()
    git(repo, "add", "-A")
    assert "source missing: tests/test_a.py" in PM.hash_mismatches(h, PM.source_hashes(repo), "source")


def test_untracked_file_makes_tree_dirty(repo):
    (repo / "scratch.py").write_text("")
    assert PM.git_state(repo)["dirty"] is True


def test_parse_pytest_summary():
    assert PM.parse_pytest_summary("....\n170 passed, 1 warning in 155.88s (0:02:35)\n")["passed"] == 170
    c = PM.parse_pytest_summary("F.\n1 failed, 3 passed, 2 errors in 1.0s\n")
    assert (c["failed"], c["passed"], c["error"]) == (1, 3, 2)
    with pytest.raises(ValueError):
        PM.parse_pytest_summary("collected 0 items")


def test_receipt_requires_complete_passing_and_matching_hashes(repo):
    counts = {"passed": 3, "failed": 0, "error": 0, "skipped": 0, "xfailed": 0, "xpassed": 0}
    r = PM.make_receipt(counts=counts, command="python -m pytest -q", started="s", finished="f", pytest_version="8",
                        root=repo)
    current = PM.source_hashes(repo)
    assert PM.receipt_mismatches(r, current) == []
    assert PM.receipt_mismatches({k: v for k, v in r.items() if k != "source_hashes"}, current) == [
        "receipt incomplete: source_hashes"]
    assert PM.receipt_mismatches(r | {"failed": 1}, current)[0].startswith("receipt not passing")
    assert PM.receipt_mismatches(r | {"count": 0}, current)[0].startswith("receipt not passing")
    (repo / "a.py").write_text("x = 3\n")
    assert PM.receipt_mismatches(r, PM.source_hashes(repo)) == ["receipt source changed: a.py"]


def test_model_spec_and_environment_record_frozen_settings():
    m = PM.model_spec()
    assert m["lgbm_params"] == dict(LGBM_PARAMS) and m["clip_quantiles"] == [0.001, 0.999]
    assert m["lgbm_get_params"]["n_jobs"] == 8 and m["lgbm_get_params"]["random_state"] == 0
    assert m["lgbm_get_params"]["subsample_freq"] == 1 and m["ridge_get_params"]["ridge__alpha"] == 1.0
    assert list(m["feature_sets"]) == ["M00", "M10", "M01", "M11"]
    env = PM.environment()
    assert set(env["versions"]) == {"lightgbm", "numpy", "pandas", "scipy", "sklearn", "python"}
    assert (env["device"], env["n_jobs"], env["seed"]) == ("cpu", 8, 0)
    c = PM.config_spec()
    assert (c["dev_end"], c["test_start"], c["bootstrap"]["h2_mean_block_seconds"]) == ("2026-09-18", "2026-09-21", 1800)


def _manifest(tmp_path, monkeypatch):
    bp = tmp_path / "signal-breakpoints.json"
    bp.write_text('{"x": 1}\n')
    monkeypatch.setattr(PM, "git_state", lambda root=None: {"commit": "abc", "dirty": False})
    monkeypatch.setattr(PM, "phase1_hashes", lambda root=None: {
        "freeze_manifest": {"path": PM.PHASE1_MANIFEST, "sha256": "p1"}, "freeze_manifest_mismatches": [],
        "artifacts": {"docs/research/artifacts/phase1/a.csv": "h"}})
    monkeypatch.setattr(PM, "source_hashes", lambda root=None, files=None: {"a.py": "s1"})
    return PM.build_freeze_manifest(run_id="dev-freeze-v1", breakpoints_path=bp, dev_prediction_hashes={"p": "1"},
                                    output_hashes={}, feature_names={"M00": ["dev"]},
                                    input_metadata={"processed": {"20260901.parquet": "h"}}, root=tmp_path)


def test_freeze_manifest_has_no_absolute_paths(tmp_path, monkeypatch):
    m = _manifest(tmp_path, monkeypatch)
    text = PM.canonical_json(m)
    assert str(tmp_path) not in text and str(PM.ROOT) not in text
    assert m["breakpoints"]["path"] == "signal-breakpoints.json" and m["dirty"] is False
    assert {v["ref"] for v in m["paths"].values()} == {"${REPO_ROOT}", "${QU_PROCESSED_DIR}", "${QU_RAW_DIR}"}


def test_freeze_manifest_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(PM, "git_state", lambda root=None: {"commit": "abc", "dirty": True})
    with pytest.raises(RuntimeError, match="clean"):
        PM.build_freeze_manifest(run_id="x", breakpoints_path=tmp_path / "b", dev_prediction_hashes={},
                                 output_hashes={}, feature_names={}, input_metadata={}, root=tmp_path)


def test_verify_freeze_manifest_detects_each_change(tmp_path, monkeypatch):
    m = json.loads(PM.canonical_json(_manifest(tmp_path, monkeypatch)))
    assert PM.verify_freeze_manifest(m, tmp_path) == []
    (tmp_path / "signal-breakpoints.json").write_text('{"x": 2}\n')
    assert PM.verify_freeze_manifest(m, tmp_path) == ["breakpoints changed: signal-breakpoints.json"]
    (tmp_path / "signal-breakpoints.json").write_text('{"x": 1}\n')
    monkeypatch.setattr(PM, "source_hashes", lambda root=None, files=None: {"a.py": "s2"})
    assert PM.verify_freeze_manifest(m, tmp_path) == ["source changed: a.py"]
    monkeypatch.setattr(PM, "source_hashes", lambda root=None, files=None: {"a.py": "s1"})
    assert PM.verify_freeze_manifest(m | {"model": {}}, tmp_path) == ["model spec changed"]
    env = m["environment"] | {"versions": m["environment"]["versions"] | {"lightgbm": "0"}}
    assert PM.verify_freeze_manifest(m | {"environment": env}, tmp_path)[0].startswith("library versions changed")
    p1 = m["phase1"] | {"freeze_manifest": {"path": PM.PHASE1_MANIFEST, "sha256": "other"}}
    assert PM.verify_freeze_manifest(m | {"phase1": p1}, tmp_path) == ["phase1 freeze manifest file changed"]


def test_phase1_hashes_match_frozen_manifest():
    p1 = PM.phase1_hashes()
    assert p1["freeze_manifest_mismatches"] == [] and p1["artifacts"]
