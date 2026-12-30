from freeze_manifest import build_manifest, verify_manifest, write_manifest


def test_manifest_detects_changed_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, build_manifest(tmp_path, [f]))
    assert verify_manifest(manifest) == []
    f.write_text("two", encoding="utf-8")
    assert verify_manifest(manifest) == ["a.txt"]


def test_manifest_is_stable_for_same_files(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one", encoding="utf-8")
    a, b = build_manifest(tmp_path, [f]), build_manifest(tmp_path, [f])
    assert a["files"] == b["files"]
