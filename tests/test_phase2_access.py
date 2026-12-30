import pytest

import dataset as D
from phase2_access import ACCESS_LOG, assert_fixed_access, assert_prequential_access, assert_stage_dates


@pytest.fixture(autouse=True)
def fresh_log():
    ACCESS_LOG.clear()
    yield
    ACCESS_LOG.clear()


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")


def test_prequential_train_allows_only_dates_before_score_date(unlocked):
    d = D.TEST[1]
    assert_prequential_access(d, D.DEV + [D.TEST[0]], "train")
    with pytest.raises(PermissionError):
        assert_prequential_access(d, [d], "train")
    with pytest.raises(PermissionError):
        assert_prequential_access(d, [D.TEST[2]], "train")


def test_prequential_score_allows_only_the_score_date(unlocked):
    d = D.TEST[1]
    assert_prequential_access(d, [d], "score")
    for bad in ([D.TEST[0]], [D.TEST[2]], [D.DEV[-1]]):
        with pytest.raises(PermissionError):
            assert_prequential_access(d, bad, "score")


def test_every_allowed_and_rejected_attempt_is_logged(unlocked):
    d = D.TEST[2]
    assert_prequential_access(d, D.DEV, "train")
    with pytest.raises(PermissionError):
        assert_prequential_access(d, [D.TEST[3]], "train")
    assert_prequential_access(d, [d], "score")
    assert [(e["stage"], e["score_date"], e["role"], e["allowed"]) for e in ACCESS_LOG] == [
        ("september_prequential_evaluation", d, "train", True),
        ("september_prequential_evaluation", d, "train", False),
        ("september_prequential_evaluation", d, "score", True)]
    assert ACCESS_LOG[0]["dates"] == list(D.DEV)


def test_fixed_access_trains_on_development_and_scores_test_only(unlocked):
    assert_fixed_access(D.DEV, "train")
    assert_fixed_access(D.TEST, "score")
    with pytest.raises(PermissionError):
        assert_fixed_access([D.TEST[0]], "train")
    with pytest.raises(PermissionError):
        assert_fixed_access([D.DEV[0]], "score")


def test_unlock_rules(monkeypatch):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    assert_fixed_access(D.DEV, "train")                                  # fixed-origin 개발 14일 학습만: 필요 없음
    with pytest.raises(PermissionError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_fixed_access(D.TEST, "score")
    with pytest.raises(PermissionError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_prequential_access(D.TEST[0], D.DEV, "train")           # 9/21 origin 은 개발 14일만 읽어도 필요
    with pytest.raises(PermissionError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_prequential_access(D.TEST[1], [D.TEST[1]], "score")
    assert [e["allowed"] for e in ACCESS_LOG] == [True, False, False, False]
    assert [e["reason"] for e in ACCESS_LOG[1:]] == ["locked"] * 3


def test_prequential_and_fixed_stages_need_their_own_functions():
    for stage in ("september_prequential_evaluation", "september_fixed_evaluation"):
        with pytest.raises(ValueError, match="assert_"):
            assert_stage_dates(stage, D.DEV)
    assert_stage_dates("development", D.DEV)                              # Phase 1 단계는 그대로
    with pytest.raises(PermissionError):
        assert_stage_dates("development", [D.TEST[0]])


def test_unknown_role_rejected(unlocked):
    with pytest.raises(ValueError):
        assert_prequential_access(D.TEST[0], D.DEV, "peek")


def test_score_date_must_be_an_evaluation_date(unlocked):
    with pytest.raises(PermissionError):
        assert_prequential_access(D.DEV[-1], [D.DEV[-1]], "score")
    assert ACCESS_LOG[-1]["allowed"] is False


def test_assert_access_dispatches_and_logs_every_decision(unlocked):
    from phase2_access import PREQUENTIAL, assert_access
    dev, test = D.DEV[0], D.TEST[0]
    assert_access("development", [dev], "score")
    with pytest.raises(PermissionError):
        assert_access("development", [test], "score")
    with pytest.raises(PermissionError):                                   # 미래 날짜는 unlock 상태에서도 거부
        assert_access(PREQUENTIAL, [D.TEST[1]], "train", score_date=test)
    assert [e["allowed"] for e in ACCESS_LOG] == [True, False, False]
    assert ACCESS_LOG[1]["stage"] == "development" and ACCESS_LOG[1]["dates"] == [test]


def test_evaluation_dates_need_unlock_through_assert_access(monkeypatch):
    from phase2_access import FIXED, assert_access
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(PermissionError):
        assert_access(FIXED, [D.TEST[0]], "score")
    assert ACCESS_LOG[-1]["allowed"] is False and ACCESS_LOG[-1]["reason"] == "locked"


def test_metadata_and_attempt_records():
    from phase2_access import record_attempt, record_metadata_access
    record_attempt(kind="raw_zip_member", zip="a.zip", member="x")
    record_metadata_access("development", "a.zip")
    assert ACCESS_LOG[0]["event"] == "attempt"
    assert ACCESS_LOG[1]["role"] == "metadata" and ACCESS_LOG[1]["allowed"] is True
    with pytest.raises(ValueError):
        from phase2_access import assert_access
        assert_access("development", [D.DEV[0]], "metadata")              # 내용 접근에는 metadata role 이 없다


def test_access_sink_writes_and_syncs_before_decision(tmp_path, monkeypatch):
    import json
    import phase2_access as PA
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    path = tmp_path / "logs" / "run" / "access.jsonl"
    synced = []
    real_fsync = PA.os.fsync
    monkeypatch.setattr(PA.os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))
    PA.set_access_sink(path)
    try:
        PA.record_attempt(source="processed", dates=[D.TEST[0]])
        with pytest.raises(PermissionError):
            PA.assert_access("development", [D.TEST[0]], "train")
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        assert [l.get("event", "decision") for l in lines] == ["attempt", "decision"]   # 거부도 파일에
        assert lines[1]["allowed"] is False and "utc" in lines[1] and len(synced) == 2
        with pytest.raises(RuntimeError, match="already open"):
            PA.set_access_sink(tmp_path / "other.jsonl")
    finally:
        PA.close_access_sink()
    with pytest.raises(FileExistsError):                                 # 기존 로그에 이어 쓰지 않음
        PA.set_access_sink(path)
    PA.record_attempt(source="x", dates=[])                              # 끈 뒤에는 메모리에만
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
