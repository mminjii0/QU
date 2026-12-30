import pytest

import dataset as D
from research_protocol import assert_stage_dates, inner_split


def test_development_stage_rejects_september_evaluation_dates():
    with pytest.raises(PermissionError, match="development stage"):
        assert_stage_dates("development", [D.TEST[0]])


def test_september_evaluation_requires_explicit_environment_gate(monkeypatch):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)
    with pytest.raises(PermissionError, match="QU_ALLOW_SEPTEMBER_EVAL"):
        assert_stage_dates("september_evaluation", D.TEST)
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")
    assert_stage_dates("september_evaluation", D.TEST)


def test_inner_split_uses_only_the_end_of_outer_training_window():
    train, val = inner_split(list("abcdefgh"), n_val=2)
    assert train == list("abcdef")
    assert val == list("gh")
    assert not set(train) & set(val)
