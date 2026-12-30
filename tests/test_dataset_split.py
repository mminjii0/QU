from dataset import DEV, TEST, TRAIN, VAL, WALK_FORWARD


def test_split_pinned():
    assert TRAIN[0] == "20260901" and TRAIN[-1] == "20260915"
    assert VAL == ["20260916", "20260917", "20260918"]
    assert TEST[0] == "20260921" and TEST[-1] == "20260930"
    assert DEV == TRAIN + VAL


def test_test_dates_never_in_walk_forward():
    for f in WALK_FORWARD:
        assert not set(TEST) & (set(f["train"]) | set(f["val"]))


def test_load_days_guards_before_file_io():
    import pytest
    import dataset as D
    with pytest.raises(PermissionError):
        D.load_days([D.TEST[0]])
