from datetime import date

from phase2_origins import build_origin_splits


def test_expanding_origin_uses_only_prior_dates():
    dates = tuple(date(2026, 9, d) for d in (1, 2, 3, 21, 22))
    splits = build_origin_splits(dates, (date(2026, 9, 21), date(2026, 9, 22)), "expanding")
    assert splits[0].train_dates == dates[:3]
    assert splits[1].train_dates == dates[:4]
    assert all(max(s.train_dates) < s.score_date for s in splits)


def test_fixed_origin_never_adds_test_dates():
    dates = tuple(date(2026, 9, d) for d in (1, 2, 3, 21, 22))
    splits = build_origin_splits(dates, (date(2026, 9, 21), date(2026, 9, 22)), "fixed")
    assert splits[0].train_dates == splits[1].train_dates == dates[:3]
