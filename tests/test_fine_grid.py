"""d1/build_fine_grid.py 의 구간 규칙 점검 (원자료 없이 합성 시각으로)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d1"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_bin_label_uses_half_open_interval_ending_at_grid_point():
    from build_fine_grid import bin_label
    ts = pd.Series(pd.to_datetime(["2026-09-02 09:05:00.000", "2026-09-02 09:05:00.001", "2026-09-02 09:05:00.100", "2026-09-02 09:05:00.101"]))
    got = bin_label(ts, "100ms").tolist()
    want = pd.to_datetime(["2026-09-02 09:05:00.000", "2026-09-02 09:05:00.100", "2026-09-02 09:05:00.100", "2026-09-02 09:05:00.200"]).tolist()
    assert got == want                       # (t-Δ, t] : 정확히 t 인 이벤트는 t, 그 직후는 다음 격자점


def test_ten_fine_bins_equal_one_second_bin():
    from build_fine_grid import bin_label
    ts = pd.Series(pd.to_datetime([f"2026-09-02 09:05:0{s}.{ms:03d}" for s in (0, 1) for ms in (0, 1, 150, 999)]))
    fine = bin_label(ts, "100ms").dt.ceil("s")   # 100ms 격자점을 다시 초로 올림
    assert fine.tolist() == bin_label(ts, "1s").tolist()   # 100ms 로 묶은 뒤 초로 합치면 1초 판과 같은 구간


def test_evaluation_dates_are_rejected():
    import pytest
    from build_fine_grid import process_day_fine
    with pytest.raises(AssertionError):
        process_day_fine("20260921")
