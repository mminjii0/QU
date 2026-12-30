"""phase2_raw_io: tmp_path 의 합성 ZIP 만 쓴다 (실제 평가 ZIP 은 읽지 않음)."""
import io
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import dataset as D
import phase2_raw_io as RIO
from phase2_access import ACCESS_LOG, FIXED, PREQUENTIAL

DEV, TEST, TEST2 = D.DEV[0], D.TEST[0], D.TEST[1]


@pytest.fixture(autouse=True)
def fresh_log():
    ACCESS_LOG.clear()
    yield
    ACCESS_LOG.clear()


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.setenv("QU_ALLOW_SEPTEMBER_EVAL", "1")


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.delenv("QU_ALLOW_SEPTEMBER_EVAL", raising=False)


def parquet_bytes(frame):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buf)
    return buf.getvalue()


def fill_frame(date, sides=("2", "1", ""), sessions=("40", "40", "10")):
    n = len(sides)
    return pd.DataFrame({
        "timestamp": pd.Timestamp(date) + pd.Timedelta("09:05:00.05") + pd.to_timedelta(np.arange(n), unit="s"),
        "symbol": np.int32(1), "board_id": ["G1"] * n, "session_id": list(sessions),
        "f_time": [f"0905{i:02d}{123456 + i:06d}" for i in range(n)],
        "f_price": 100.0 + np.arange(n), "f_quantity": np.arange(1, n + 1, dtype=np.int64), "f_side": list(sides),
        "lp_holding_quantity": np.zeros(n, dtype=np.int64)})


def quote_frame(date):
    return pd.DataFrame({
        "timestamp": pd.Timestamp(date) + pd.Timedelta("09:05:00.06") + pd.to_timedelta([0, 1], unit="s"),
        "symbol": np.int32(1), "board_id": ["G1", "G1"], "session_id": ["40", "40"],
        "q_time": ["090500000001", "090501999999"], "p_ask_1": [101.0, 102.0], "q_ask_1": [1, 1],
        "p_bid_1": [99.0, 100.0], "q_bid_1": [1, 1]})


@pytest.fixture
def raw_zip(tmp_path):
    path = tmp_path / RIO.ETF_ZIP_NAME
    with zipfile.ZipFile(path, "w") as z:
        for date in (DEV, TEST, TEST2):
            z.writestr(RIO.etf_member("Fill", date), parquet_bytes(fill_frame(date)))
            z.writestr(RIO.etf_member("Quote", date), parquet_bytes(quote_frame(date)))
        z.writestr("KODEX 반도체/Fill/KS091160/notes.parquet", b"x")
    return path


REAL_ZIPFILE = zipfile.ZipFile


class ZipSpy:
    """zipfile.ZipFile 대신: 호출되면 기록하고 진짜 ZipFile 로 넘긴다."""
    calls = []

    def __init__(self, *a, **k):
        ZipSpy.calls.append(a)
        self._z = REAL_ZIPFILE(*a, **k)

    def __enter__(self):
        return self._z

    def __exit__(self, *exc):
        self._z.close()


@pytest.fixture
def zip_spy(monkeypatch):
    ZipSpy.calls = []
    monkeypatch.setattr(RIO.zipfile, "ZipFile", ZipSpy)
    return ZipSpy


def test_development_member_is_allowed(raw_zip, zip_spy):
    data = RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Fill", DEV), stage="development", role="score")
    assert pq.read_table(io.BytesIO(data)).num_rows == 3
    assert len(zip_spy.calls) == 1
    assert ACCESS_LOG[0]["event"] == "attempt" and ACCESS_LOG[1]["allowed"] is True


def test_evaluation_member_rejected_without_unlock_and_zip_never_opened(raw_zip, zip_spy, locked):
    for stage, kw in (("development", {}), (FIXED, {}), (PREQUENTIAL, {"score_date": TEST})):
        with pytest.raises(PermissionError):
            RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Quote", TEST), stage=stage, role="score", **kw)
    assert zip_spy.calls == []
    decisions = [e for e in ACCESS_LOG if "allowed" in e]
    assert len(decisions) == 3 and not any(e["allowed"] for e in decisions)
    assert sum(e.get("event") == "attempt" for e in ACCESS_LOG) == 3


def test_future_member_rejected_even_when_unlocked(raw_zip, zip_spy, unlocked):
    with pytest.raises(PermissionError):
        RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Fill", TEST2), stage=PREQUENTIAL, role="train",
                                score_date=TEST)
    with pytest.raises(PermissionError):
        RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Fill", TEST2), stage=PREQUENTIAL, role="score",
                                score_date=TEST)
    assert zip_spy.calls == []
    RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Fill", TEST), stage=PREQUENTIAL, role="score", score_date=TEST)
    RIO.read_raw_zip_member(raw_zip, RIO.etf_member("Fill", DEV), stage=PREQUENTIAL, role="train", score_date=TEST)
    assert len(zip_spy.calls) == 2


def test_listing_is_logged_as_metadata(raw_zip):
    names = RIO.list_raw_zip_members(raw_zip, stage="development")
    assert RIO.etf_member("Fill", TEST) in names
    assert ACCESS_LOG[-1]["role"] == "metadata" and ACCESS_LOG[-1]["dates"] == []
    with pytest.raises(ValueError):
        RIO.list_raw_zip_members(raw_zip, stage="development", role="score")


def test_unparseable_member_rejected_before_opening(raw_zip, zip_spy):
    with pytest.raises(PermissionError, match="cannot parse"):
        RIO.read_raw_zip_member(raw_zip, "KODEX 반도체/Fill/KS091160/notes.parquet", stage="development",
                                role="score")
    assert zip_spy.calls == []
    assert ACCESS_LOG[-1]["event"] == "attempt"                       # 시도는 파싱 전에 기록


def test_f_side_maps_exactly_and_fails_on_unknown():
    np.testing.assert_array_equal(RIO.normalize_f_side(pd.Series(["1", "2", " 2 "])), [-1.0, 1.0, 1.0])
    for bad in (["1", "3"], ["2", ""], ["1", None]):
        with pytest.raises(ValueError, match="unknown f_side"):
            RIO.normalize_f_side(pd.Series(bad, dtype="object"))


def test_fill_loader_normalizes_schema_and_side(raw_zip):
    f = RIO.load_fill_frame(DEV, stage="development", role="score", zip_path=raw_zip)
    assert list(f.columns) == ["f_time", "recv_time", "board_id", "session_id", "trade_price", "fill_quantity",
                               "f_side", "continuous", "q"]
    assert f.f_time.iloc[0] == pd.Timestamp(DEV) + pd.Timedelta("09:05:00.123456")
    assert f.continuous.tolist() == [True, True, False]
    assert f.q.tolist()[:2] == [1, -1] and pd.isna(f.q.iloc[2])        # 비연속 체결의 "" 는 q = NA
    q = RIO.load_quote_frame(DEV, stage="development", role="score", zip_path=raw_zip)
    assert list(q.columns) == ["q_time", "recv_time", "board_id", "session_id", "bid1", "ask1"]
    assert q.q_time.iloc[1] == pd.Timestamp(DEV) + pd.Timedelta("09:05:01.999999")


def test_unknown_side_on_continuous_trade_fails(tmp_path):
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(RIO.etf_member("Fill", DEV), parquet_bytes(fill_frame(DEV, sides=("2", "", "1"),
                                                                         sessions=("40", "40", "40"))))
    with pytest.raises(ValueError, match="unknown f_side"):
        RIO.load_fill_frame(DEV, stage="development", role="score", zip_path=path)


def test_loaders_read_only_through_central_reader(raw_zip, monkeypatch):
    payload = {k: REAL_ZIPFILE(raw_zip).read(RIO.etf_member(k, DEV)) for k in ("Fill", "Quote")}
    calls = []

    def fake_reader(zip_path, member_name, *, stage, role, score_date=None):
        calls.append(member_name)
        return payload["Fill" if "/Fill/" in member_name else "Quote"]

    class NoZip:
        def __init__(self, *a, **k):
            raise AssertionError("loader opened a ZIP outside read_raw_zip_member")

    monkeypatch.setattr(RIO, "read_raw_zip_member", fake_reader)
    monkeypatch.setattr(RIO.zipfile, "ZipFile", NoZip)
    RIO.load_fill_frame(DEV, stage="development", role="score", zip_path=raw_zip)
    RIO.load_quote_frame(DEV, stage="development", role="score", zip_path=raw_zip)
    assert calls == [RIO.etf_member("Fill", DEV), RIO.etf_member("Quote", DEV)]


def test_loader_access_check_happens_before_reading(raw_zip, zip_spy, locked):
    with pytest.raises(PermissionError):
        RIO.load_fill_frame(TEST, stage="development", role="score", zip_path=raw_zip)
    assert zip_spy.calls == []
