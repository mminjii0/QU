"""Phase 2 중앙 raw-ZIP I/O (구현계획 Task 7 구현 명확화). 접근 정책은 phase2_access, 이 모듈은 실제 파일 I/O 만 맡는다.

member 읽기 순서 (반드시):
  1. ZIP/member 접근 시도 기록 (phase2_access.record_attempt)
  2. member 이름에서 날짜 파싱 (…/YYYYMMDD.parquet, 파싱할 수 없으면 거부)
  3. Phase 2 접근 검사 (phase2_access.assert_access: 판정도 기록)
  4. 허용된 경우에만 ZIP 을 열고 읽기
  5. schema 와 f_side 정규화 (load_fill_frame, load_quote_frame)
ZIP 목록 조회는 내용을 읽지 않는 metadata 접근으로 기록한다 (role="metadata").

시각: 정렬·비교는 거래소 시각 f_time·q_time (HHMMSSffffff 문자열 + 날짜, 마이크로초). 수신 시각 timestamp 는 recv_time 으로 감사용.
연속매매: Phase 1 규칙 board_id = G1, session_id = 40. f_side 는 연속매매 체결에서만 엄격하게 변환한다
("1" → −1 매도 주도, "2" → +1 매수 주도, 그 밖의 값이 있으면 값과 개수를 보이고 실패). 비연속 체결은 q = NA.
경로: ${QU_RAW_DIR} (없으면 저장소 루트).
"""
import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import dataset as D
import phase2_access as PA
from preprocess import ETF

ETF_ZIP_NAME = "KODEX 반도체.zip"
MEMBER_DATE = re.compile(r"/(\d{8})\.parquet$")
CONTINUOUS_BOARD, CONTINUOUS_SESSION = "G1", "40"
FILL_COLUMNS = ["timestamp", "board_id", "session_id", "f_time", "f_price", "f_quantity", "f_side"]
QUOTE_COLUMNS = ["timestamp", "board_id", "session_id", "q_time", "p_bid_1", "p_ask_1"]
SIDE = {"1": -1, "2": 1}


def raw_dir() -> Path:
    return Path(os.environ.get("QU_RAW_DIR", D.ROOT))


def etf_zip_path() -> Path:
    return raw_dir() / ETF_ZIP_NAME


def etf_member(kind: str, date: str) -> str:
    if kind not in ("Fill", "Quote"):
        raise ValueError(f"unknown member kind: {kind}")
    return f"KODEX 반도체/{kind}/KS{ETF}/{date}.parquet"


def member_date(member_name: str) -> str:
    m = MEMBER_DATE.search(member_name)
    if not m:
        raise PermissionError(f"cannot parse a date from ZIP member: {member_name!r}")
    return m.group(1)


def list_raw_zip_members(zip_path, *, stage, role="metadata", score_date=None) -> tuple[str, ...]:
    if role != PA.METADATA:
        raise ValueError("listing a ZIP is metadata access: role must be 'metadata'")
    PA.record_attempt(kind="raw_zip_list", zip=Path(zip_path).name, stage=stage, role=role, score_date=score_date)
    PA.record_metadata_access(stage, Path(zip_path).name)
    with zipfile.ZipFile(zip_path) as z:
        return tuple(z.namelist())


def read_raw_zip_member(zip_path, member_name, *, stage, role, score_date=None) -> bytes:
    PA.record_attempt(kind="raw_zip_member", zip=Path(zip_path).name, member=member_name, stage=stage, role=role,
                      score_date=score_date)
    date = member_date(member_name)
    PA.assert_access(stage, [date], role, score_date)
    with zipfile.ZipFile(zip_path) as z:
        return z.read(member_name)


def exchange_time(date: str, hhmmssffffff) -> pd.Series:
    s = pd.Series(hhmmssffffff, dtype="string").str.strip()
    if not s.str.fullmatch(r"\d{12}").all():
        bad = s[~s.str.fullmatch(r"\d{12}").fillna(False)].head(5).tolist()
        raise ValueError(f"exchange time must be HHMMSSffffff: {bad}")
    return pd.to_datetime(date + s, format="%Y%m%d%H%M%S%f").astype("datetime64[us]")


def normalize_f_side(side) -> np.ndarray:
    """f_side 문자열 → q (−1 매도 주도, +1 매수 주도). 매핑되지 않는 값이 하나라도 있으면 값과 개수를 보이고 실패한다."""
    s = pd.Series(side).astype("string").str.strip()
    q = s.map(SIDE)
    if q.isna().any():
        bad = s[q.isna()].value_counts(dropna=False).to_dict()
        raise ValueError(f"unknown f_side values: {bad}")
    return q.to_numpy(dtype=float)


def is_continuous(frame: pd.DataFrame) -> np.ndarray:
    return ((frame["board_id"] == CONTINUOUS_BOARD) & (frame["session_id"] == CONTINUOUS_SESSION)).to_numpy()


def _read_frame(kind, date, columns, *, stage, role, score_date, zip_path):
    raw = read_raw_zip_member(zip_path or etf_zip_path(), etf_member(kind, date), stage=stage, role=role,
                              score_date=score_date)
    return pq.read_table(io.BytesIO(raw), columns=columns).to_pandas()


def load_fill_frame(date, *, stage, role, score_date=None, zip_path=None) -> pd.DataFrame:
    t = _read_frame("Fill", date, FILL_COLUMNS, stage=stage, role=role, score_date=score_date, zip_path=zip_path)
    out = pd.DataFrame({"f_time": exchange_time(date, t.f_time), "recv_time": t.timestamp.to_numpy(),
                        "board_id": t.board_id.astype("string"), "session_id": t.session_id.astype("string"),
                        "trade_price": t.f_price.to_numpy(float), "fill_quantity": t.f_quantity.to_numpy(),
                        "f_side": t.f_side.astype("string").str.strip()})
    cont = is_continuous(out)
    q = pd.array([pd.NA] * len(out), dtype="Int8")
    q[cont] = normalize_f_side(out.loc[cont, "f_side"]).astype(int)
    out["continuous"], out["q"] = cont, q
    return out.sort_values("f_time", kind="stable").reset_index(drop=True)


def load_quote_frame(date, *, stage, role, score_date=None, zip_path=None) -> pd.DataFrame:
    t = _read_frame("Quote", date, QUOTE_COLUMNS, stage=stage, role=role, score_date=score_date, zip_path=zip_path)
    out = pd.DataFrame({"q_time": exchange_time(date, t.q_time), "recv_time": t.timestamp.to_numpy(),
                        "board_id": t.board_id.astype("string"), "session_id": t.session_id.astype("string"),
                        "bid1": t.p_bid_1.to_numpy(float), "ask1": t.p_ask_1.to_numpy(float)})
    return out.sort_values("q_time", kind="stable").reset_index(drop=True)
