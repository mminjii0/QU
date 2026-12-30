"""구성종목 주식선물 + KOSPI200 지수선물 전처리 (현물 preprocess.py 와 같은 규칙).

Lee et al. (ICAIF'25) 4.1~4.2절 방식:
  - 정규장(G1) 연속매매(session 40)만, 최우선가 없음·역전 호가 제거
  - 호가 이벤트 단위 OFI(1~5호가, 논문 식 2·3)를 1초 구간 (t-1, t] 로 합산. 첫 이벤트·빈 단계·연속매매 재개 첫 이벤트는 0
  - mid = (ask1 + bid1)/2 의 1초 평균 (논문), 상태 값은 구간 끝 값, 틱 없으면 직전 값 유지
선물에만 있는 정보: 주문 건수 불균형 oqi(1호가 건수). q_*_all / o_*_all 컬럼은 이름과 달리 가격 수준·누적값처럼
보여(9/11 삼성전자선물 q_ask_all ≈ 257,500) 의미를 확인할 수 없어 쓰지 않는다.
주식선물은 같은 1초의 현물 구간 끝 mid 와의 베이시스 basis_bps 를 붙인다 (수준은 만기 교체로 바뀌므로 변화로 쓸 것).
만기: 매월 둘째 목요일을 만기일로 보고, 만기 다음 거래일을 근월물 교체일(fut_roll_day)로 표시한다 (9월: 9/10 만기, 9/11 교체).
이 파일의 값은 하루 안의 과거 정보만으로 계산된다.

사용: python preprocess_futures.py  → processed_futures/YYYYMMDD.parquet (QU_FUTURES_DIR 로 변경 가능)
"""
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from preprocess import GRID_END, GRID_START, LEVELS, side_flow

ROOT = Path(__file__).resolve().parent
FUT_ZIP = ROOT / "KODEX반도체_선물.zip"
SPOT_DIR = Path(os.environ.get("QU_PROCESSED_DIR", ROOT / "processed"))
OUT = Path(os.environ.get("QU_FUTURES_DIR", ROOT / "processed_futures"))
BASE = "KODEX반도체_선물"
INDEX_FUT = "KS200F"
WORKERS = 2          # KOSPI200 선물 호가가 하루 약 190만 건이라 메모리를 위해 2개만 동시 처리

FLOW_COLS = [f"ofi_{i}" for i in range(1, LEVELS + 1)] + ["n_quote", "trade_imb", "volume"]


def prefix(tk):
    """KS005930F → '005930F_', KS200F → 'k200f_'."""
    return "k200f_" if tk == INDEX_FUT else f"{tk[2:8]}F_"


def expiry_and_roll(dates):
    """둘째 목요일(만기일)과 그다음 거래일(교체일)을 데이터의 거래일 목록에서 찾는다."""
    ds = pd.to_datetime(sorted(dates))
    expiry, roll = set(), set()
    for (y, m), _ in pd.Series(ds, index=ds).groupby([ds.year, ds.month]):
        thursdays = pd.date_range(f"{y}-{m:02d}-01", periods=31, freq="D")
        thursdays = thursdays[(thursdays.month == m) & (thursdays.weekday == 3)]
        exp = thursdays[1]
        if exp in ds:
            expiry.add(exp.strftime("%Y%m%d"))
        after = ds[ds > exp]
        if len(after) and after[0].month == m:
            roll.add(after[0].strftime("%Y%m%d"))
    return expiry, roll


def build_features(q, t, grid):
    """호가 q·체결 t (G1, 시각 정렬 전 원자료) → 1초 격자 feature. 순수 함수 (테스트 대상)."""
    q = q[q.board_id == "G1"].sort_values("timestamp", kind="stable")
    session = q.groupby(q.timestamp.dt.ceil("s")).session_id.last()
    q = q.assign(n_non40=(q.session_id != "40").cumsum())
    q = q[(q.session_id == "40") & (q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)].reset_index(drop=True)
    resume = (q.n_non40.diff() > 0).to_numpy()

    f = pd.DataFrame({"sec": q.timestamp.dt.ceil("s")})
    for i in range(1, LEVELS + 1):
        of = (side_flow(q[f"p_bid_{i}"].to_numpy(float), q[f"q_bid_{i}"].to_numpy(float), True)
              - side_flow(q[f"p_ask_{i}"].to_numpy(float), q[f"q_ask_{i}"].to_numpy(float), False))
        of[resume] = 0.0
        f[f"ofi_{i}"] = of
    qa, qb = q.q_ask_1.astype(float), q.q_bid_1.astype(float)
    oa, ob = q.o_ask_1.astype(float), q.o_bid_1.astype(float)
    f["mid"] = (q.p_ask_1 + q.p_bid_1) / 2
    f["mid_last"] = f["mid"]
    f["qi"] = (qb - qa) / (qb + qa).replace(0, np.nan)
    f["oqi"] = (ob - oa) / (ob + oa).replace(0, np.nan)
    f["spread_bps"] = (q.p_ask_1 - q.p_bid_1) / f["mid"] * 1e4
    f["micro"] = (q.p_ask_1 * qb + q.p_bid_1 * qa) / (qb + qa).replace(0, np.nan)

    g = f.groupby("sec")
    flows = g[[f"ofi_{i}" for i in range(1, LEVELS + 1)]].sum()
    states = g[["mid_last", "qi", "oqi", "spread_bps", "micro"]].last()

    t = t[(t.board_id == "G1") & (t.session_id == "40")].sort_values("timestamp", kind="stable")
    signed = np.where(t.f_side == "2", t.f_quantity, np.where(t.f_side == "1", -t.f_quantity, 0))
    tg = pd.DataFrame({"sec": t.timestamp.dt.ceil("s"), "trade_imb": signed,
                       "volume": t.f_quantity, "last": t.f_price}).groupby("sec")
    trades = pd.concat([tg[["trade_imb", "volume"]].sum(), tg["last"].last()], axis=1)

    out = pd.concat([flows, g["mid"].mean(), states, g.size().rename("n_quote"), trades], axis=1)
    out = out.reindex(out.index.union(grid))
    out[FLOW_COLS] = out[FLOW_COLS].fillna(0)
    out = out.ffill().reindex(grid)
    state = session.reindex(session.index.union(grid)).ffill().reindex(grid)
    out["halted"] = (state.notna() & (state != "40")).astype(int)
    out.loc[out.halted == 1, ["mid_last", "micro"]] = np.nan
    return out


def read(z, kind, tk, date, cols):
    name = f"{BASE}/{kind}/{tk}/{date}.parquet"
    if name not in z.NameToInfo:
        return None
    return pq.read_table(io.BytesIO(z.read(name)), columns=cols).to_pandas()


def futures_tickers(z):
    return sorted({n.split("/")[2] for n in z.namelist() if "/DerivativesQuote/" in n and n.endswith(".parquet")})


def process_day(date):
    z = zipfile.ZipFile(FUT_ZIP)
    d = pd.Timestamp(date)
    grid = pd.date_range(d + pd.Timedelta(GRID_START), d + pd.Timedelta(GRID_END), freq="s")
    qcols = ["timestamp", "board_id", "session_id"]
    for i in range(1, LEVELS + 1):
        qcols += [f"p_ask_{i}", f"q_ask_{i}", f"p_bid_{i}", f"q_bid_{i}"]
    qcols += ["o_ask_1", "o_bid_1"]
    tcols = ["timestamp", "board_id", "session_id", "f_price", "f_quantity", "f_side"]

    tickers = futures_tickers(z)
    stock_codes = [tk[2:8] for tk in tickers if tk != INDEX_FUT]
    spot = pd.read_parquet(SPOT_DIR / f"{date}.parquet", columns=[f"{c}_mid_last" for c in stock_codes])
    parts, missing = [], []
    for tk in tickers:
        q, t = read(z, "DerivativesQuote", tk, date, qcols), read(z, "DerivativesFill", tk, date, tcols)
        if q is None:                       # 그날 선물 데이터 없음 (예: 9/14 이전 일부 종목)
            a = pd.DataFrame(np.nan, index=grid, columns=["mid", "mid_last", "qi", "oqi",
                                                          "spread_bps", "micro", "last"] + FLOW_COLS)
            a[FLOW_COLS] = 0.0
            a["halted"] = 1
            missing.append(tk)
        else:
            if t is None:                   # 호가는 있는데 체결이 하나도 없던 날 (예: 하나마이크론 선물 일부 날짜)
                t = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[us]"), "board_id": pd.Series(dtype=object),
                                  "session_id": pd.Series(dtype=object), "f_price": pd.Series(dtype=float),
                                  "f_quantity": pd.Series(dtype="int64"), "f_side": pd.Series(dtype=object)})
            a = build_features(q, t, grid)
        if tk != INDEX_FUT:
            a["basis_bps"] = (a.mid_last / spot[f"{tk[2:8]}_mid_last"] - 1) * 1e4
        parts.append(a.add_prefix(prefix(tk)))
    df = pd.concat(parts, axis=1)
    expiry, roll = expiry_and_roll(sorted({n[-16:-8] for n in z.namelist()
                                           if f"/DerivativesQuote/{INDEX_FUT}/" in n and n.endswith(".parquet")}))
    df["fut_expiry_day"] = int(date in expiry)
    df["fut_roll_day"] = int(date in roll)
    df.index.name = "time"
    OUT.mkdir(exist_ok=True)
    df.to_parquet(OUT / f"{date}.parquet")
    return date, len(df), len(tickers), missing


def main():
    z = zipfile.ZipFile(FUT_ZIP)
    dates = sorted({n[-16:-8] for n in z.namelist() if f"/DerivativesQuote/{INDEX_FUT}/" in n and n.endswith(".parquet")})
    with ProcessPoolExecutor(WORKERS) as ex:
        for date, n, k, missing in ex.map(process_day, dates):
            print(f"{date}: {n} rows, {k} futures, 없음 {missing}", flush=True)
    expiry, roll = expiry_and_roll(dates)
    print("만기일:", sorted(expiry), "교체일:", sorted(roll))


if __name__ == "__main__":
    main()
