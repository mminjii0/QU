"""방향 1 입력 데이터셋: 기존 1초 전처리(preprocess.py)와 같은 정의를 더 촘촘한 격자(기본 100ms)로 만든다.

동결 파일 preprocess.py 는 수정하지 않고, 그 함수(read_parquet, side_flow, pdf_info 등)를 가져다 쓴다.
정의는 1초 판과 같고 시간 간격만 다르다:
  - 구간 (t-Δ, t] 의 이벤트는 격자점 t 에 들어간다 (ceil). 흐름(OFI·체결 불균형·거래량·호가 수)은 합, 상태(QI·호가 폭·mid·micro·체결가)는 구간 마지막 값.
  - 이벤트가 없는 구간은 흐름 0, 상태는 직전 값. 연속매매(G1, 세션 40)만 쓴다. 격자는 09:05:00 ~ 15:20:00 (첫 5분 제외, 1초 판과 같음).
  - NAV·괴리는 1초 판과 같은 식 (mid NAV, 호가가 없으면 최근 체결가). 이상일 표시도 같다.
  - 라벨(ret_k, label_k)은 만들지 않는다 (사건·해소 라벨은 별도 단계에서 정의).
개발 날짜(≤20260918)만 처리한다. 평가 날짜는 코드에서 거부한다.
사용: QU_FINE_DIR=/경로 python d1/build_fine_grid.py [날짜 ...]   (날짜 생략 시 개발 14일 전체)
환경변수: QU_FINE_FREQ (기본 100ms), QU_FINE_DIR (기본 processed_100ms), QU_FINE_WORKERS (기본 4)
"""
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import preprocess as P  # noqa: E402
from dataset import DEV  # noqa: E402

FREQ = os.environ.get("QU_FINE_FREQ", "100ms")
OUT = Path(os.environ.get("QU_FINE_DIR", ROOT / "processed_100ms"))
WORKERS = int(os.environ.get("QU_FINE_WORKERS", "4"))
DEV_LAST = "20260918"
LEVELS = P.LEVELS
FLOW_COLS = [f"ofi_{i}" for i in range(1, LEVELS + 1)] + ["n_quote", "trade_imb", "volume"]


def bin_label(ts: pd.Series, freq: str = FREQ) -> pd.Series:
    """이벤트 시각 → 격자점. 구간 (t-Δ, t] 의 이벤트는 t 로 간다 (정확히 t 인 이벤트도 t)."""
    return ts.dt.ceil(freq)


def asset_features_fine(z, tk, date, grid, is_etf):
    """preprocess.asset_features 와 같은 정의, 간격만 FREQ. 'mid'(구간 평균 mid)는 NAV·괴리에 쓰이지 않아 만들지 않는다."""
    qname = f"KODEX 반도체/Quote/KS{tk}/{date}.parquet"
    if qname not in z.NameToInfo:
        return None
    cols = ["timestamp", "board_id", "session_id"]
    for i in range(1, LEVELS + 1):
        cols += [f"p_ask_{i}", f"q_ask_{i}", f"p_bid_{i}", f"q_bid_{i}"]
    if is_etf:
        cols += ["q_ask_1_lp", "q_bid_1_lp"]
    q = P.read_parquet(z, qname, cols)
    g1 = q[q.board_id == "G1"].sort_values("timestamp", kind="stable")
    session = g1.groupby(bin_label(g1.timestamp)).session_id.last()
    g1 = g1.assign(n_non40=(g1.session_id != "40").cumsum())
    q = g1[g1.session_id == "40"]
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)].reset_index(drop=True)
    resume = (q.n_non40.diff() > 0).to_numpy()
    sec = bin_label(q.timestamp)

    f = pd.DataFrame({"sec": sec})
    for i in range(1, LEVELS + 1):
        of = (P.side_flow(q[f"p_bid_{i}"].to_numpy(float), q[f"q_bid_{i}"].to_numpy(float), True)
              - P.side_flow(q[f"p_ask_{i}"].to_numpy(float), q[f"q_ask_{i}"].to_numpy(float), False))
        of[resume] = 0.0
        f[f"ofi_{i}"] = of
    mid = (q.p_ask_1 + q.p_bid_1) / 2
    qa, qb = q.q_ask_1.astype(float), q.q_bid_1.astype(float)
    f["qi"] = (qb - qa) / (qb + qa).replace(0, np.nan)
    f["spread_bps"] = (q.p_ask_1 - q.p_bid_1) / mid * 1e4
    if is_etf:
        f["lp_share"] = (q.q_ask_1_lp + q.q_bid_1_lp) / (qa + qb).replace(0, np.nan)
    f["mid_last"] = mid
    f["micro"] = (q.p_ask_1 * qb + q.p_bid_1 * qa) / (qb + qa).replace(0, np.nan)

    g = f.groupby("sec")
    flows = g[[f"ofi_{i}" for i in range(1, LEVELS + 1)]].sum()
    levels = g[[c for c in ["qi", "spread_bps", "lp_share", "mid_last", "micro"] if c in f]].last()
    n_quote = g.size().rename("n_quote")

    t = P.read_parquet(z, f"KODEX 반도체/Fill/KS{tk}/{date}.parquet",
                       ["timestamp", "board_id", "session_id", "f_price", "f_quantity", "f_side"])
    t = t[t.session_id.isin(["10", "40", "50"]) & (t.board_id == "G1")].sort_values("timestamp", kind="stable")
    cont = t.session_id == "40"
    signed = np.where(t.f_side == "2", t.f_quantity, np.where(t.f_side == "1", -t.f_quantity, 0))
    tg = pd.DataFrame({"sec": bin_label(t.timestamp), "trade_imb": np.where(cont, signed, 0),
                       "volume": np.where(cont, t.f_quantity, 0), "last": t.f_price}).groupby("sec")
    trades = pd.concat([tg[["trade_imb", "volume"]].sum(), tg["last"].last()], axis=1)

    out = pd.concat([flows, levels, n_quote, trades], axis=1)
    out = out.reindex(out.index.union(grid))
    out[FLOW_COLS] = out[FLOW_COLS].fillna(0)
    out = out.ffill()
    out = out.reindex(grid)
    state = session.reindex(session.index.union(grid)).ffill().reindex(grid)
    out["halted"] = (state.notna() & (state != "40")).astype(int)
    out.loc[out.halted == 1, ["mid_last", "micro"]] = np.nan
    return out


def _is_price_col(c: str) -> bool:
    return c.startswith("nav") or c == "premium_bps" or c.endswith(("mid_last", "micro", "_last"))


def process_day_fine(date):
    assert date in DEV and date <= DEV_LAST, f"평가 구간 접근 금지: {date}"
    z = zipfile.ZipFile(P.LOB_ZIP)
    d = pd.Timestamp(date)
    grid = pd.date_range(d + pd.Timedelta(P.GRID_START), d + pd.Timedelta(P.GRID_END), freq=FREQ)
    tickers = sorted({n.split("/")[2][2:] for n in z.namelist() if "/Quote/KS" in n and n.endswith(".parquet")})

    nz = zipfile.ZipFile(P.NAV_ZIP)
    kn = P.read_parquet(nz, f"koscom_nav/{date}.parquet", ["timestamp", "info_distribution_time", "nav", "previous_nav"])
    prev_nav = kn.previous_nav.iloc[0] / 100
    kn = kn[kn.info_distribution_time.str.isdigit()]
    kn = kn.groupby(bin_label(kn.timestamp)).nav.last() / 100

    pdf = P.pdf_info(z, date, prev_nav)
    w = pdf["w"]
    etf = asset_features_fine(z, P.ETF, date, grid, is_etf=True)
    parts = [etf.add_prefix("etf_")]
    for tk in tickers:
        if tk == P.ETF:
            continue
        a = asset_features_fine(z, tk, date, grid, is_etf=False)
        if a is None:
            a = pd.DataFrame(0.0, index=grid, columns=[c for c in etf.columns if c != "lp_share"])
            a[["qi", "spread_bps", "last", "mid_last", "micro"]] = np.nan
        a["w"] = w.get(tk, 0.0)
        parts.append(a.add_prefix(f"{tk}_"))
    df = pd.concat(parts, axis=1)

    def fair_value(price_col):
        value = pd.Series(pdf["cash"], index=grid)
        for tk, sh in pdf["shares"].items():
            last = df[f"{tk}_last"].fillna(pdf["base"][tk])
            p = last if price_col == "last" else df[f"{tk}_{price_col}"]
            value += sh * p.fillna(last)
        return value / pdf["cu"]

    df["nav"] = fair_value("last")
    df["nav_mid"] = fair_value("mid_last")
    df["nav_micro"] = fair_value("micro")
    df["nav_koscom"] = kn.reindex(kn.index.union(grid)).ffill().reindex(grid)
    df["premium_bps"] = (df.etf_mid_last / df.nav_mid - 1) * 1e4
    df["micro_mid_bps"] = (df.nav_micro / df.nav_mid - 1) * 1e4
    df["cu"] = pdf["cu"]
    prev = P.prev_pdf(z, nz, date)
    df["anomaly_day"] = int(prev is not None and (set(prev["shares"]) != set(pdf["shares"]) or prev["cu"] != pdf["cu"]))

    for c in df.columns:                     # 가격·NAV·괴리는 float64 유지(1초 판과 값이 같아야 함), 나머지는 float32
        if not _is_price_col(c):
            df[c] = df[c].astype("float32")
    df.index.name = "time"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{date}.parquet")
    return date, len(df), df.shape[1]


def main(argv):
    dates = argv or list(DEV)
    for d in dates:
        assert d in DEV and d <= DEV_LAST, f"평가 구간 접근 금지: {d}"
    meta = {"freq": FREQ, "grid": [P.GRID_START, P.GRID_END], "interval": "(t-freq, t]", "ofi_variant": P.OFI_VARIANT,
            "dates": dates, "labels": "없음 (사건·해소 라벨은 별도 단계)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if WORKERS <= 1 or len(dates) == 1:
        results = [process_day_fine(d) for d in dates]
    else:
        with ProcessPoolExecutor(WORKERS) as ex:
            results = list(ex.map(process_day_fine, dates))
    for date, n, ncol in results:
        print(f"{date}: {n} rows x {ncol} cols", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
