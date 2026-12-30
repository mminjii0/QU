"""KODEX 반도체 ETF + 구성종목 LOB 전처리.

Lee et al. (ICAIF'25) "From Constituents to Index" 4.1~4.2절 방식을 따른다.
  - 정규장 연속매매 구간만 사용, 비정상 호가 제거
  - 호가 이벤트 단위 OFI(1~5호가)를 1초 구간 (t-1, t] 로 합산
  - mid-price = (ask1 + bid1)/2 를 1초 구간 평균, 틱 없으면 직전 값 유지
  - 라벨: k초 뒤 평균 mid 수익률, δ=2bp, 0=하락 1=보합 2=상승
  - 분할·정규화·클래스 가중치는 dataset.py (학습 구간 기준값만 사용)
예측 대상은 논문의 KOSPI200 선물 대신 KODEX 반도체 ETF(091160).
추가로 직접 계산 NAV(체결가 / mid / micro), 괴리(ETF 구간 끝 mid vs mid NAV), QI, 체결 불균형, LP 비중을 만든다.
KOSCOM iNAV 는 2초 주기에 약 2초 늦어서 비교용(nav_koscom)으로만 남긴다.
이 파일의 값은 하루 안의 과거 정보만으로 계산된다 (라벨 ret_/label_ 만 미래 참조).

사용: python preprocess.py   (zip 두 개가 같은 폴더에 있어야 함)
"""
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
LOB_ZIP = ROOT / "KODEX 반도체.zip"
NAV_ZIP = ROOT / "koscom_nav.zip"
OUT = Path(os.environ.get("QU_PROCESSED_DIR", ROOT / "processed"))

ETF = "091160"
LEVELS = 5
HORIZONS = (5, 10, 30, 60)          # 초
DELTA = 0.0002                       # 2bp
GRID_START, GRID_END = "09:05:00", "15:20:00"   # 연속매매 구간 (장 초반 5분 제외 ~ 종가 동시호가 전)
# 분할(학습/검증/테스트)과 학습 구간 기준값은 dataset.py 에서 관리
# 논문 식 (2)(3): 최우선가가 불리하게 움직이면 0. "cont" 로 바꾸면 Cont et al.(2014) 원식 (-q_{n-1}).
OFI_VARIANT = os.environ.get("QU_OFI_VARIANT", "paper")
assert OFI_VARIANT in {"paper", "cont"}, OFI_VARIANT
WORKERS = 4


def read_parquet(z, name, columns):
    return pq.read_table(io.BytesIO(z.read(name)), columns=columns).to_pandas()


def side_flow(p, q, bid):
    """한 호가 단계의 이벤트별 order flow (논문 식 2, 3)."""
    dp = np.diff(p, prepend=np.nan)
    dq = np.diff(q, prepend=np.nan)
    better = dp > 0 if bid else dp < 0
    worse = dp < 0 if bid else dp > 0
    worse_val = 0.0 if OFI_VARIANT == "paper" else -np.roll(q, 1)
    of = np.where(better, q, np.where(worse, worse_val, dq))
    of[0] = 0.0
    # 그 단계가 비어 있던(가격 0) 이벤트 전후는 의미 없는 흐름이므로 0
    empty = (p == 0) | (np.roll(p, 1) == 0)
    empty[0] = True
    of[empty] = 0.0
    return of


def asset_features(z, tk, date, grid, is_etf):
    """한 종목·하루치 호가/체결 → 1초 그리드 feature."""
    qname = f"KODEX 반도체/Quote/KS{tk}/{date}.parquet"
    if qname not in z.NameToInfo:
        return None
    cols = ["timestamp", "board_id", "session_id"]
    for i in range(1, LEVELS + 1):
        cols += [f"p_ask_{i}", f"q_ask_{i}", f"p_bid_{i}", f"q_bid_{i}"]
    if is_etf:
        cols += ["q_ask_1_lp", "q_bid_1_lp"]
    q = read_parquet(z, qname, cols)
    # 초별 매매 상태 (VI 단일가 등 연속매매가 아닌 구간 표시용)
    g1 = q[q.board_id == "G1"].sort_values("timestamp", kind="stable")
    session = g1.groupby(g1.timestamp.dt.ceil("s")).session_id.last()
    g1 = g1.assign(n_non40=(g1.session_id != "40").cumsum())
    q = g1[g1.session_id == "40"]
    # 비정상 호가 제거: 최우선가 없음 또는 역전/동일
    q = q[(q.p_ask_1 > 0) & (q.p_bid_1 > 0) & (q.p_ask_1 > q.p_bid_1)].reset_index(drop=True)
    # 직전 연속매매 호가와의 사이에 VI 등 다른 세션이 있었으면 재개 첫 이벤트 → 흐름 비교 불가
    resume = (q.n_non40.diff() > 0).to_numpy()
    sec = q.timestamp.dt.ceil("s")          # 구간 (t-1, t] → t

    f = pd.DataFrame({"sec": sec})
    for i in range(1, LEVELS + 1):
        of = (side_flow(q[f"p_bid_{i}"].to_numpy(float), q[f"q_bid_{i}"].to_numpy(float), True)
              - side_flow(q[f"p_ask_{i}"].to_numpy(float), q[f"q_ask_{i}"].to_numpy(float), False))
        of[resume] = 0.0
        f[f"ofi_{i}"] = of
    f["mid"] = (q.p_ask_1 + q.p_bid_1) / 2
    qa, qb = q.q_ask_1.astype(float), q.q_bid_1.astype(float)
    f["qi"] = (qb - qa) / (qb + qa).replace(0, np.nan)
    f["spread_bps"] = (q.p_ask_1 - q.p_bid_1) / f["mid"] * 1e4
    if is_etf:
        f["lp_share"] = (q.q_ask_1_lp + q.q_bid_1_lp) / (qa + qb).replace(0, np.nan)
    # FV 계산용 구간 끝 시점 가격: mid, micro-price(반대편 잔량 가중)
    f["mid_last"] = f["mid"]
    f["micro"] = (q.p_ask_1 * qb + q.p_bid_1 * qa) / (qb + qa).replace(0, np.nan)

    g = f.groupby("sec")
    flows = g[[f"ofi_{i}" for i in range(1, LEVELS + 1)]].sum()
    levels = g[[c for c in ["qi", "spread_bps", "lp_share", "mid_last", "micro"] if c in f]].last()   # 구간 끝 시점 상태
    n_quote = g.size().rename("n_quote")

    # 체결: 매수주도(2) - 매도주도(1) 수량, 최근 체결가
    t = read_parquet(z, f"KODEX 반도체/Fill/KS{tk}/{date}.parquet",
                     ["timestamp", "board_id", "session_id", "f_price", "f_quantity", "f_side"])
    t = t[t.session_id.isin(["10", "40", "50"]) & (t.board_id == "G1")].sort_values("timestamp", kind="stable")
    # 최근 체결가는 시가 단일가(10)·VI 단일가(50) 체결 포함, 체결 불균형·거래량은 연속매매(40)만
    cont = t.session_id == "40"
    signed = np.where(t.f_side == "2", t.f_quantity, np.where(t.f_side == "1", -t.f_quantity, 0))
    tg = pd.DataFrame({"sec": t.timestamp.dt.ceil("s"), "trade_imb": np.where(cont, signed, 0),
                       "volume": np.where(cont, t.f_quantity, 0), "last": t.f_price}).groupby("sec")
    trades = pd.concat([tg[["trade_imb", "volume"]].sum(), tg["last"].last()], axis=1)

    # 호가 변경이 없던 초의 체결도 남도록 합집합으로 결합
    out = pd.concat([flows, g["mid"].mean(), levels, n_quote, trades], axis=1)
    out = out.reindex(out.index.union(grid))
    flow_cols = [f"ofi_{i}" for i in range(1, LEVELS + 1)] + ["n_quote", "trade_imb", "volume"]
    out[flow_cols] = out[flow_cols].fillna(0)
    out = out.ffill()                       # 틱 없는 초는 직전 상태 유지 (논문 4.2)
    out = out.reindex(grid)
    # 연속매매가 아닌 시점(VI 등)은 호가 없음 → FV 계산 시 최근 체결가로 대체되도록 비움
    state = session.reindex(session.index.union(grid)).ffill().reindex(grid)
    out["halted"] = (state.notna() & (state != "40")).astype(int)
    out.loc[out.halted == 1, ["mid_last", "micro"]] = np.nan
    return out


def pdf_info(z, date, prev_nav):
    """그날 master 의 KODEX 반도체 PDF → CU 크기, 현금, 종목별 CU당 주식 수·기준가·비중."""
    m = json.loads(z.read(f"KODEX 반도체/master/{date}.json"))
    e = next(x for x in m if x["short_code"].strip() == f"A{ETF}")
    items = pd.DataFrame(e["items"])
    items["shares"] = items.securities_per_creation_unit / 1e4      # 수량은 1e4 배로 저장돼 있음
    total = items.evaluation_price.sum()
    stocks = items[items.item_code.str.startswith("KR7")]
    stocks = stocks.set_index(stocks.item_code.str[3:9])
    return {
        # 평가금액 합계 = 전일 NAV × CU. CU 는 5,000주 단위 (9/29 는 합계가 0.3% 어긋나 반올림 필요)
        "cu": round(total / prev_nav / 5000) * 5000,
        "cash": float(items.loc[~items.item_code.str.startswith("KR7"), "evaluation_price"].sum()),
        "shares": stocks.shares.to_dict(),
        "base": (stocks.evaluation_price / stocks.shares).to_dict(),  # 전일 종가
        "w": (stocks.evaluation_price / total).to_dict(),
    }


def trading_dates(z):
    return sorted({n[-13:-5] for n in z.namelist() if "/master/" in n and n.endswith(".json")})


def prev_pdf(z, nz, date):
    """직전 거래일의 PDF (첫날이면 None)."""
    dates = trading_dates(z)
    i = dates.index(date)
    if i == 0:
        return None
    p = dates[i - 1]
    prev_nav = read_parquet(nz, f"koscom_nav/{p}.parquet", ["previous_nav"]).previous_nav.iloc[0] / 100
    return pdf_info(z, p, prev_nav)


def process_day(date):
    z = zipfile.ZipFile(LOB_ZIP)
    d = pd.Timestamp(date)
    grid = pd.date_range(d + pd.Timedelta(GRID_START), d + pd.Timedelta(GRID_END), freq="s")
    tickers = sorted({n.split("/")[2][2:] for n in z.namelist() if "/Quote/KS" in n and n.endswith(".parquet")})

    # KOSCOM iNAV (0.01원 단위, 2초 주기) — 비교용
    nz = zipfile.ZipFile(NAV_ZIP)
    kn = read_parquet(nz, f"koscom_nav/{date}.parquet", ["timestamp", "info_distribution_time", "nav", "previous_nav"])
    prev_nav = kn.previous_nav.iloc[0] / 100
    kn = kn[kn.info_distribution_time.str.isdigit()]             # JSAM00 마감 행 제거
    kn = kn.groupby(kn.timestamp.dt.ceil("s")).nav.last() / 100

    pdf = pdf_info(z, date, prev_nav)
    w = pdf["w"]

    etf = asset_features(z, ETF, date, grid, is_etf=True)
    parts = [etf.add_prefix("etf_")]
    for tk in tickers:
        if tk == ETF:
            continue
        a = asset_features(z, tk, date, grid, is_etf=False)
        if a is None:                       # 해당일 데이터 없음 (예: 9/11 이전 테스·티에스이)
            a = pd.DataFrame(0.0, index=grid, columns=[c for c in etf.columns if c != "lp_share"])
            a[["mid", "qi", "spread_bps", "last", "mid_last", "micro"]] = np.nan
        a["w"] = w.get(tk, 0.0)
        parts.append(a.add_prefix(f"{tk}_"))
    df = pd.concat(parts, axis=1)

    # 직접 계산 FV = (Σ CU당 주식 수 × 구성종목 가격 + 현금) / CU
    #   nav: 최근 체결가 (당일 체결 전이면 전일 종가)
    #   nav_mid / nav_micro: 호가 mid / micro-price, 호가가 없으면 최근 체결가로 대체
    def fair_value(price_col):
        value, n_sub = pd.Series(pdf["cash"], index=grid), 0
        for tk, sh in pdf["shares"].items():
            last = df[f"{tk}_last"].fillna(pdf["base"][tk])
            p = last if price_col == "last" else df[f"{tk}_{price_col}"]
            n_sub += int(p.isna().sum())
            value += sh * p.fillna(last)
        return value / pdf["cu"], n_sub / (len(pdf["shares"]) * len(grid))

    df["nav"], _ = fair_value("last")
    df["nav_mid"], sub_mid = fair_value("mid_last")
    df["nav_micro"], sub_micro = fair_value("micro")
    df["nav_koscom"] = kn.reindex(kn.index.union(grid)).ffill().reindex(grid)
    # 괴리 기준은 QI 가 없는 mid NAV (RQ2 라벨 기준). micro − mid 는 QI 가 NAV 에 주는 조정분
    # ETF 는 NAV 와 같은 구간 끝 시점 mid 를 쓴다 (1초 평균 mid 는 약 0.5초 늦어 예측력을 부풀림)
    df["premium_bps"] = (df.etf_mid_last / df.nav_mid - 1) * 1e4
    df["micro_mid_bps"] = (df.nav_micro / df.nav_mid - 1) * 1e4
    df["cu"] = pdf["cu"]
    # 이상일 = PDF 구조 변경일 (구성종목 집합 또는 CU 가 직전 거래일과 다름). 장 시작 전에 알 수 있는 정보
    prev = prev_pdf(z, nz, date)
    df["anomaly_day"] = int(prev is not None and (set(prev["shares"]) != set(pdf["shares"]) or prev["cu"] != pdf["cu"]))
    # 종목 간 가중 집계(wsum_*)는 학습 구간 스케일이 필요해서 dataset.add_features 에서 만든다

    # 라벨 (논문 식 15): 하루 안에서만 미래 참조
    p = df.etf_mid
    for k in HORIZONS:
        r = p.shift(-k) / p - 1
        lab = pd.Series(np.where(r >= DELTA, 2, np.where(r <= -DELTA, 0, 1)), index=df.index, dtype="float")
        lab[r.isna()] = np.nan
        df[f"ret_{k}"] = r
        df[f"label_{k}"] = lab

    df.index.name = "time"
    OUT.mkdir(exist_ok=True)
    df.to_parquet(OUT / f"{date}.parquet")
    diff = (df.nav / df.nav_koscom - 1) * 1e4
    check = {"date": date, "cu": pdf["cu"], "n_stocks": len(w), "anomaly_day": int(df.anomaly_day.iloc[0]),
             "diff_mean_bps": diff.mean(), "diff_std_bps": diff.std(),
             "sub_rate_mid": sub_mid, "sub_rate_micro": sub_micro}
    return date, len(df), w, check


def main():
    z = zipfile.ZipFile(LOB_ZIP)
    dates = trading_dates(z)
    with ProcessPoolExecutor(WORKERS) as ex:
        results, checks = [], []
        for date, n, w, check in ex.map(process_day, dates):
            print(f"{date}: {n} rows, PDF {len(w)} stocks", flush=True)
            results.append((date, w))
            checks.append(check)
    nav_check = pd.DataFrame(checks).set_index("date")
    nav_check.to_csv(OUT / "nav_check.csv")

    # 분할·정규화·클래스 가중치는 구간마다 달라서 dataset.py 에서 계산 (방식 C)
    weights = pd.DataFrame({d: w for d, w in results}).T.fillna(0)
    weights.index.name = "date"
    weights.to_csv(OUT / "pdf_weights.csv")
    meta = {"horizons": HORIZONS, "delta": DELTA, "ofi_variant": OFI_VARIANT, "grid": [GRID_START, GRID_END],
            "anomaly_rule": "PDF 구성종목 집합 또는 CU 가 직전 거래일과 다른 날",
            "anomaly_days": nav_check.index[nav_check.anomaly_day == 1].tolist()}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("이상일(PDF 구조 변경일):", meta["anomaly_days"])
    print("\n직접 계산 NAV vs KOSCOM nav (bps)")
    print(nav_check.round(3).to_string())


if __name__ == "__main__":
    main()
