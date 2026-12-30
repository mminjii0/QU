"""원 호가 이벤트에서 ETF 하루치 feature(OFI 1~5, mid_last, qi, spread, 체결 불균형)를 preprocess.py 를 쓰지 않고 다시 계산해
processed/날짜.parquet 와 비교한다 (독립 검증, 2026-11-22). 개발 날짜만 읽는다.

규칙 (코드가 아니라 문서·논문 정의대로 직접 구현):
  - 정규장 G1 보드, 연속매매 session_id=40, 최우선호가가 있고 매도 > 매수인 호가만 사용
  - 이벤트 구간 (t−1, t] → 초 t (ceil), 구간 안 OFI 는 합, 상태(mid·QI·스프레드)는 구간의 마지막 값, 이벤트 없는 초는 직전 상태 유지
  - OFI (Lee et al. 식 2·3, paper 변형): 매수측 가격 상승 q_n / 같음 q_n − q_{n−1} / 하락 0, 매도측은 반대, OFI = 매수측 − 매도측
    그 단계가 비어 있던(가격 0) 이벤트 전후와 연속매매가 끊겼다 재개된 첫 이벤트는 0
  - 체결 불균형: 연속매매(40) 체결, f_side '2' = +수량, '1' = −수량
사용: python audit_raw_recompute.py [날짜] [종목코드, 기본 ETF 091160]
"""
import io
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import dataset as D
from preprocess import LOB_ZIP

LEVELS = 5
ETF = "091160"


def flow(p, q, is_bid):
    """한 호가 단계의 이벤트별 흐름을 for 루프로 직접 계산 (preprocess.side_flow 를 쓰지 않음)."""
    n = len(p)
    out = np.zeros(n)
    for i in range(1, n):
        if p[i] == 0 or p[i - 1] == 0:
            continue                                     # 비어 있던 단계는 0
        better = p[i] > p[i - 1] if is_bid else p[i] < p[i - 1]
        worse = p[i] < p[i - 1] if is_bid else p[i] > p[i - 1]
        if better:
            out[i] = q[i]
        elif worse:
            out[i] = 0.0                                 # paper 변형
        else:
            out[i] = q[i] - q[i - 1]
    return out


def main(date, tk=ETF):
    assert date in D.DEV, "개발 날짜만"
    pre = "etf" if tk == ETF else tk                     # processed 의 열 접두어
    z = zipfile.ZipFile(LOB_ZIP)
    cols = ["timestamp", "board_id", "session_id"] + [f"{s}_{i}" for i in range(1, LEVELS + 1)
                                                       for s in ("p_ask", "q_ask", "p_bid", "q_bid")]
    q = pq.read_table(io.BytesIO(z.read(f"KODEX 반도체/Quote/KS{tk}/{date}.parquet")), columns=cols).to_pandas()
    g1 = q[q.board_id == "G1"].sort_values("timestamp", kind="stable").reset_index(drop=True)
    non40_before = (g1.session_id != "40").cumsum().to_numpy()      # 이벤트 앞쪽에서 연속매매가 아닌 행이 몇 개 있었나
    ok = (g1.session_id == "40") & (g1.p_ask_1 > 0) & (g1.p_bid_1 > 0) & (g1.p_ask_1 > g1.p_bid_1)
    e = g1[ok].reset_index(drop=True)
    nb = non40_before[ok.to_numpy()]
    resume = np.zeros(len(e), bool)
    resume[1:] = np.diff(nb) > 0                                    # 직전 유효 이벤트와 사이에 다른 세션이 있었다

    ofi = {}
    for i in range(1, LEVELS + 1):
        o = (flow(e[f"p_bid_{i}"].to_numpy(float), e[f"q_bid_{i}"].to_numpy(float), True)
             - flow(e[f"p_ask_{i}"].to_numpy(float), e[f"q_ask_{i}"].to_numpy(float), False))
        o[resume] = 0.0
        ofi[f"{pre}_ofi_{i}"] = o
    sec = e.timestamp.dt.ceil("s")
    mid = (e.p_ask_1 + e.p_bid_1) / 2
    qa, qb = e.q_ask_1.astype(float), e.q_bid_1.astype(float)
    ev = pd.DataFrame({**ofi, f"{pre}_mid_last": mid.to_numpy(), f"{pre}_qi": ((qb - qa) / (qb + qa)).to_numpy(),
                       f"{pre}_spread_bps": ((e.p_ask_1 - e.p_bid_1) / mid * 1e4).to_numpy()}, index=sec.to_numpy())
    grid = pd.date_range(pd.Timestamp(date) + pd.Timedelta("09:05:00"), pd.Timestamp(date) + pd.Timedelta("15:20:00"), freq="s")
    flows = ev[[f"{pre}_ofi_{i}" for i in range(1, LEVELS + 1)]].groupby(level=0).sum()
    states = ev[[f"{pre}_mid_last", f"{pre}_qi", f"{pre}_spread_bps"]].groupby(level=0).last()
    mine = pd.concat([flows, states], axis=1).reindex(ev.index.unique().union(grid)).sort_index()
    mine[flows.columns] = mine[flows.columns].fillna(0.0)
    mine[states.columns] = mine[states.columns].ffill()
    mine = mine.reindex(grid)

    # 체결 불균형
    t = pq.read_table(io.BytesIO(z.read(f"KODEX 반도체/Fill/KS{tk}/{date}.parquet")),
                      columns=["timestamp", "board_id", "session_id", "f_quantity", "f_side"]).to_pandas()
    t = t[(t.board_id == "G1") & (t.session_id == "40")]
    sg = np.where(t.f_side == "2", t.f_quantity, np.where(t.f_side == "1", -t.f_quantity, 0))
    ti = pd.Series(sg, index=t.timestamp.dt.ceil("s")).groupby(level=0).sum()
    mine[f"{pre}_trade_imb"] = ti.reindex(grid).fillna(0.0).to_numpy()

    theirs = pd.read_parquet(D.SRC / f"{date}.parquet", columns=list(mine.columns) + [f"{pre}_halted"])
    print(f"{date} {tk}: 원 호가 유효 이벤트 {len(e):,}개 → 1초 격자 {len(grid):,}행 비교")
    ok_all = True
    for c in mine.columns:
        a, b = mine[c].to_numpy(float), theirs[c].to_numpy(float)
        # 전처리는 연속매매가 아닌 시점(halted)의 mid·micro 를 비우므로 그 초는 mid_last 비교에서 제외
        mask = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a - b)[mask]
        bad = int((diff > 1e-6 * np.maximum(1, np.abs(b[mask]))).sum())
        both_nan = int((~np.isfinite(a) & ~np.isfinite(b)).sum())
        only = int((np.isfinite(a) ^ np.isfinite(b)).sum())
        print(f"  {c:16s} 비교 {mask.sum():6,}초, 불일치 {bad:4d}, 최대 절대 차이 {diff.max() if len(diff) else 0:.3e}, 한쪽만 결측 {only}")
        ok_all &= (bad == 0)
    print("결과:", "전부 일치" if ok_all else "불일치 있음")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else D.DEV[0], sys.argv[2] if len(sys.argv) > 2 else ETF)
