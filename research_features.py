"""Phase 1 feature 블록 (의미별): HIST·ETF·COFI·CQI·CTRADE. 기존 features.py 는 바꾸지 않는다.

HIST   괴리 이력: dev, 3초 평균, 5·30초 변화                          (기존 G0 앞 4개)
ETF    ETF QI·스프레드·LP 비중, OFI 1~5 와 체결 불균형의 5·30초 합      (기존 G0 나머지)
COFI   구성종목 OFI 1~5 의 5·30초 합, 비중 가중 OFI                     (기존 G1)
CQI    구성종목 QI, 비중 가중 QI, micro − mid NAV 와 그 5초 변화         (기존 G2)
CTRADE 구성종목 체결 불균형의 5·30초 합, 비중 가중 체결 불균형           (새 블록, 기존 B′ 에 없음)

확증 비교가 기존 과제 B′ 와 그대로 이어지도록 HIST~CQI 는 features.group_g0/g1/g2 를 그대로 불러 같은 값·같은 열 순서로 만든다
(LightGBM 의 열 샘플링이 열 순서에 의존). CTRADE 는 맨 뒤에 붙인다.
모든 값은 t 시점까지의 과거·현재 값만 쓴다. 입력 df 는 dataset.add_features 를 거쳐야 한다 (PDF 밖 종목 0, wsum_* 생성).
"""
import pandas as pd

from dataset import STOCKS
from features import WINDOWS, _rsum, group_g0, group_g1, group_g2

BLOCKS = ("HIST", "ETF", "COFI", "CQI", "CTRADE")
HIST_COLS = ("dev", "dev_s3", "dev_d5", "dev_d30")
FEATURE_SETS = {                      # 앞자리 = 구성종목 QI(CQI), 뒷자리 = 구성종목 체결(CTRADE)
    "M00": ["HIST", "ETF", "COFI"],                       # = 기존 G0+G1
    "M10": ["HIST", "ETF", "COFI", "CQI"],                # = 기존 G0+G1+G2
    "M01": ["HIST", "ETF", "COFI", "CTRADE"],
    "M11": ["HIST", "ETF", "COFI", "CQI", "CTRADE"],
}


def group_ctrade(df):
    f = {}
    for w in WINDOWS:
        for tk in STOCKS:
            f[f"{tk}_trade_imb_r{w}"] = _rsum(df[f"{tk}_trade_imb"], w)
        f[f"wsum_trade_imb_r{w}"] = _rsum(df.wsum_trade_imb, w)
    return pd.DataFrame(f)


def build_day(df, dev):
    assert dev.index.equals(df.index)
    g0 = group_g0(df, dev)
    hist = [c for c in g0.columns if c in HIST_COLS]
    assert hist == list(g0.columns[:len(HIST_COLS)]), "기존 G0 의 앞 열이 괴리 이력이어야 순서가 보존된다"
    parts = [g0[hist].add_prefix("HIST__"), g0.drop(columns=hist).add_prefix("ETF__"),
             group_g1(df).add_prefix("COFI__"), group_g2(df).add_prefix("CQI__"), group_ctrade(df).add_prefix("CTRADE__")]
    return pd.concat(parts, axis=1).fillna(0.0).astype("float32")


def select_blocks(X, names):
    bad = [b for b in names if b not in BLOCKS]
    if bad:
        raise ValueError(f"unknown feature block(s): {bad}")
    keep = tuple(b + "__" for b in names)
    return X.loc[:, [c for c in X.columns if c.startswith(keep)]]
