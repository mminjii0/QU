"""기준선 모델용 1초 feature. 모든 값은 t 시점까지의 과거만 사용한다.

G0 기본: ETF 평소 대비 괴리 이력, ETF OFI·QI·스프레드·체결 불균형·LP 비중
G1 구성종목 OFI: 종목별 OFI 1~5 (최근 5·30초 합), 비중 가중 합
G2 QI: 종목별 QI, 비중 가중 QI, micro − mid NAV 차이
G3 선물 OFI (논문의 '구성종목 선물' 입력): 주식선물별 OFI 1~5 (최근 5·30초 합, 그날 PDF 밖 종목은 0), KOSPI200 선물 OFI 1~5
G4a/G4b/G4c ③ 우리 모델 후보 (docs/superpowers/specs/2026-10-31-model3-design.md 4절): 대형 2종목·전 종목 QI 동조 / 그 변화 /
  QI × 괴리 상호작용 (Base 변수끼리)
입력 df 는 dataset.add_features 를 거쳐 그날 PDF 밖 종목이 0 으로 가려져 있어야 한다.
"""
import numpy as np
import pandas as pd

from dataset import STOCKS

TOP2 = ("000660", "005930")       # SK하이닉스·삼성전자: PDF 사전 구성비 1·2위 (9/1 기준 37%·23%)

WINDOWS = (5, 30)
LEVELS = range(1, 6)


def _rsum(s, w):
    return s.rolling(w, min_periods=1).sum()


def group_g0(df, dev):
    f = {"dev": dev, "dev_s3": dev.rolling(3, min_periods=1).mean(),
         "dev_d5": dev - dev.shift(5), "dev_d30": dev - dev.shift(30),
         "etf_qi": df.etf_qi, "etf_spread_bps": df.etf_spread_bps, "etf_lp_share": df.etf_lp_share}
    for w in WINDOWS:
        for i in LEVELS:
            f[f"etf_ofi_{i}_r{w}"] = _rsum(df[f"etf_ofi_{i}"], w)
        f[f"etf_trade_imb_r{w}"] = _rsum(df.etf_trade_imb, w)
    return pd.DataFrame(f)


def group_g1(df):
    f = {}
    for w in WINDOWS:
        for tk in STOCKS:
            for i in LEVELS:
                f[f"{tk}_ofi_{i}_r{w}"] = _rsum(df[f"{tk}_ofi_{i}"], w)
        f[f"wsum_ofi_1_r{w}"] = _rsum(df.wsum_ofi_1, w)
    return pd.DataFrame(f)


def group_g2(df):
    f = {f"{tk}_qi": df[f"{tk}_qi"] for tk in STOCKS}
    f["wsum_qi"] = df.wsum_qi
    f["micro_mid_bps"] = df.micro_mid_bps
    f["micro_mid_bps_d5"] = df.micro_mid_bps - df.micro_mid_bps.shift(5)
    return pd.DataFrame(f)


def group_g3(df, fut):
    """fut: preprocess_futures 출력(같은 1초 격자). 선물 OFI 는 원래 수량 그대로 (현물 G1 과 같은 처리)."""
    f = {}
    for w in WINDOWS:
        for tk in STOCKS:
            if f"{tk}F_ofi_1" not in fut:
                continue
            in_pdf = df[f"{tk}_w"] > 0
            for i in LEVELS:
                f[f"{tk}F_ofi_{i}_r{w}"] = _rsum(fut[f"{tk}F_ofi_{i}"], w).where(in_pdf, 0.0)
        for i in LEVELS:
            f[f"k200f_ofi_{i}_r{w}"] = _rsum(fut[f"k200f_ofi_{i}"], w)
    return pd.DataFrame(f)


def common_qi(q1, q2):
    """함께 매수 +, 함께 매도 −, 엇갈리면 0: 1[sign q1 = sign q2] · sign(q1 + q2) · min(|q1|, |q2|)."""
    same = np.sign(q1) == np.sign(q2)
    return (same * np.sign(q1 + q2) * np.minimum(q1.abs(), q2.abs())).astype(float)


def group_g4(df, dev):
    """반환: (G4a 동조, G4b 변화, G4c QI×괴리). 유효 종목 = 그날 PDF 안, 거래정지 아님, QI 있음 → 가중치 재정규화."""
    W = df[[f"{tk}_w" for tk in STOCKS]].to_numpy(float)
    Q = df[[f"{tk}_qi" for tk in STOCKS]].to_numpy(float)
    halted = np.column_stack([df[f"{tk}_halted"].to_numpy() if f"{tk}_halted" in df else np.zeros(len(df))
                              for tk in STOCKS]).astype(bool)
    valid = (W > 0) & ~halted & np.isfinite(Q)
    Wv = np.where(valid, W, 0.0)
    cov = Wv.sum(1)
    total = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        wt = Wv / cov[:, None]
        breadth = np.nansum(wt * np.sign(np.where(valid, Q, 0.0)), axis=1)
        wqi = np.nansum(wt * np.where(valid, Q, 0.0), axis=1)
        coverage = cov / total
    idx = df.index
    q1, q2 = (df[f"{tk}_qi"].where(df[f"{tk}_w"] > 0, 0.0).fillna(0.0) for tk in TOP2)
    cq = common_qi(q1, q2)
    wqi = pd.Series(np.where(cov > 0, wqi, 0.0), index=idx)
    a = pd.DataFrame({"common_qi": cq, "qi_product": q1 * q2, "qi_spread": (q1 - q2).abs(),
                      "both_pos": ((q1 > 0) & (q2 > 0)).astype(float), "both_neg": ((q1 < 0) & (q2 < 0)).astype(float),
                      "signed_breadth": np.where(cov > 0, breadth, 0.0), "agreement": np.abs(np.where(cov > 0, breadth, 0.0)),
                      "wqi_renorm": wqi, "qi_coverage": np.nan_to_num(coverage), "wqi_renorm_cov": wqi * np.nan_to_num(coverage)},
                     index=idx)
    b = {}
    for name, x in (("common_qi", cq), ("wqi_renorm", wqi), ("q1", q1), ("q2", q2)):
        for w in WINDOWS:
            b[f"{name}_d{w}"] = x - x.shift(w)
    m = df.micro_mid_bps
    c = pd.DataFrame({"dev_x_micro": dev * m,
                      "shift_ratio": (m / np.maximum(dev.abs(), 1.0)).clip(-5, 5)}, index=idx)
    return a, pd.DataFrame(b, index=idx), c


def build_day(df, dev, fut=None):
    assert dev.index.equals(df.index)
    g4a, g4b, g4c = group_g4(df, dev)
    parts = [group_g0(df, dev).add_prefix("G0__"), group_g1(df).add_prefix("G1__"), group_g2(df).add_prefix("G2__"),
             g4a.add_prefix("G4a__"), g4b.add_prefix("G4b__"), g4c.add_prefix("G4c__")]
    if fut is not None:
        assert fut.index.equals(df.index)
        parts.append(group_g3(df, fut).add_prefix("G3__"))
    return pd.concat(parts, axis=1).fillna(0.0).astype("float32")


def select(X, groups):
    tokens = groups.split("+")
    bad = [g for g in tokens if g not in {"G0", "G1", "G2", "G3", "G4a", "G4b", "G4c"}]
    if bad:
        raise ValueError(f"unknown feature group(s): {bad}")
    keep = tuple(g + "__" for g in tokens)
    return X.loc[:, [c for c in X.columns if c.startswith(keep)]]
