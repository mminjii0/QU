"""분할(검증 방식 C)과 학습 구간 기준값.

방식 C
  - 고정 분할 (딥러닝 dropout·조기 종료): 학습 9/1~9/15 (11일) / 검증 9/16~9/18 (3일) / 테스트 9/21~9/30 (6일)
  - walk-forward (임계값·feature·간단한 모델 선택): 개발 14일 안에서 앞 k일 학습 → 다음 1일 검증, k = 8..13
  - 테스트는 정의·모델을 고정한 뒤 최종 1회만. 분석 스크립트는 DEV(학습+검증) 날짜만 읽는다.

기준값(정규화 평균·표준편차, 클래스 가중치, 종목별 스케일)은 항상 해당 구간의 학습 날짜로만 계산한다.
processed/*.parquet 에는 원값만 저장돼 있고, 가중 집계(wsum_*)와 비구성종목 마스킹도 여기서 만든다.

사용: python dataset.py  → processed/stats_fixed.json (고정 분할 학습 구간 기준값) 저장
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("QU_PROCESSED_DIR", ROOT / "processed"))
DATES = sorted(f.stem for f in SRC.glob("2026*.parquet"))
TRAIN_RANGE, VAL_RANGE, TEST_RANGE = ("20260901", "20260915"), ("20260916", "20260918"), ("20260921", "20260930")
TRAIN, VAL, TEST = ([d for d in DATES if lo <= d <= hi] for lo, hi in (TRAIN_RANGE, VAL_RANGE, TEST_RANGE))
assert (len(TRAIN), len(VAL), len(TEST)) == (11, 3, 6), (len(TRAIN), len(VAL), len(TEST))
DEV = TRAIN + VAL
WALK_FORWARD = [{"train": DEV[:k], "val": [DEV[k]]} for k in range(8, len(DEV))]

ETF = "091160"
STOCKS = sorted({c.split("_")[0] for c in pd.read_parquet(SRC / f"{DATES[0]}.parquet").columns
                 if c.endswith("_w")})
WSUM_COLS = ["ofi_1", "qi", "trade_imb"]
STOCK_FEATS = [f"ofi_{i}" for i in range(1, 6)] + ["qi", "spread_bps", "trade_imb", "volume", "n_quote"]
CLASS_WEIGHT_LABELS = [f"label_{k}" for k in (5, 10, 30, 60)]


def load_days(dates, columns=None, stage="development"):
    from research_protocol import assert_stage_dates
    assert_stage_dates(stage, dates)
    return {d: pd.read_parquet(SRC / f"{d}.parquet", columns=columns) for d in dates}


def stock_scales(train_dates):
    """가중 집계용 종목별 표준편차 (학습 날짜, 그날 구성종목인 시점만)."""
    cols = [f"{tk}_{c}" for tk in STOCKS for c in WSUM_COLS if c != "qi"] + [f"{tk}_w" for tk in STOCKS]
    days = pd.concat(load_days(train_dates, cols).values())
    scales = {}
    for tk in STOCKS:
        in_pdf = days[f"{tk}_w"] > 0
        for c in WSUM_COLS:
            if c == "qi":
                continue
            s = days.loc[in_pdf, f"{tk}_{c}"].std()
            scales[f"{tk}_{c}"] = float(s) if s and s > 0 else 1.0
    return scales


def add_features(df, scales):
    """그날 PDF 에 없는 종목 feature 를 0 으로 가리고, 학습 구간 스케일로 가중 집계를 만든다."""
    df = df.copy()
    for tk in STOCKS:
        out = df[f"{tk}_w"] == 0
        cols = [f"{tk}_{c}" for c in STOCK_FEATS if f"{tk}_{c}" in df]
        df.loc[out, cols] = 0.0
    W = df[[f"{tk}_w" for tk in STOCKS]].to_numpy()
    for c in WSUM_COLS:
        X = df[[f"{tk}_{c}" for tk in STOCKS]].to_numpy(float)
        if c != "qi":
            X = X / np.array([scales[f"{tk}_{c}"] for tk in STOCKS])
        df[f"wsum_{c}"] = np.nansum(X * W, axis=1)
    return df


def fit_stats(train_dates, scales):
    """정규화 평균·표준편차와 클래스 가중치(논문 4.1: 정규화된 역제곱근 빈도)."""
    train = pd.concat([add_features(d, scales) for d in load_days(train_dates).values()])
    skip = ("ret_", "label_")
    feat = [c for c in train if not c.startswith(skip) and not c.endswith(("_w", "_halted"))
            and c not in ("cu", "anomaly_day")]
    norm = {c: {"mean": float(train[c].mean()), "std": float(train[c].std())} for c in feat}
    cw = {}
    for lab in CLASS_WEIGHT_LABELS:
        n = train[lab].value_counts().sort_index()
        inv = 1 / np.sqrt(n)
        cw[lab] = (len(n) * inv / inv.sum()).round(4).tolist()
    return {"train_dates": list(train_dates), "norm": norm, "class_weights": cw, "stock_scales": scales}


def main():
    scales = stock_scales(TRAIN)
    stats = fit_stats(TRAIN, scales)
    stats["split"] = {"train": TRAIN, "val": VAL, "test": TEST, "walk_forward": WALK_FORWARD}
    (SRC / "stats_fixed.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("train:", TRAIN[0], "~", TRAIN[-1], f"({len(TRAIN)}d)  val:", VAL[0], "~", VAL[-1],
          f"({len(VAL)}d)  test: {len(TEST)}d (최종 1회만)")
    print("walk-forward:", [(f["train"][-1], f["val"][0]) for f in WALK_FORWARD])
    print("class weights (train):", stats["class_weights"])


if __name__ == "__main__":
    main()
