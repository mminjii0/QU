"""Phase 1 Task 3: 개발 14일 processed/*.parquet 감사 (스키마, 시각 격자, 가격, PDF 비중, 구성 변경).

모델 결과를 보기 전에 데이터 품질을 판정하려고 만든다. 날짜는 dataset.load_days(stage="development") 로만 읽어
테스트 9/21~9/30 은 열지 않는다. 기대와 다른 날이 있으면 조용히 빼지 않고 관측값을 출력한 뒤 실패한다.

사용: python data_audit.py  → analysis/phase1/data_audit.csv, analysis/phase1/data_audit_summary.json
"""
import json

import numpy as np
import pandas as pd

import dataset as D
from fv_analysis import OUT

REQUIRED = {"etf_mid_last", "nav_mid"}
FULL_DAY_ROWS = 22501                    # 09:05:00~15:20:00 매 1초
REBALANCE = "20260911"                   # PDF 주식 구성종목 35개 → 21개
ACTIVE_BEFORE, ACTIVE_AFTER = 35, 21
PHASE1 = OUT / "phase1"


def audit_day(date, df):
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if not df.index.is_monotonic_increasing:
        raise ValueError("index must be monotone")
    if not df.index.is_unique:
        raise ValueError("index must be unique")
    weight_cols = [c for c in df if c.endswith("_w")]
    active = [c for c in weight_cols if (df[c] > 0).any()]
    nonpositive = int(((df.etf_mid_last <= 0) | (df.nav_mid <= 0)).sum())
    wsum = df[weight_cols].sum(axis=1)
    out = {
        "date": date,
        "rows": len(df),
        "start": str(df.index[0].time()),
        "end": str(df.index[-1].time()),
        "off_grid_seconds": int((df.index != df.index.floor("s")).sum()),
        "max_gap_s": float(df.index.to_series().diff().dt.total_seconds().max()) if len(df) > 1 else 0.0,
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "nonpositive_prices": nonpositive,
        "nan_etf_mid_last": int(df.etf_mid_last.isna().sum()),
        "nan_nav_mid": int(df.nav_mid.isna().sum()),
        "active_stocks": len(active),
        "weight_sum_min": float(wsum.min()),
        "weight_sum_max": float(wsum.max()),
        "weight_intraday_changes": int((df[weight_cols].diff().abs().sum(axis=1) > 0).sum()),
    }
    # 그날 PDF 종목인데 QI 가 비어 있는 초 (NAV·QI 집계에 빠지는 값)
    qi = [c.replace("_w", "_qi") for c in active if c.replace("_w", "_qi") in df]
    out["active_qi_nan_cells"] = int(df[qi].isna().sum().sum()) if qi else 0
    for c in ("etf_halted", "anomaly_day"):
        if c in df:
            out[c if c != "etf_halted" else "etf_halted_seconds"] = int(df[c].sum() if c == "etf_halted" else df[c].iloc[0])
    halted = [c for c in df if c.endswith("_halted") and not c.startswith("etf") and c.replace("_halted", "_w") in active]
    if halted:
        out["active_stock_halted_seconds"] = int(df[halted].sum().sum())
    return out


def audit_development():
    tickers = D.STOCKS
    cols = (sorted(REQUIRED) + ["etf_halted", "anomaly_day"]
            + [f"{t}_{s}" for t in tickers for s in ("w", "qi", "halted")])
    pdf = pd.read_csv(D.SRC / "pdf_weights.csv", dtype={"date": str}).set_index("date")
    rows = []
    for d, df in D.load_days(D.DEV, columns=cols, stage="development").items():
        r = audit_day(d, df)
        w = df[[f"{t}_w" for t in tickers]].iloc[0].rename(lambda c: c[:-2])
        r["weight_vs_pdf_csv_maxabs"] = float((w - pdf.loc[d, w.index].fillna(0)).abs().max())
        rows.append(r)
    t = pd.DataFrame(rows)
    expect_active = np.where(t.date < REBALANCE, ACTIVE_BEFORE, ACTIVE_AFTER)
    problems = []
    for name, bad in {"rows != 22501": t.rows != FULL_DAY_ROWS,
                      "active_stocks": t.active_stocks != expect_active,
                      "duplicate_timestamps": t.duplicate_timestamps > 0,
                      "nonpositive_prices": t.nonpositive_prices > 0,
                      "nan prices": (t.nan_etf_mid_last + t.nan_nav_mid) > 0,
                      "off-grid or gaps": (t.off_grid_seconds > 0) | (t.max_gap_s != 1.0),
                      "weight intraday change": t.weight_intraday_changes > 0,
                      "weight != pdf_weights.csv": t.weight_vs_pdf_csv_maxabs > 1e-9}.items():
        if bad.any():
            problems.append({"check": name, "dates": t.date[bad].tolist()})
    summary = {"dates": t.date.tolist(), "n_dates": len(t), "expected_rows": FULL_DAY_ROWS,
               "rebalance_date": REBALANCE, "anomaly_days": t.date[t.get("anomaly_day", 0) == 1].tolist(),
               "implied_cash_weight_range": [float(1 - t.weight_sum_max.max()), float(1 - t.weight_sum_min.min())],
               "problems": problems}
    return t, summary


def main():
    t, summary = audit_development()
    PHASE1.mkdir(parents=True, exist_ok=True)
    t.to_csv(PHASE1 / "data_audit.csv", index=False)
    (PHASE1 / "data_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if summary["problems"]:
        raise SystemExit(f"감사 실패: {summary['problems']}")


if __name__ == "__main__":
    main()
