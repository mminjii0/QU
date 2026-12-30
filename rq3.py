"""RQ3 정보 분해 (docs/superpowers/specs/2026-10-31-rq3-design.md): 동결한 ③ (G0+G1+G2, Δ 직접 학습, LightGBM).

fold 마다 ③ 을 학습하고 검증일 매 초 예측을 저장한다. 같은 파일에
  drop:<그룹>        그룹을 빼고 다시 학습한 예측
  perm:<그룹>#r<k>   학습한 ③ 에서 그룹 열을 검증일 안에서 함께 섞은 예측 (k = 0..N_REPEAT−1)
  stock:<종목>#r<k>  종목 개별 열 (OFI 1~5 × 5·30초, QI) 을 함께 섞은 예측
  g3                 ③ + G3 (선물, 탐색)
를 pd|lgbm|<이름> 열로 넣어, taskb_sec.block_sums(…, "<이름>@직접") 으로 채점한다.

사용: python rq3.py --folds 0 --out rq3   (fold 별 병렬)  → analysis/rq3_f0_sec.parquet
      python rq3.py --eval --runs rq3          → analysis/rq3_groups.csv, rq3_stocks.csv, rq3_stock_summary.json
"""
import argparse
import json

import numpy as np
import pandas as pd

import dataset as D
from baselines import fit, make_model
from bootstrap_ci import N_BOOT
from event_labels import SMOOTH
from features import build_day, select
from fv_analysis import OUT, all_deviations
from run_baselines import needed_columns, stack_rows
from taskb import REF, fold_sigma, targets
from taskb_sec import DIRECT, block_sums, metrics_from, paired, by_day

FROZEN = "G0+G1+G2"
MODEL = "lgbm"
N_REPEAT = 5
LEVELS = range(1, 6)


def info_groups(cols):
    """③ 의 feature 를 설계 2절의 7개 정보 그룹으로 나눈다 (빠짐없이, 겹침 없이)."""
    g = {"괴리 이력": [c for c in cols if c in ("G0__dev", "G0__dev_s3", "G0__dev_d5", "G0__dev_d30")],
         "ETF 호가 상태": [c for c in cols if c in ("G0__etf_qi", "G0__etf_spread_bps", "G0__etf_lp_share")],
         "ETF OFI": [c for c in cols if c.startswith("G0__etf_ofi_")],
         "ETF 체결": [c for c in cols if c.startswith("G0__etf_trade_imb_")],
         "구성종목 OFI": [c for c in cols if c.startswith("G1__")],
         "구성종목 QI": [c for c in cols if c.startswith("G2__") and c.endswith("_qi")],
         "micro NAV": [c for c in cols if c.startswith("G2__micro_mid_bps")]}
    flat = [c for v in g.values() for c in v]
    assert sorted(flat) == sorted(cols) and len(flat) == len(set(flat)), "그룹이 feature 를 빠짐없이 나누지 못함"
    return g


def stock_cols(cols, tk):
    own = [f"G1__{tk}_ofi_{i}_r{w}" for i in LEVELS for w in (5, 30)] + [f"G2__{tk}_qi"]
    return [c for c in own if c in cols]


def permute(Xv, cols, rng):
    """검증일 안에서 cols 를 같은 행 순서로 함께 섞는다 (열 사이 관계는 유지, 시간 관계만 끊음)."""
    out = Xv.copy()
    out[cols] = Xv[cols].to_numpy()[rng.permutation(len(Xv))]
    return out


def run_fold(i, horizons, stride, raw, devs, fut):
    f = D.WALK_FORWARD[i]
    train, val = f["train"], f["val"][0]
    scales = D.stock_scales(train)
    X = {d: build_day(D.add_features(raw[d], scales), devs[d], fut.get(d)) for d in train + [val]}
    sigma = fold_sigma(devs, train)
    smooth = devs[val].rolling(SMOOTH, min_periods=1).mean()
    secs = []
    for h in horizons:
        tr = [targets(raw[d], h) for d in train]
        delta = pd.concat([t[0] - t[1] for t in tr])
        idx = np.flatnonzero(delta.notna().to_numpy())[::stride]
        y = delta.iloc[idx].to_numpy()
        v_etf, v_nav = targets(raw[val], h)
        mv = (v_etf.notna() & v_nav.notna()).to_numpy()
        sec = pd.DataFrame({"h": h, "time": raw[val].index[mv], "r_etf": v_etf[mv].to_numpy(),
                            "r_nav": v_nav[mv].to_numpy(), "z": (smooth[mv] / sigma).to_numpy()})
        rows = stack_rows(X, train, idx)
        Xtr, Xv = select(rows, FROZEN), select(X[val], FROZEN)
        cols = list(Xtr.columns)
        groups = info_groups(cols)
        cols_f = {}

        def put(name, pred):
            cols_f[f"pd|{MODEL}|{name}"] = pred[mv].astype("float32")

        model = fit(make_model(MODEL, "reg"), Xtr, y, "reg")
        put("full", model.predict(Xv))
        for g, gc in list(groups.items()) + [("구성종목 QI+micro NAV", groups["구성종목 QI"] + groups["micro NAV"])]:
            keep = [c for c in cols if c not in gc]
            put(f"drop:{g}", fit(make_model(MODEL, "reg"), Xtr[keep], y, "reg").predict(Xv[keep]))
        rng = np.random.default_rng(1000 * i + h)
        for k in range(N_REPEAT):
            for g, gc in groups.items():
                put(f"perm:{g}#r{k}", model.predict(permute(Xv, gc, rng)))
            for tk in D.STOCKS:
                sc = stock_cols(cols, tk)
                if sc:
                    put(f"stock:{tk}#r{k}", model.predict(permute(Xv, sc, rng)))
        if fut:
            g3 = select(rows, FROZEN + "+G3"), select(X[val], FROZEN + "+G3")
            put("g3", fit(make_model(MODEL, "reg"), g3[0], y, "reg").predict(g3[1]))
        secs.append(pd.concat([sec, pd.DataFrame(cols_f)], axis=1))
    return pd.concat(secs).assign(fold=i, val_date=val)


def evaluate(sec, weights):
    """반환: (그룹 표, 종목 표, 종목 요약)."""
    names = sorted({c.split("|")[2] for c in sec.columns if c.startswith("pd|")})
    grows, srows = [], []
    for h, s in sec.groupby("h"):
        for sub, zmin in (("전체", 0.0), ("|z|≥1", 1.0)):
            full, folds = block_sums(s, MODEL, "full" + DIRECT, zmin)
            base_ic = float(metrics_from(full.sum(0))["ic"])
            cache = {n: block_sums(s, MODEL, n + DIRECT, zmin)[0] for n in names if n != "full"}
            for n in names:
                if n == "full" or n.startswith("stock:") or "#r" in n:
                    continue
                a = cache[n]
                r = paired(a, full, folds, "block")
                rd = paired(a, full, folds, "day")
                one, lodo = by_day(a, full, folds)
                grows.append({"h": h, "구간": sub, "분석": n.split(":")[0], "대상": n.split(":", 1)[-1],
                              "ic_full": base_ic, "dIC": r["ic"][0], "lo_block": r["ic"][1], "hi_block": r["ic"][2],
                              "lo_day": rd["ic"][1], "hi_day": rd["ic"][2], "dErr": r["err_red"][0],
                              "worse_days": sum(v < 0 for v in one.values())} | {f"day{f}": v for f, v in one.items()})
            for prefix in ("perm:", "stock:"):
                targets_ = sorted({n.split("#")[0] for n in names if n.startswith(prefix)})
                for t in targets_:
                    reps = [cache[f"{t}#r{k}"] for k in range(N_REPEAT)]
                    d = float(np.mean([metrics_from(x.sum(0))["ic"] for x in reps]) - base_ic)
                    per_fold = {int(f): float(np.mean([metrics_from(x[folds == f].sum(0))["ic"] for x in reps])
                                              - metrics_from(full[folds == f].sum(0))["ic"]) for f in np.unique(folds)}
                    row = {"h": h, "구간": sub, "분석": prefix[:-1], "대상": t.split(":", 1)[1], "ic_full": base_ic,
                           "dIC": d} | {f"day{f}": v for f, v in per_fold.items()}
                    (grows if prefix == "perm:" else srows).append(row)
    groups, stocks = pd.DataFrame(grows), pd.DataFrame(srows)
    stocks["weight"] = stocks["대상"].map(weights)
    stocks["importance"] = -stocks.dIC                       # 섞으면 IC 가 떨어지는 만큼
    summary = []
    for (h, sub), t in stocks.groupby(["h", "구간"]):
        day_cols = [c for c in t.columns if c.startswith("day")]
        ranks = (-t[day_cols]).rank()
        pair = [ranks[a].corr(ranks[b], method="spearman") for i_, a in enumerate(day_cols) for b in day_cols[i_ + 1:]]
        summary.append({"h": int(h), "구간": sub,
                        "importance_vs_weight_spearman": float(t.importance.corr(t.weight, method="spearman")),
                        "fold_rank_stability": float(np.nanmean(pair)),
                        "top5": t.sort_values("importance", ascending=False)["대상"].head(5).tolist()})
    stocks["importance_per_1pct"] = stocks.importance / (100 * stocks.weight)
    return groups, stocks, summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="*", type=int, default=list(range(6)))
    p.add_argument("--horizons", nargs="+", type=int, default=[10, 30])
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--out", default="rq3")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--runs", default="rq3")
    a = p.parse_args(argv)
    if a.eval:
        sec = pd.concat([pd.read_parquet(OUT / f"{a.runs}_f{i}_sec.parquet") for i in range(6)])
        w = pd.read_csv(D.SRC / "pdf_weights.csv", dtype={"date": str}).set_index("date")
        weights = w.loc[[d for d in D.DEV if d in w.index]].mean().to_dict()
        groups, stocks, summary = evaluate(sec, weights)
        groups.to_csv(OUT / f"{a.runs}_groups.csv", index=False)
        stocks.to_csv(OUT / f"{a.runs}_stocks.csv", index=False)
        (OUT / f"{a.runs}_stock_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        pd.set_option("display.width", 220)
        print(groups.round(4).to_string(index=False))
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns()).items()}
    devs = all_deviations(raw, REF)
    from preprocess_futures import OUT as FUT_DIR
    fut = {d: (lambda f: f[[c for c in f.columns if "_ofi_" in c]].astype("float32"))(pd.read_parquet(FUT_DIR / f"{d}.parquet"))
           for d in D.DEV}
    for i in a.folds:
        run_fold(i, a.horizons, a.stride, raw, devs, fut).to_parquet(OUT / f"{a.out}_f{i}_sec.parquet", index=False)
        print(f"fold {i} 완료", flush=True)


if __name__ == "__main__":
    main()
