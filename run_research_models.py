"""Phase 1 연속형 하이브리드 예측 (개발 14일, walk-forward 6 fold, 고정 C1).

fold 마다 세 목표를 따로 학습한다: 괴리 변화 직접 (delta_gap, pd|), ETF 경로 (r_etf, pe|), NAV 경로 (r_nav, pn|).
feature 2×2: M00 = HIST+ETF+COFI (= 기존 G0+G1), M10 = +CQI (= 기존 G0+G1+G2), M01 = M00+CTRADE, M11 = M10+CTRADE.
  확증 (주)  : M10 − M00 — 기존 과제 B′ H1 과 같은 비교 (LightGBM h10 분해 IC)
  강건성     : M11 − M01 — 구성종목 체결 흐름을 통제해도 QI 효과가 남는지
모델은 고정 C1 (research_models.FIXED_C1 = 기존 baselines 의 LightGBM·선형). 12개 후보 탐색은 여기서 하지 않는다.
학습은 stride 초마다, 검증일은 모든 초를 채점한다. 목표는 기존 B′ 와 같은 단순수익률 (path_targets kind="simple").
장치 CPU, LightGBM n_jobs = 8, seed 0. 실행 환경은 {out}_env.json 에 남긴다.

사용: python run_research_models.py --folds 0 --out fixed_c1             → analysis/phase1/fixed_c1_f0_sec.parquet (fold 별 병렬)
      python run_research_models.py --summarize --out fixed_c1            → oof_predictions.parquet 와 요약 CSV
"""
import argparse
import json
import os
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

import dataset as D
from continuous_metrics import point_metrics
from event_labels import SMOOTH
from fv_analysis import OUT as ANALYSIS, all_deviations
from path_targets import future_targets
from research_features import FEATURE_SETS, build_day, select_blocks
from research_models import FIXED_C1, make_regressor
from run_baselines import needed_columns, stack_rows
from taskb import REF, fold_sigma
from taskb_sec import DIRECT, SUBSETS, block_sums, by_day, metrics_from, paired

OUT = ANALYSIS / "phase1"
TARGETS = {"pe": "r_etf", "pn": "r_nav", "pd": "delta_gap"}
COMPARISONS = [("confirmatory", "M10", "M00"), ("robustness", "M11", "M01")]
LEGACY = {"sets": {"M00": "G0+G1", "M10": "G0+G1+G2"}, "models": {"lgbm": "lgbm", "ridge": "linear"}}


def env_record(args):
    import lightgbm, scipy, sklearn
    git = lambda *a: subprocess.check_output(["git", *a], text=True, cwd=D.ROOT).strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "host": platform.node(), "python": sys.version.split()[0], "device": "cpu", "cpu_count": os.cpu_count(),
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                           "CUDA_VISIBLE_DEVICES")},
            "versions": {"lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                         "sklearn": sklearn.__version__, "scipy": scipy.__version__},
            "spec": "fixed_c1", "params": FIXED_C1, "feature_sets": FEATURE_SETS, "target_kind": "simple",
            "args": vars(args)}


def run_fold(i, raw, devs, models, horizons, stride, sets):
    f = D.WALK_FORWARD[i]
    train, val = f["train"], f["val"][0]
    scales = D.stock_scales(train)
    X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
    sigma = fold_sigma(devs, train)
    smooth = devs[val].rolling(SMOOTH, min_periods=1).mean()
    secs = []
    for h in horizons:
        tr = pd.concat([future_targets(raw[d], h) for d in train])
        idx = np.flatnonzero((tr.r_etf.notna() & tr.r_nav.notna()).to_numpy())[::stride]
        yv = future_targets(raw[val], h)
        mv = (yv.r_etf.notna() & yv.r_nav.notna()).to_numpy()
        sec = pd.DataFrame({"h": h, "time": raw[val].index[mv], "r_etf": yv.r_etf[mv].to_numpy(),
                            "r_nav": yv.r_nav[mv].to_numpy(), "z": (smooth[mv] / sigma).to_numpy()})
        rows = stack_rows(X, train, idx)
        for s in sets:
            Xtr, Xv = select_blocks(rows, FEATURE_SETS[s]), select_blocks(X[val], FEATURE_SETS[s])
            for name in models:
                for p, target in TARGETS.items():
                    y = tr[target].iloc[idx].to_numpy()
                    pred = make_regressor(name, FIXED_C1[name]).fit(Xtr, y).predict(Xv)
                    sec[f"{p}|{name}|{s}"] = pred[mv].astype("float32")
        secs.append(sec)
    return pd.concat(secs).assign(fold=i, val_date=val)


def _pred_cols(sec):
    return sorted({tuple(c.split("|")[1:]) for c in sec.columns if c.startswith("pd|")})


def assemble_outputs(predictions):
    """fold 별 초 단위 예측 (넓은 표) → (긴 OOF 표, 일관성 표). 일관성 오차 = 직접 Δ̂ − (r̂_etf − r̂_nav)."""
    sec = pd.concat(predictions, ignore_index=True)
    base = sec[["time", "fold", "h"]].assign(date=pd.to_datetime(sec.time).dt.strftime("%Y%m%d"))
    y = {"r_etf": sec.r_etf.to_numpy(), "r_nav": sec.r_nav.to_numpy(), "delta_gap": (sec.r_etf - sec.r_nav).to_numpy()}
    long, cons = [], []
    for model, s in _pred_cols(sec):
        for p, target in TARGETS.items():
            long.append(base.assign(model=model, feature_set=s, target=target, y=y[target],
                                    pred=sec[f"{p}|{model}|{s}"].to_numpy(float), candidate_id="fixed_c1"))
        err = sec[f"pd|{model}|{s}"].astype(float) - (sec[f"pe|{model}|{s}"].astype(float) - sec[f"pn|{model}|{s}"].astype(float))
        for h, e in err.groupby(sec.h):
            cons.append({"h": int(h), "model": model, "feature_set": s, "mean_error": float(e.mean()),
                         "sd_error": float(e.std()), "mean_abs_error": float(e.abs().mean()),
                         "corr_direct_decomposed": float(np.corrcoef(sec.loc[e.index, f"pd|{model}|{s}"],
                                                                     sec.loc[e.index, f"pe|{model}|{s}"]
                                                                     - sec.loc[e.index, f"pn|{model}|{s}"])[0, 1])
                         if len(e) > 1 else np.nan})
    return pd.concat(long, ignore_index=True), pd.DataFrame(cons)


def metrics_by_fold(oof, sec):
    rows = []
    for (fold, h, model, s, target), g in oof.groupby(["fold", "h", "model", "feature_set", "target"]):
        rows.append({"fold": fold, "h": h, "model": model, "feature_set": s, "target": target, "method": "direct"}
                    | point_metrics(g.y, g.pred))
    for (fold, h), g in sec.groupby(["fold", "h"]):
        for model, s in _pred_cols(sec):
            dec = g[f"pe|{model}|{s}"].astype(float) - g[f"pn|{model}|{s}"].astype(float)
            rows.append({"fold": fold, "h": h, "model": model, "feature_set": s, "target": "delta_gap",
                         "method": "decomposed"} | point_metrics(g.r_etf - g.r_nav, dec))
    return pd.DataFrame(rows)


def qi_increment(sec):
    """M10 − M00 (확증), M11 − M01 (강건성): 과제 B′ 채점 (taskb_sec) 그대로, 분해·직접 두 방식."""
    rows = []
    models = sorted({m for m, _ in _pred_cols(sec)})
    for h, s in sec.groupby("h"):
        for model in models:
            for method, suffix in (("decomposed", ""), ("direct", DIRECT)):
                for sub, zmin in SUBSETS.items():
                    for label, new, base in COMPARISONS:
                        a, folds = block_sums(s, model, new + suffix, zmin)
                        b, _ = block_sums(s, model, base + suffix, zmin)
                        pa, pb = metrics_from(a.sum(0)), metrics_from(b.sum(0))
                        one, lodo = by_day(a, b, folds)
                        r = {"h": int(h), "model": model, "method": method, "구간": sub, "comparison": label,
                             "new": new, "base": base, "ic_new": float(pa["ic"]), "ic_base": float(pb["ic"]),
                             "dIC": float(pa["ic"] - pb["ic"]), "dErr": float(pa["err_red"] - pb["err_red"]),
                             "wins": sum(v > 0 for v in one.values()), "lodo_min": min(lodo.values()),
                             "lodo_max": max(lodo.values())}
                        for unit in ("block", "day"):
                            _, lo, hi, _ = paired(a, b, folds, unit)["ic"]
                            r |= {f"lo_{unit}": lo, f"hi_{unit}": hi}
                        r["effect"] = bool(r["dIC"] > 0 and r["lo_block"] > 0 and r["lo_day"] > 0)
                        rows.append(r | {f"day{f}": v for f, v in one.items()})
    return pd.DataFrame(rows)


def legacy_check(sec):
    """M00·M10 예측을 기존 b3 (분해)·m3 (LightGBM G0+G1+G2 직접) 초 단위 예측과 대조."""
    rows = []
    for i, s in sec.groupby("fold"):
        for src, prefixes in (("b3", ("pe", "pn")), ("m3", ("pd",))):
            path = ANALYSIS / f"{src}_f{i}_sec.parquet"
            if not path.exists():
                continue
            old = pd.read_parquet(path)
            for (model, fs), (lm, lg) in [((m, f), (LEGACY["models"][m], LEGACY["sets"][f]))
                                          for m, f in _pred_cols(s) if f in LEGACY["sets"]]:
                for p in prefixes:
                    oc = f"{p}|{lm}|{lg}"
                    if oc not in old:
                        continue
                    m = s[["h", "time", f"{p}|{model}|{fs}"]].merge(old[["h", "time", oc]], on=["h", "time"], how="outer")
                    rows.append({"fold": int(i), "source": src, "model": model, "feature_set": fs, "target": TARGETS[p],
                                 "n_unmatched": int(m.isna().any(axis=1).sum()),
                                 "max_abs_diff_bp": float(np.nanmax(np.abs(m[f"{p}|{model}|{fs}"] - m[oc])))})
    return pd.DataFrame(rows)


def summarize(out):
    paths = sorted(OUT.glob(f"{out}_f[0-9]_sec.parquet"))
    sec = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    oof, cons = assemble_outputs([sec])
    oof.to_parquet(OUT / f"{out}_oof_predictions.parquet", index=False)          # 요약보다 먼저 저장
    res = {"metrics_by_fold": metrics_by_fold(oof, sec), "qi_increment": qi_increment(sec), "consistency": cons,
           "legacy_check": legacy_check(sec),
           "selected_candidates": pd.DataFrame([{"model": m, "candidate_id": "fixed_c1", "params": json.dumps(p)}
                                                for m, p in FIXED_C1.items()])}
    for name, t in res.items():
        t.to_csv(OUT / f"{out}_{name}.csv", index=False)
    pd.set_option("display.width", 250)
    q = res["qi_increment"]
    print(q[q["구간"] == "전체"].drop(columns=[c for c in q if c.startswith("day")]).round(4).to_string(index=False))
    print(res["legacy_check"].groupby(["source", "model", "feature_set", "target"]).max_abs_diff_bp.max().to_string())
    print(cons.round(4).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="development")
    p.add_argument("--models", nargs="+", default=["ridge", "lgbm"])
    p.add_argument("--horizons", nargs="+", type=int, default=[10, 30])
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--sets", nargs="+", default=list(FEATURE_SETS))
    p.add_argument("--folds", nargs="*", type=int, default=list(range(len(D.WALK_FORWARD))))
    p.add_argument("--out", default="fixed_c1")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args(argv)
    if a.stage != "development":
        p.error("Phase 1 은 development 단계만 실행한다")
    if a.summarize:
        summarize(a.out)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.out}_env_f{'_'.join(map(str, a.folds))}.json").write_text(
        json.dumps(env_record(a), ensure_ascii=False, indent=1), encoding="utf-8")
    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns(), stage="development").items()}   # 기존 B′ 와 같은 float32
    devs = all_deviations(raw, REF)
    for i in a.folds:
        run_fold(i, raw, devs, a.models, a.horizons, a.stride, a.sets).to_parquet(
            OUT / f"{a.out}_f{i}_sec.parquet", index=False)
        print(f"fold {i} 완료", flush=True)


if __name__ == "__main__":
    main()
