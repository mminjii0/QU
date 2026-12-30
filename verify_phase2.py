"""Phase 2 독립 검증 (구현계획 Task 9·10·11).

--mode freeze                 freeze manifest 의 소스·모델·breakpoint·Phase 1 hash, test receipt, Phase 1 manifest 를 다시 계산해
                              비교한다. 평가기간 파일은 열지 않는다. 일치하면 "변경 없음", 종료 코드 0.
--mode results --run-id X     run directory 의 prediction hash, 필수 결과표 존재, 결과 내용 (validate_result_contents) 을 확인한다.
--mode dev-results --run-id X 개발 시험 실행 (dev_runs/X) 의 저장된 산출물만 validate_result_contents 로 다시 검증하는 얇은 진입점.
                              별도 판정 없음. 원자료·평가기간 파일·모델 학습을 부르지 않는다. 결과·commit 을 revalidation-<시각>.json 에 남긴다.

내용 검사 (구현계획 Task 9 구현 명확화): 필수 날짜 전부, 필수 가설·주 셀, 사전 정의한 robustness/secondary 행, class count 와
exclusion count, 결과 부호·CI 포함 여부와 무관한 행 누락 없음 (전체 행 집합을 미리 열거해 비교), not-estimable 행의 NA·사유 일관성,
prediction hash·result table hash, confirmatory/secondary 역할과 gate 열 일관성.
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_manifest as PM
from run_phase2_dev import valid_run_id
from run_phase2_test import FREEZE_MANIFEST, PHASE2_DIR, TEST_RECEIPT, ARTIFACTS, prediction_hash_mismatches

ROOT = Path(__file__).resolve().parent
RESULT_TABLES = ("primary-results.csv", "path-attribution.csv", "closure-classification.csv",
                 "spread-impact-results.csv", "daily-results.csv", "result-manifest.json")


def verify_freeze(root=ROOT, manifest_path=FREEZE_MANIFEST, receipt_path=TEST_RECEIPT) -> list[str]:
    if not Path(manifest_path).exists():
        return [f"freeze manifest missing: {PM.relpath(manifest_path, root)}"]
    out = PM.verify_freeze_manifest(json.loads(Path(manifest_path).read_text(encoding="utf-8")), root)
    if not Path(receipt_path).exists():
        return out + ["test receipt missing"]
    return out + PM.receipt_mismatches(json.loads(Path(receipt_path).read_text(encoding="utf-8")),
                                       PM.source_hashes(root))


def verify_results(run_id, phase2_dir=PHASE2_DIR, artifacts=ARTIFACTS) -> list[str]:
    run_dir = Path(phase2_dir) / "runs" / run_id
    if not run_dir.exists():
        return [f"run directory missing: runs/{run_id}"]
    out = prediction_hash_mismatches(run_dir)
    if not (Path(phase2_dir) / "TEST_OPENED.json").exists():
        out.append("TEST_OPENED.json missing")
    missing = [t for t in RESULT_TABLES if not (Path(artifacts) / t).exists()]
    out += [f"result table missing: {t}" for t in missing]
    if missing:
        return out
    return out + validate_result_contents(run_dir, artifacts)


def verify_dev_results(run_id, phase2_dir=PHASE2_DIR) -> list[str]:
    """얇은 진입점: validate_result_contents 를 그대로 부르고 그 오류 목록을 돌려준다 (기록만 추가)."""
    from datetime import datetime
    run_dir = Path(phase2_dir) / "dev_runs" / run_id
    if not run_dir.exists():
        return [f"run directory missing: dev_runs/{run_id}"]
    errors = validate_result_contents(run_dir, run_dir / "tables")
    files = [run_dir / "run-manifest.json", run_dir / "predictions.parquet", run_dir / "trade_metrics.parquet",
             *sorted((run_dir / "tables").glob("*.csv"))]
    try:
        state = PM.git_state()
    except Exception as e:                                               # noqa: BLE001
        state = {"error": repr(e)}
    now = datetime.now(PM.KST)
    PM.write_json_exclusive(run_dir / f"revalidation-{now.strftime('%Y%m%dT%H%M%S')}.json", {
        "run_id": run_id, "validated_kst": now.isoformat(timespec="seconds"), "git": state,
        "validator": "verify_phase2.validate_result_contents", "errors": errors,
        "inputs_sha256": {str(f.relative_to(run_dir)): PM.sha256_file(f) for f in files if f.exists()},
        "note": "stored artifacts only; no raw data load, no evaluation-period file, no model fit"})
    return errors


# ---------------------------------------------------------------- 결과 내용 검증

PROTOCOLS, MODEL_KINDS, HORIZONS = ("expanding", "fixed"), ("lightgbm", "ridge"), (10, 30)
COMPARISONS = ("M10-M00", "M11-M01")
REGIONS = ("all", "abs_z_ge_1", "abs_z_ge_2")
CONFIRMATORY = {("H1", "fixed", 10, "lightgbm", "decomposed", "M10-M00"),
                ("H2-1", "expanding", 10, "lightgbm", "direct", "M10-M00"),
                ("H2-2", "expanding", 10, "lightgbm", "decomposed", "M10-M00")}
ROLES = {"confirmatory", "robustness", "secondary", "exploratory"}
IC = "pooled_within_day_rank_ic_diff"
TABLE_FILES = ("primary-results.csv", "path-attribution.csv", "closure-classification.csv", "daily-results.csv",
               "spread-impact-results.csv")


def expected_primary_keys(block=1800, sensitivity=(600, 3600)) -> set:
    """주 결과표의 사전 정의 행 전체: (hypothesis, protocol, horizon, model_kind, method, comparison, region, block, metric)."""
    keys = set()
    for p, m, h, c in product(PROTOCOLS, MODEL_KINDS, HORIZONS, COMPARISONS):
        for meth in ("decomposed", "direct"):
            keys |= {("H1", p, h, m, meth, c, r, None, IC) for r in REGIONS}
            keys.add(("H2-1", p, h, m, meth, c, "all", block, IC))
        keys.add(("H2-2", p, h, m, "decomposed", c, "all", block, "signed_path_ic_contrast"))
        keys |= {("H2-3", p, h, m, "decomposed", c, "all", block, k) for k in ("macro_f1_diff", "balanced_accuracy_diff")}
    for b in sensitivity:
        keys.add(("H2-1", "expanding", 10, "lightgbm", "direct", "M10-M00", "all", b, IC))
        keys.add(("H2-2", "expanding", 10, "lightgbm", "decomposed", "M10-M00", "all", b, "signed_path_ic_contrast"))
    return keys


def _bool(series):
    """CSV 왕복 뒤의 bool·문자열·결측을 Python True/False/pd.NA 로."""
    def one(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        return {"True": True, "False": False, "true": True, "false": False}.get(v, pd.NA) if isinstance(v, str) else pd.NA
    return series.map(one).astype(object)


def _is_conf(k):
    return k[:6] in CONFIRMATORY and k[6] == "all" and k[7] in (None, 1800)


def _key(r):
    block = None if pd.isna(r["mean_block_seconds"]) else int(r["mean_block_seconds"])
    return (r["hypothesis"], r["protocol"], int(r["horizon"]), r["model_kind"], r["method"], r["comparison"],
            r["region"], block, r["metric"])


def check_primary(t: pd.DataFrame, dates) -> list[str]:
    out = []
    keys = [_key(r) for r in t.to_dict("records")]
    if len(keys) != len(set(keys)):
        out.append("primary: duplicate rows")
    exp = expected_primary_keys()
    out += [f"primary: missing row {k}" for k in sorted(exp - set(keys), key=str)]
    out += [f"primary: unexpected row {k}" for k in sorted(set(keys) - exp, key=str)]
    if not set(t.analysis_role) <= ROLES:
        out.append(f"primary: analysis_role outside {sorted(ROLES)}: {sorted(set(t.analysis_role) - ROLES)}")
    conf = np.array([_is_conf(k) for k in keys])
    if not ((t.analysis_role == "confirmatory").to_numpy() == conf).all():
        out.append("primary: confirmatory role does not match the three prespecified cells")
    est = _bool(t.estimable)
    for i, r in enumerate(t.to_dict("records")):
        name = keys[i]
        if est.iloc[i] is True:
            if not np.isfinite(float(r["estimate"])) or pd.notna(r["not_estimable_reason"]):
                out.append(f"primary: estimable row without finite estimate or with reason {name}")
            if r["inference_method"] == "stationary" and r["n_boot_valid"] * 100 < 99 * r["n_boot_requested"]:
                out.append(f"primary: too many dropped replicates {name}")
            if r["hypothesis"] != "H1" and pd.notna(r["daily_effects"]):
                bad = set(json.loads(r["daily_effects"])) - set(dates)
                if bad:
                    out.append(f"primary: daily_effects dates outside the run {name}: {sorted(bad)}")
        elif est.iloc[i] is False:
            if any(np.isfinite(float(r[c])) for c in ("estimate", "lower", "upper")) or pd.isna(r["not_estimable_reason"]):
                out.append(f"primary: not-estimable row needs NaN estimate/CI and a reason {name}")
            if name[:6] in CONFIRMATORY and name[6] == "all":
                out.append(f"primary: confirmatory cell not estimable {name}")
        else:
            out.append(f"primary: estimable missing {name}")
    # 판정 열
    lower = t.lower.to_numpy(float) > 0
    legacy = (t.inference_method == "legacy_30m_and_date").to_numpy()
    day = np.nan_to_num(t.lower_day.to_numpy(float), nan=-np.inf) > 0
    ci = np.where(legacy, lower & day, lower)
    h21 = [i for i, k in enumerate(keys) if _is_conf(k) and k[0] == "H2-1"]
    passed = len(h21) == 1 and bool(ci[h21[0]])
    is_h22 = (t.hypothesis == "H2-2").to_numpy()
    gh, gp = t.gate_hypothesis, _bool(t.gate_passed)
    if not ((gh == "H2-1").to_numpy() == is_h22).all() or gh[~is_h22].notna().any():
        out.append("primary: gate_hypothesis must be H2-1 on H2-2 rows only")
    if gp[~is_h22].notna().any() or not all(v is passed for v in gp[is_h22]):
        out.append("primary: gate_passed must equal the H2-1 primary result on H2-2 rows only")
    elig = _bool(t.confirmatory_eligible)
    want = np.array([_is_conf(k) and (k[0] != "H2-2" or passed) for k in keys])
    if not all((e is True) == w for e, w in zip(elig, want)):
        out.append("primary: confirmatory_eligible inconsistent with cells and gate")
    dp = _bool(t.decision_pass)
    for i, (w, v) in enumerate(zip(want, dp)):
        if (w and v is not bool(ci[i])) or (not w and v is not pd.NA):
            out.append(f"primary: decision_pass inconsistent {keys[i]}")
    return out


def check_classification(t, dates) -> list[str]:
    out = []
    from phase2_config import FEATURE_SETS
    want = set(product(PROTOCOLS, HORIZONS, MODEL_KINDS, FEATURE_SETS))
    have = {(r["protocol"], int(r["horizon"]), r["model_kind"], r["feature_set"]) for r in t.to_dict("records")}
    out += [f"classification: missing {k}" for k in sorted(want - have)]
    cols = [c for c in t.columns if c.startswith(("n_true_", "n_pred_"))] + ["n_undefined", "n_rows"]
    if len(cols) < 8 or t[cols].isna().any().any():
        out.append("classification: class counts missing")
    return out


def check_daily(t, dates) -> list[str]:
    from phase2_config import FEATURE_SETS
    want = set(product(dates, PROTOCOLS, MODEL_KINDS, FEATURE_SETS, ("delta_gap", "r_etf", "r_nav"), HORIZONS))
    have = {(str(r["date"]), r["protocol"], r["model_kind"], r["feature_set"], r["target"], int(r["horizon"]))
            for r in t.to_dict("records")}
    return [f"daily: missing {k}" for k in sorted(want - have)][:20]


def check_path(t) -> list[str]:
    need = set(product(PROTOCOLS, HORIZONS, MODEL_KINDS))
    have = {(r["protocol"], int(r["horizon"]), r["model_kind"]) for r in t.to_dict("records")}
    return [f"path: missing cell {k}" for k in sorted(need - have)]


def check_spread(t, dates) -> list[str]:
    out = []
    import phase2_trade_eval as TE
    series = set(product(PROTOCOLS, MODEL_KINDS, HORIZONS, (TE.PRIMARY_SIGNAL, TE.HYBRID_SIGNAL), TE.SIGNAL_SETS))
    for table, per in (("decile", 10), ("coverage", 9 * 4)):
        g = t[t.table == table]
        have = {(r["protocol"], r["model_kind"], int(r["horizon"]), r["signal_name"], r["feature_set"]) for r in
                g.to_dict("records")}
        out += [f"spread: {table} missing series {k}" for k in sorted(series - have)]
        if len(g) != len(series) * per * len(TE.WEIGHTS):
            out.append(f"spread: {table} has {len(g)} rows, expected {len(series) * per * len(TE.WEIGHTS)}")
    qi = t[t.table == "qi_interval"]
    if sorted(qi.mean_block_seconds.astype(int)) != [600, 1800, 3600]:
        out.append("spread: qi_interval needs blocks 600/1800/3600")
    qe = t[t.table == "quote_exclusions"]
    for d in dates:
        for h in ("10", "30"):
            if not ((qe.date.astype(str) == d) & (qe.horizon.astype(str).str.replace(".0", "", regex=False) == h)
                    & (qe.reason == "eligible")).any():
                out.append(f"spread: quote exclusion counts missing for {d} h{h}")
    se = t[(t.table == "signal_exclusions") & (t.reason == "eligible")]
    have = {(r["protocol"], r["model_kind"], int(r["horizon"]), r["signal_name"], r["feature_set"]) for r in
            se.to_dict("records")}
    out += [f"spread: signal exclusion counts missing {k}" for k in sorted(series - have)]
    rows = t[t.table.isin(["decile", "coverage", "qi_interval"])]
    if _bool(rows.confirmatory_eligible).eq(True).any() or rows[["decision_pass", "gate_hypothesis",
                                                                 "gate_passed"]].notna().any().any():
        out.append("spread: trade rows must not be confirmatory (eligible False, decision/gate NA)")
    want_role = np.where(rows.signal_name == TE.HYBRID_SIGNAL, "exploratory", "secondary")
    if not (rows.analysis_role.to_numpy() == want_role).all():
        out.append("spread: analysis_role must be secondary (exploratory for hybrid)")
    return out


def validate_tables(tables_dir, dates) -> list[str]:
    tables_dir = Path(tables_dir)
    read = lambda f: pd.read_csv(tables_dir / f, dtype={"date": str}, low_memory=False)
    out = check_primary(read("primary-results.csv"), dates)
    out += check_path(read("path-attribution.csv"))
    out += check_classification(read("closure-classification.csv"), dates)
    out += check_daily(read("daily-results.csv"), dates)
    out += check_spread(read("spread-impact-results.csv"), dates)
    return out


def expected_dates(kind):
    import dataset as D
    return list(D.DEV[8:]) if kind == "dev" else list(D.TEST)


def validate_result_contents(run_dir, tables_dir) -> list[str]:
    """run-manifest 의 hash 와 표 내용을 검사한다."""
    run_dir, tables_dir = Path(run_dir), Path(tables_dir)
    m = json.loads((run_dir / "run-manifest.json").read_text(encoding="utf-8")) \
        if (run_dir / "run-manifest.json").exists() else None
    if m is None:
        return ["run-manifest.json missing"]
    dates = expected_dates(m["kind"])
    out = []
    if m.get("score_dates") != dates:
        out.append(f"run score dates {m.get('score_dates')} != required {dates}")
    for rel, h in m.get("prediction_hashes", {}).items():
        if not (run_dir / rel).exists() or PM.sha256_file(run_dir / rel) != h:
            out.append(f"prediction hash mismatch: {rel}")
    for rel, h in m.get("table_hashes", {}).items():
        if not (tables_dir / rel).exists() or PM.sha256_file(tables_dir / rel) != h:
            out.append(f"result table hash mismatch: {rel}")
    if set(m.get("table_hashes", {})) != set(TABLE_FILES):
        out.append("run manifest must hash every result table")
    if (run_dir / "predictions.parquet").exists():
        got = sorted(pd.read_parquet(run_dir / "predictions.parquet", columns=["date"]).date.unique())
        if got != dates:
            out.append(f"prediction dates {got} != required {dates}")
    return out + validate_tables(tables_dir, dates)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("freeze", "results", "dev-results"))
    ap.add_argument("--run-id", type=valid_run_id)
    a = ap.parse_args(argv)
    if a.mode in ("results", "dev-results") and not a.run_id:
        ap.error(f"--mode {a.mode} needs --run-id")
    if a.mode == "freeze" and a.run_id:
        ap.error("--mode freeze takes no --run-id")
    bad = {"freeze": lambda: verify_freeze(), "results": lambda: verify_results(a.run_id),
           "dev-results": lambda: verify_dev_results(a.run_id)}[a.mode]()
    for line in bad:
        print(line)
    print("변경 없음" if not bad else f"불일치 {len(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
