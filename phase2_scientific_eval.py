"""Phase 2 H1/H2 평가표 (설계 6·7절, 구현계획 Task 6). canonical 예측(phase2_config.PREDICTION_COLUMNS)만 입력으로 받는다.

주 IC 는 모두 pooled_within_day_rank_ic (continuous_metrics.point_metrics(dates=...), taskb_sec.metrics_from).
- H1  : 분해 Δ̂ = r̂_etf − r̂_nav, M10−M00. 전체 panel 을 Phase 1 형식으로 되돌려 run_research_models.qi_increment 를
        그대로 부르고(seed 0, N_BOOT), 그 결과에서 행을 고른다. 30분 블록·날짜 두 구간의 하한이 모두 0 초과면 통과.
        선택 구간(|z|≥1, |z|≥2)이 비면 그 h 만 scoped_subsets 로 남은 구간을 qi_increment 로 계산하고, 빈 구간은
        estimable=False·NA·n_rows=0·not_estimable_reason="no_rows" 행으로 채운다. 전체 구간이 비거나 M·target 이 빠지면 오류.
- H2-1: 직접 delta_gap 예측으로 C = −sign(z)·Δ, Ĉ = −sign(z)·Δ̂. z = 0 행은 C = 0 으로 포함 (taskb_sec ic_conv 와 같음).
        보조: MAE 차이(base − new), 괴리 축소(C > 0) AUC. 분해 방식은 robustness_method.
- H2-2: 분해 예측, z ≠ 0 행만. (IC(Ĉ_NAV^new, C_NAV) − IC(Ĉ_NAV^base, C_NAV)) − (IC(Ĉ_ETF^new, C_ETF) − IC(Ĉ_ETF^base, C_ETF)),
        C_NAV = sign(z)·r_nav, C_ETF = −sign(z)·r_etf. 네 IC 와 차이를 replicate 마다 같은 index 로 함께 다시 계산한다.
        부호 없는 경로 IC (Phase 1 ic_nav·ic_etf) 는 path 표의 bridge_to_phase1 점값으로 남긴다.
- H2-3: 분해 예측으로 Ĉ_ETF·Ĉ_NAV → phase2_targets 규칙의 원인 클래스. UNDEFINED(z = 0) 는 빼고 개수를 공개한다.
        macro-F1 차이와 balanced accuracy 차이 (같은 index). 항상 secondary_descriptive.
- H2 추론: phase2_inference.paired_stationary_interval (평균 블록 1,800초). 600·3,600초는 H2-1·H2-2 주 셀에만.

행 위계: analysis_role ∈ {confirmatory, robustness, secondary, exploratory}, variation_tags 는 세부 사유를 | 로 연결.
주 확증 셀은 H1 (fixed·h10·lightgbm·분해·M10−M00·전체·legacy), H2-1 (expanding·h10·lightgbm·직접 c_total·M10−M00·1800),
H2-2 (expanding·h10·lightgbm·분해 c_nav/c_etf·M10−M00·1800, H2-1 주 셀 통과 시 eligible) 세 개뿐이다.
결과는 부호나 구간으로 거르지 않는다.
"""
import json
import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

import run_research_models as RRM
from bootstrap_ci import N_BOOT
from continuous_metrics import point_metrics
from phase2_config import FEATURE_SETS, Phase2Config
from phase2_forecast import MODEL_KIND, validate_prediction_frame
from phase2_inference import paired_stationary_interval
from phase2_targets import add_closing_targets
from taskb_sec import DIRECT, SUBSETS, block_sums, metrics_from, resample_weights

CFG = Phase2Config()
TARGETS = ("delta_gap", "r_etf", "r_nav")
PREFIX = {"r_etf": "pe", "r_nav": "pn", "delta_gap": "pd"}
PHASE1_MODEL = {v: k for k, v in MODEL_KIND.items()}
COMPARISONS = tuple((new, base) for _, new, base in RRM.COMPARISONS)      # (M10, M00), (M11, M01)
REGION = {"전체": "all", "|z|≥1": "abs_z_ge_1", "|z|≥2": "abs_z_ge_2"}
CLASSES = ("NO_CLOSE", "ETF", "NAV")
PRIMARY_TAG = {"H1": "primary_confirmatory_legacy", "H2-1": "primary_confirmatory", "H2-2": "hierarchical_confirmatory"}
PRIMARY_METHOD = {"H1": "decomposed", "H2-1": "direct", "H2-2": "decomposed", "H2-3": "decomposed"}
SECONDARY_TAGS = {"secondary_horizon", "heterogeneity_gap_region", "bridge_to_phase1", "secondary_descriptive"}
EXPLORATORY_TAGS = {"exploratory_signal"}
LEGACY_INFERENCE = "legacy_30m_and_date"
STATIONARY_INFERENCE = "stationary"


@dataclass(frozen=True)
class ScientificTables:
    primary: pd.DataFrame
    path: pd.DataFrame
    classification: pd.DataFrame
    daily: pd.DataFrame


def path_increment_contrast(scores, new="M10", base="M00"):
    lookup = scores.set_index(["target", "feature_set"])["ic"]
    nav = lookup["r_nav", new] - lookup["r_nav", base]
    etf = lookup["r_etf", new] - lookup["r_etf", base]
    return float(nav - etf)


# ---------------------------------------------------------------- 행 위계

def tags_for(hypothesis, *, protocol, horizon, model_kind, method, comparison, region="all", block_seconds=None):
    """(variation_tags, 주 확증 셀 여부)."""
    primary_protocol = CFG.primary_protocol.get(hypothesis, "expanding")
    tags = []
    if protocol != primary_protocol:
        tags.append("robustness_protocol")
    if horizon != CFG.primary_horizon:
        tags.append("secondary_horizon")
    if model_kind != "lightgbm":
        tags.append("robustness_model")
    if comparison != "M10-M00":
        tags.append("robustness_featureset")
    if method != PRIMARY_METHOD[hypothesis]:
        tags.append("robustness_method")
    if region != "all":
        tags.append("heterogeneity_gap_region")
    if block_seconds is not None and block_seconds != CFG.stationary_block_seconds:
        tags.append("sensitivity_block")
    if hypothesis == "H2-3":
        return "|".join(["secondary_descriptive", *tags]), False
    if not tags:
        return PRIMARY_TAG[hypothesis], True
    return "|".join(tags), False


def role_of(tags: str) -> str:
    """1. 정확한 주 셀 → confirmatory, 2. exploratory tag → exploratory, 3. secondary tag → secondary, 4. 나머지 → robustness."""
    t = set(tags.split("|"))
    if tags in PRIMARY_TAG.values():
        return "confirmatory"
    if t & EXPLORATORY_TAGS:
        return "exploratory"
    if t & SECONDARY_TAGS:
        return "secondary"
    return "robustness"


def _ci_pass(table: pd.DataFrame) -> np.ndarray:
    """자기 구간 기준: H1 은 30분 블록·날짜 두 하한 모두 0 초과, H2 는 stationary 하한 0 초과."""
    lower = table["lower"].to_numpy(float) > 0
    legacy = (table["inference_method"] == LEGACY_INFERENCE).to_numpy()
    day = np.nan_to_num(table["lower_day"].to_numpy(float), nan=-np.inf) > 0
    return np.where(legacy, lower & day, lower)


def with_gate(table: pd.DataFrame) -> pd.DataFrame:
    """판정 열. gate_hypothesis·gate_passed: H2-2 만 ("H2-1", H2-1 주 셀 통과 여부), 나머지는 결측.
    confirmatory_eligible: H1·H2-1 주 셀 True, H2-2 주 셀 = gate_passed, 나머지 False.
    decision_pass: eligible 인 확증 행만 True/False, 그 밖(gate 가 닫힌 H2-2, 비확증 행)은 NA. 계산·보고는 그대로 둔다."""
    out = table.copy()
    ci = _ci_pass(out)
    tags = out.variation_tags.to_numpy()
    h21 = np.flatnonzero((out.hypothesis.to_numpy() == "H2-1") & (tags == PRIMARY_TAG["H2-1"]))
    passed = bool(len(h21) == 1 and ci[h21[0]])
    is_h22 = (out.hypothesis == "H2-2").to_numpy()
    out["gate_hypothesis"] = pd.array(["H2-1" if g else pd.NA for g in is_h22], dtype="string")
    out["gate_passed"] = pd.array([passed if g else pd.NA for g in is_h22], dtype="boolean")
    eligible = np.isin(tags, [PRIMARY_TAG["H1"], PRIMARY_TAG["H2-1"]]) | ((tags == PRIMARY_TAG["H2-2"]) & passed)
    out["confirmatory_eligible"] = eligible
    out["decision_pass"] = pd.array([bool(c) if e else pd.NA for c, e in zip(ci, eligible)], dtype="boolean")
    return out


def _hierarchy(hypothesis, **cell):
    tags, _ = tags_for(hypothesis, **cell)
    return {"analysis_role": role_of(tags), "variation_tags": tags}


# ---------------------------------------------------------------- 입력 정리

def _check_complete(pred):
    validate_prediction_frame(pred)
    for (protocol, model, h), g in pred.groupby(["protocol", "model_kind", "horizon"]):
        have = set(zip(g.target, g.feature_set))
        need = {(t, fs) for t in TARGETS for fs in FEATURE_SETS}
        if have != need:
            raise ValueError(f"incomplete prediction panel {protocol}/{model}/h{h}: missing {sorted(need - have)}")


def to_phase1_sec(pred: pd.DataFrame) -> pd.DataFrame:
    """canonical (protocol 하나) → Phase 1 초 단위 형식 (fold = 날짜 순번, time, h, r_etf, r_nav, z, pe|/pn|/pd| 열)."""
    if pred.protocol.nunique() != 1:
        raise ValueError("to_phase1_sec takes one protocol")
    _check_complete(pred)
    key = ["row_id", "horizon"]
    base = pred.drop_duplicates(key)[key + ["date", "timestamp", "z"]].set_index(key)
    for c in ("y_true", "z"):
        if pred.groupby(key + ["target"])[c].nunique().max() > 1:
            raise ValueError(f"{c} differs across models or feature sets")
    y = pred.drop_duplicates(key + ["target"]).pivot(index=key, columns="target", values="y_true")
    p = pred.pivot(index=key, columns=["target", "model_kind", "feature_set"], values="y_pred")
    p.columns = [f"{PREFIX[t]}|{PHASE1_MODEL[m]}|{fs}" for t, m, fs in p.columns]
    out = base.join(y[["r_etf", "r_nav"]]).join(p).reset_index()
    if out.isna().any().any():
        raise ValueError("prediction panel rows are not aligned across targets")
    dates = sorted(out.date.unique())
    out["fold"] = out.date.map({d: i for i, d in enumerate(dates)}).astype(int)
    out = out.rename(columns={"horizon": "h", "timestamp": "time"}).sort_values(["fold", "h", "time"], kind="stable")
    cols = ["fold", "h", "time", "r_etf", "r_nav", "z"] + sorted(c for c in out.columns if "|" in c)
    return out[cols].reset_index(drop=True)


def _panel(pred, protocol, model_kind, horizon):
    """(protocol, model, h) 하나의 넓은 표: date, timestamp, z, y_<target>, p_<target>_<fs>."""
    g = pred[(pred.protocol == protocol) & (pred.model_kind == model_kind) & (pred.horizon == horizon)]
    base = g.drop_duplicates("row_id").set_index("row_id")[["date", "timestamp", "z"]]
    y = g.drop_duplicates(["row_id", "target"]).pivot(index="row_id", columns="target", values="y_true")
    y.columns = [f"y_{c}" for c in y.columns]
    p = g.pivot(index="row_id", columns=["target", "feature_set"], values="y_pred")
    p.columns = [f"p_{t}_{fs}" for t, fs in p.columns]
    out = base.join(y).join(p)
    if out.isna().any().any():
        raise ValueError("prediction panel rows are not aligned across targets")
    return out.sort_values(["date", "timestamp"]).reset_index(drop=True)


def _cells(pred):
    for protocol in sorted(pred.protocol.unique()):
        for model_kind in sorted(pred.model_kind.unique()):
            for horizon in sorted(pred.horizon.unique()):
                yield protocol, model_kind, int(horizon)


# ---------------------------------------------------------------- H1 legacy

def _legacy_counts(sec_h, model, suffix, zmin, new, base):
    """qi_increment 와 같은 Phase 1 함수·seed 0·N_BOOT 로 유한한 replicate 수만 다시 센다 (구간은 다시 계산하지 않음)."""
    a, folds = block_sums(sec_h, model, new + suffix, zmin)
    b, _ = block_sums(sec_h, model, base + suffix, zmin)
    out = {"n_rows": int(a[:, 0].sum())}
    for unit in ("block", "day"):
        w = resample_weights(folds, unit, N_BOOT, 0)
        out[unit] = int(np.isfinite(metrics_from(w @ a)["ic"] - metrics_from(w @ b)["ic"]).sum())
    return out


ALL_REGION = next(k for k, zmin in SUBSETS.items() if not zmin > 0)     # taskb_sec.block_sums: zmin > 0 일 때만 거른다
_SUBSET_LOCK = threading.Lock()


@contextmanager
def scoped_subsets(keep):
    """qi_increment 를 부르는 동안만 run_research_models.SUBSETS 를 keep 구간만 남긴 새 dict 로 바꾼다.
    원래 객체는 in-place 수정하지 않고 finally 에서 identity 까지 되돌린다. 중첩·병렬 실행은 거부한다 (평가는 별도 프로세스)."""
    if ALL_REGION not in keep:
        raise ValueError(f"the {ALL_REGION} region can never be removed")
    if not _SUBSET_LOCK.acquire(blocking=False):
        raise RuntimeError("scoped_subsets is not re-entrant: run one evaluation per process")
    original = RRM.SUBSETS
    try:
        RRM.SUBSETS = {k: v for k, v in original.items() if k in keep}
        yield
    finally:
        RRM.SUBSETS = original
        _SUBSET_LOCK.release()


def region_counts(sec_h) -> dict:
    """구간별 표본 수. 동결된 taskb_sec.block_sums 의 predicate 를 그대로 쓴다 (임계값을 다시 구현하지 않음)."""
    model, group = next(tuple(c.split("|")[1:]) for c in sec_h.columns if c.startswith("pe|"))
    counts = {}
    for label, zmin in RRM.SUBSETS.items():
        a, _ = block_sums(sec_h, model, group, zmin)
        counts[label] = int(a[:, 0].sum()) if len(a) else 0
    if counts[ALL_REGION] == 0:
        raise ValueError("no rows in the full region: fatal data error")
    return counts


def legacy_rescore(sec) -> tuple[pd.DataFrame, list]:
    """qi_increment 결과와 (h, 비어 있는 선택 구간) 목록. 모든 구간이 있으면 qi_increment 를 그대로,
    빈 선택 구간이 있는 h 만 scoped_subsets 로 남은 구간을 계산한다. 계산 가능한 행은 qi_increment 출력 그대로다."""
    if len(sec) == 0:
        raise ValueError("no rows in the full region: fatal data error")
    empty ={h: [k for k, n in region_counts(s).items() if n == 0] for h, s in sec.groupby("h")}
    if not any(empty.values()):
        return RRM.qi_increment(sec), []
    parts, missing = [], []
    for h, s in sec.groupby("h"):
        if empty[h]:
            with scoped_subsets([k for k in RRM.SUBSETS if k not in empty[h]]):
                parts.append(RRM.qi_increment(s))
            missing += [(int(h), k) for k in empty[h]]
        else:
            parts.append(RRM.qi_increment(s))
    return pd.concat(parts, ignore_index=True), missing


def _not_estimable_rows(protocol, missing, models):
    rows = []
    for h, label in missing:
        for model in models:
            for method in ("decomposed", "direct"):
                for _, new, base in RRM.COMPARISONS:
                    cell = dict(protocol=protocol, horizon=h, model_kind=MODEL_KIND[model], method=method,
                                comparison=f"{new}-{base}", region=REGION[label])
                    rows.append({"hypothesis": "H1", **cell, "target": "delta_gap",
                                 "metric": "pooled_within_day_rank_ic_diff", "inference_method": LEGACY_INFERENCE,
                                 "mean_block_seconds": pd.NA, "estimable": False, "not_estimable_reason": "no_rows",
                                 "estimate": np.nan, "lower": np.nan, "upper": np.nan, "lower_day": np.nan,
                                 "upper_day": np.nan, "n_boot_requested": N_BOOT, "n_boot_valid": pd.NA,
                                 "n_boot_dropped": pd.NA, "n_boot_valid_day": pd.NA, "n_boot_dropped_day": pd.NA,
                                 "n_rows": 0, "n_days": 0, "n_days_positive": 0, "daily_effects": json.dumps({}),
                                 **_hierarchy("H1", **cell)})
    return rows


def h1_legacy_table(predictions, seed=0, n_boot=2000):
    if seed != 0 or n_boot != N_BOOT:
        raise ValueError(f"H1 legacy rescorer is fixed at seed 0, N_BOOT={N_BOOT}")
    rows = []
    for protocol, g in predictions.groupby("protocol"):
        sec = to_phase1_sec(g)
        q, missing = legacy_rescore(sec)
        rows += _not_estimable_rows(protocol, missing, sorted(q.model.unique()))
        dates = sorted(g.date.unique())
        for r in q.to_dict("records"):
            method = r["method"]
            cell = dict(protocol=protocol, horizon=int(r["h"]), model_kind=MODEL_KIND[r["model"]], method=method,
                        comparison=f"{r['new']}-{r['base']}", region=REGION[r["구간"]])
            suffix = DIRECT if method == "direct" else ""
            n = _legacy_counts(sec[sec.h == r["h"]], r["model"], suffix, SUBSETS[r["구간"]], r["new"], r["base"])
            daily = {dates[int(k[3:])]: float(v) for k, v in r.items()
                     if k.startswith("day") and k[3:].isdigit() and pd.notna(v)}
            rows.append({"hypothesis": "H1", **cell, "target": "delta_gap", "metric": "pooled_within_day_rank_ic_diff",
                         "inference_method": LEGACY_INFERENCE, "mean_block_seconds": pd.NA,
                         "estimable": True, "not_estimable_reason": pd.NA,
                         "estimate": float(r["dIC"]), "lower": float(r["lo_block"]), "upper": float(r["hi_block"]),
                         "lower_day": float(r["lo_day"]), "upper_day": float(r["hi_day"]),
                         "n_boot_requested": N_BOOT, "n_boot_valid": n["block"], "n_boot_dropped": N_BOOT - n["block"],
                         "n_boot_valid_day": n["day"], "n_boot_dropped_day": N_BOOT - n["day"],
                         "n_rows": n["n_rows"], "n_days": len(daily), "n_days_positive": int(r["wins"]),
                         "ic_new": float(r["ic_new"]), "ic_base": float(r["ic_base"]), "d_err_red": float(r["dErr"]),
                         "lodo_min": float(r["lodo_min"]), "lodo_max": float(r["lodo_max"]),
                         "daily_effects": json.dumps(daily, sort_keys=True),
                         **_hierarchy("H1", **cell)})
    return with_gate(pd.DataFrame(rows))


# ---------------------------------------------------------------- H2 통계량

def _ic(y, p, dates):
    return point_metrics(y, p, dates=dates)["ic"]


def _ic_diff(f):
    d = f["date"].to_numpy()
    return float(_ic(f["y"], f["p_new"], d) - _ic(f["y"], f["p_base"], d))


def _signed_path_contrast(f):
    d = f["date"].to_numpy()
    scores = pd.DataFrame([
        {"target": t, "feature_set": fs, "ic": _ic(f[f"c_{t}"], f[f"h_{t}_{fs}"], d)}
        for t in ("r_nav", "r_etf") for fs in ("new", "base")])
    return path_increment_contrast(scores, new="new", base="base")


def _class_metric(metric):
    def stat(f):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(metric(f["true"], f["pred_new"]) - metric(f["true"], f["pred_base"]))
    return stat


_MACRO_F1 = lambda y, p: f1_score(y, p, labels=list(CLASSES), average="macro", zero_division=0)
_BAL_ACC = balanced_accuracy_score


def _interval(frame, statistic, *, block_seconds, n_boot, seed):
    r = paired_stationary_interval(frame, statistic=statistic, mean_block=block_seconds, n_boot=n_boot, seed=seed)
    daily = {str(d): float(statistic(g)) for d, g in frame.groupby("date")}
    return {"inference_method": STATIONARY_INFERENCE, "mean_block_seconds": int(block_seconds), "estimable": True,
            "not_estimable_reason": pd.NA, "estimate": r.estimate,
            "lower": r.lower, "upper": r.upper, "lower_day": np.nan, "upper_day": np.nan,
            "n_boot_requested": r.n_boot_requested, "n_boot_valid": r.n_boot_valid, "n_boot_dropped": r.n_boot_dropped,
            "n_boot_valid_day": np.nan, "n_boot_dropped_day": np.nan,
            "n_rows": int(len(frame)), "n_days": len(daily), "n_days_positive": int(sum(v > 0 for v in daily.values())),
            "daily_effects": json.dumps(daily, sort_keys=True)}


def _h2_1_frame(w, method, new, base):
    s = -np.sign(w.z.to_numpy())
    pred = (lambda fs: w[f"p_delta_gap_{fs}"]) if method == "direct" else (
        lambda fs: w[f"p_r_etf_{fs}"] - w[f"p_r_nav_{fs}"])
    return pd.DataFrame({"date": w.date, "timestamp": w.timestamp, "y": s * w.y_delta_gap.to_numpy(),
                         "p_new": s * pred(new).to_numpy(), "p_base": s * pred(base).to_numpy()})


def _h2_1_secondary(f):
    d = f["date"].to_numpy()
    mae = lambda p: point_metrics(f["y"], f[p], dates=d)["mae"]
    closing = (f["y"] > 0).to_numpy()
    auc = {k: roc_auc_score(closing, f[p]) if 0 < closing.sum() < len(closing) else np.nan
           for k, p in (("new", "p_new"), ("base", "p_base"))}
    return {"mae_diff": float(mae("p_base") - mae("p_new")), "auc_new": float(auc["new"]),
            "auc_base": float(auc["base"]), "auc_diff": float(auc["new"] - auc["base"])}


def _h2_2_frame(w, new, base):
    w = w[w.z.to_numpy() != 0]
    s = np.sign(w.z.to_numpy())
    sign = {"r_nav": s, "r_etf": -s}
    out = {"date": w.date, "timestamp": w.timestamp}
    for t in ("r_nav", "r_etf"):
        out[f"c_{t}"] = sign[t] * w[f"y_{t}"].to_numpy()
        for k, fs in (("new", new), ("base", base)):
            out[f"h_{t}_{k}"] = sign[t] * w[f"p_{t}_{fs}"].to_numpy()
    return pd.DataFrame(out)


def _causes(w, cols):
    return add_closing_targets(pd.DataFrame({"z": w.z.to_numpy(), "r_etf": w[cols[0]].to_numpy(),
                                             "r_nav": w[cols[1]].to_numpy()}))["cause"].to_numpy()


def _h2_3_frame(w, new, base):
    w = w[w.z.to_numpy() != 0]
    return pd.DataFrame({"date": w.date, "timestamp": w.timestamp, "true": _causes(w, ("y_r_etf", "y_r_nav")),
                         "pred_new": _causes(w, (f"p_r_etf_{new}", f"p_r_nav_{new}")),
                         "pred_base": _causes(w, (f"p_r_etf_{base}", f"p_r_nav_{base}"))})


def _h2_rows(predictions, *, block_seconds, seed, n_boot, primary_only=False):
    rows = []
    for protocol, model_kind, horizon in _cells(predictions):
        w = None
        for new, base in COMPARISONS:
            comparison = f"{new}-{base}"
            for hyp, method in (("H2-1", "direct"), ("H2-1", "decomposed"), ("H2-2", "decomposed")):
                cell = dict(protocol=protocol, horizon=horizon, model_kind=model_kind, method=method,
                            comparison=comparison, region="all", block_seconds=block_seconds)
                if primary_only and not tags_for(hyp, **{**cell, "block_seconds": CFG.stationary_block_seconds})[1]:
                    continue
                if w is None:
                    w = _panel(predictions, protocol, model_kind, horizon)
                if hyp == "H2-1":
                    f = _h2_1_frame(w, method, new, base)
                    res = _interval(f, _ic_diff, block_seconds=block_seconds, n_boot=n_boot, seed=seed)
                    res |= {"ic_new": _ic(f.y, f.p_new, f.date.to_numpy()),
                            "ic_base": _ic(f.y, f.p_base, f.date.to_numpy())} | _h2_1_secondary(f)
                    target, metric = "c_total", "pooled_within_day_rank_ic_diff"
                else:
                    f = _h2_2_frame(w, new, base)
                    res = _interval(f, _signed_path_contrast, block_seconds=block_seconds, n_boot=n_boot, seed=seed)
                    target, metric = "c_nav-c_etf", "signed_path_ic_contrast"
                cell.pop("block_seconds")
                rows.append({"hypothesis": hyp, **cell, "target": target, "metric": metric, **res,
                             **_hierarchy(hyp, **cell, block_seconds=block_seconds)})
    return rows


def h2_continuous_table(predictions, block_seconds=1800, seed=0, n_boot=2000):
    _check_complete(predictions)
    return with_gate(pd.DataFrame(_h2_rows(predictions, block_seconds=block_seconds, seed=seed, n_boot=n_boot)))


def _classification_detail(predictions):
    rows = []
    for protocol, model_kind, horizon in _cells(predictions):
        w = _panel(predictions, protocol, model_kind, horizon)
        nz = w[w.z.to_numpy() != 0]
        true = _causes(nz, ("y_r_etf", "y_r_nav"))
        for fs in FEATURE_SETS:
            pred = _causes(nz, (f"p_r_etf_{fs}", f"p_r_nav_{fs}"))
            cm = confusion_matrix(true, pred, labels=list(CLASSES))
            cell = dict(protocol=protocol, horizon=horizon, model_kind=model_kind, method="decomposed",
                        comparison="M10-M00", block_seconds=CFG.stationary_block_seconds)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ba = float(_BAL_ACC(true, pred))
            rows.append({"protocol": protocol, "horizon": horizon, "model_kind": model_kind, "feature_set": fs,
                         "n_rows": int(len(nz)), "n_undefined": int((w.z.to_numpy() == 0).sum()),
                         **{f"n_true_{c}": int((true == c).sum()) for c in CLASSES},
                         **{f"n_pred_{c}": int((pred == c).sum()) for c in CLASSES},
                         **{f"cm_{a}_{b}": int(cm[i, j]) for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES)},
                         "macro_f1": float(_MACRO_F1(true, pred)), "balanced_accuracy": ba,
                         **_hierarchy("H2-3", **cell)})
    return pd.DataFrame(rows)


def cause_classification_table(predictions, block_seconds=1800, seed=0, n_boot=2000):
    """(H2-3 bootstrap 행, 클래스별 표본 수·confusion matrix 상세표)."""
    _check_complete(predictions)
    rows = []
    for protocol, model_kind, horizon in _cells(predictions):
        w = _panel(predictions, protocol, model_kind, horizon)
        for new, base in COMPARISONS:
            f = _h2_3_frame(w, new, base)
            cell = dict(protocol=protocol, horizon=horizon, model_kind=model_kind, method="decomposed",
                        comparison=f"{new}-{base}", region="all")
            for metric, fn in (("macro_f1_diff", _MACRO_F1), ("balanced_accuracy_diff", _BAL_ACC)):
                res = _interval(f, _class_metric(fn), block_seconds=block_seconds, n_boot=n_boot, seed=seed)
                rows.append({"hypothesis": "H2-3", **cell, "target": "cause", "metric": metric, **res,
                             "n_undefined": int((w.z.to_numpy() == 0).sum()),
                             **_hierarchy("H2-3", **cell, block_seconds=block_seconds)})
    return with_gate(pd.DataFrame(rows)), _classification_detail(predictions)


def _path_table(predictions):
    """경로별 IC 점값: signed (C_NAV·C_ETF, z ≠ 0, H2-2 정의) 와 raw (r_nav·r_etf, 모든 행, Phase 1 ic_nav·ic_etf = bridge)."""
    rows = []
    for protocol, model_kind, horizon in _cells(predictions):
        w = _panel(predictions, protocol, model_kind, horizon)
        nz = w[w.z.to_numpy() != 0]
        s = np.sign(nz.z.to_numpy())
        ic = {}
        for fs in FEATURE_SETS:
            for t, sign in (("r_nav", s), ("r_etf", -s)):
                ic["signed", t, fs] = _ic(sign * nz[f"y_{t}"].to_numpy(), sign * nz[f"p_{t}_{fs}"].to_numpy(),
                                          nz.date.to_numpy())
                ic["raw", t, fs] = _ic(w[f"y_{t}"], w[f"p_{t}_{fs}"], w.date.to_numpy())
        for kind, n in (("signed", len(nz)), ("raw", len(w))):
            hyp_tags = lambda comparison: (
                _hierarchy("H2-2", protocol=protocol, horizon=horizon, model_kind=model_kind, method="decomposed",
                           comparison=comparison) if kind == "signed" else
                {"analysis_role": "secondary", "variation_tags": "|".join(
                    ["bridge_to_phase1"] + [x for x in tags_for("H2-2", protocol=protocol, horizon=horizon,
                                                                model_kind=model_kind, method="decomposed",
                                                                comparison=comparison)[0].split("|")
                                            if x != PRIMARY_TAG["H2-2"]])})
            definition = {"signed": "signed_closing_contribution", "raw": "raw_return"}[kind]
            for fs in FEATURE_SETS:
                for t in ("r_nav", "r_etf"):
                    rows.append({"protocol": protocol, "horizon": horizon, "model_kind": model_kind,
                                 "path_definition": definition, "path": t, "feature_set": fs, "comparison": "",
                                 "value": float(ic[kind, t, fs]), "n_rows": n,
                                 **hyp_tags("M10-M00" if fs in ("M00", "M10") else "M11-M01")})
            for new, base in COMPARISONS:
                comparison = f"{new}-{base}"
                inc = {t: ic[kind, t, new] - ic[kind, t, base] for t in ("r_nav", "r_etf")}
                for path, v in (("r_nav_increment", inc["r_nav"]), ("r_etf_increment", inc["r_etf"]),
                                ("contrast", inc["r_nav"] - inc["r_etf"])):
                    rows.append({"protocol": protocol, "horizon": horizon, "model_kind": model_kind,
                                 "path_definition": definition, "path": path, "feature_set": "",
                                 "comparison": comparison, "value": float(v), "n_rows": n, **hyp_tags(comparison)})
    return pd.DataFrame(rows)


def daily_spearman_table(predictions):
    """보조 지표: 날짜별 Spearman IC. 주 IC (pooled_within_day_rank_ic) 를 대신하지 않는다."""
    rows = []
    keys = ["date", "protocol", "model_kind", "feature_set", "target", "horizon"]
    for k, g in predictions.groupby(keys):
        rows.append(dict(zip(keys, k)) | {"daily_spearman_ic": float(stats.spearmanr(g.y_true, g.y_pred).statistic),
                                          "n_rows": int(len(g)), "analysis_role": "secondary",
                                          "variation_tags": "daily_spearman_secondary"})
    return pd.DataFrame(rows)


def build_scientific_tables(predictions, *, seed=0, n_boot=2000):
    """네 표를 모두 돌려준다. 부호나 신뢰구간으로 거르지 않는다. n_boot·seed 는 H2 stationary bootstrap 용 (H1 은 Phase 1 고정값)."""
    _check_complete(predictions)
    h2 = _h2_rows(predictions, block_seconds=CFG.stationary_block_seconds, seed=seed, n_boot=n_boot)
    for block in CFG.stationary_sensitivity_seconds:
        h2 += _h2_rows(predictions, block_seconds=block, seed=seed, n_boot=n_boot, primary_only=True)
    h23, detail = cause_classification_table(predictions, seed=seed, n_boot=n_boot)
    primary = pd.concat([h1_legacy_table(predictions), pd.DataFrame(h2), h23], ignore_index=True)
    primary = with_gate(primary)
    return ScientificTables(primary=primary, path=_path_table(predictions), classification=detail,
                            daily=daily_spearman_table(predictions))
