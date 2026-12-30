import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import dataset as D
from continuous_metrics import point_metrics
import run_research_models as _RRM
from phase2_scientific_eval import (ScientificTables, build_scientific_tables, cause_classification_table,
                                    daily_spearman_table, h1_legacy_table, h2_continuous_table, legacy_rescore,
                                    path_increment_contrast, region_counts, scoped_subsets, tags_for, to_phase1_sec,
                                    with_gate)

ORIGINAL_SUBSETS = _RRM.SUBSETS

FEATURE_SETS = ("M00", "M10", "M01", "M11")
NOISE = {"M00": 0.6, "M10": 0.9, "M01": 0.5, "M11": 0.4}      # M10 이 M00 보다 나쁨 → 음의 효과도 나와야 한다


def test_path_increment_contrast_is_nav_increment_minus_etf_increment():
    scores = pd.DataFrame({
        "target": ["r_nav", "r_nav", "r_etf", "r_etf"],
        "feature_set": ["M00", "M10", "M00", "M10"],
        "ic": [0.30, 0.34, 0.16, 0.162],
    })
    assert path_increment_contrast(scores) == (0.34 - 0.30) - (0.162 - 0.16)


def make_complete_panel(*, seed=0, dates=("20260921", "20260922"), n_per_day=60, protocols=("expanding", "fixed"),
                        zero_z_rows=0):
    """qi_increment 의 전체 입력 계약을 만족하는 canonical 예측: 날짜 ≥ 2, |z| = 0.5·1.5·2.5 양·음, 네 feature set, 세 target."""
    rng = np.random.default_rng(seed)
    zs = np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5])
    rows = []
    for protocol in protocols:
        for date in dates:
            t = pd.Timestamp(date) + pd.Timedelta(hours=9) + pd.to_timedelta(np.arange(n_per_day) * 60, unit="s")
            z = zs[np.arange(n_per_day) % len(zs)].copy()
            z[:zero_z_rows] = 0.0
            for h in (10, 30):
                r_etf, r_nav = rng.normal(size=n_per_day), rng.normal(size=n_per_day)
                truth = {"r_etf": r_etf, "r_nav": r_nav, "delta_gap": r_etf - r_nav}
                for model_kind in ("lightgbm", "ridge"):
                    for fs in FEATURE_SETS:
                        for target, y in truth.items():
                            pred = y + rng.normal(scale=NOISE[fs], size=n_per_day)
                            rows.append(pd.DataFrame({
                                "date": date, "timestamp": t, "origin": date, "protocol": protocol,
                                "model_kind": model_kind, "feature_set": fs, "target": target, "horizon": h,
                                "y_true": y, "y_pred": pred, "z": z,
                                "row_id": [f"{date}T{x:%H:%M:%S}" for x in t]}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def tables():
    return build_scientific_tables(make_complete_panel(), n_boot=50)


def test_scientific_outputs_include_negative_results(tables):
    assert isinstance(tables, ScientificTables)
    p = tables.primary
    assert {"H1", "H2-1", "H2-2", "H2-3"}.issubset(set(p["hypothesis"]))
    assert {10, 30}.issubset(set(p["horizon"]))
    assert {"expanding", "fixed"}.issubset(set(p["protocol"]))
    assert (p["estimate"] < 0).any() and (p["estimate"] > 0).any()       # 부호로 거르지 않는다
    for c in ("analysis_role", "variation_tags", "confirmatory_eligible", "n_boot_requested", "n_boot_valid",
              "n_boot_dropped"):
        assert c in p and p[c].notna().all(), c
    for c in ("gate_hypothesis", "gate_passed"):
        assert p.loc[p.hypothesis == "H2-2", c].notna().all()
        assert p.loc[p.hypothesis != "H2-2", c].isna().all()
    assert (p.loc[p.hypothesis == "H2-2", "gate_hypothesis"] == "H2-1").all()
    assert p.loc[p.confirmatory_eligible, "decision_pass"].notna().all()
    assert p.loc[~p.confirmatory_eligible, "decision_pass"].isna().all()
    assert set(p["analysis_role"]) <= {"confirmatory", "robustness", "secondary", "exploratory"}


def test_exactly_three_confirmatory_cells(tables):
    p = tables.primary
    conf = p[p["analysis_role"] == "confirmatory"]
    assert sorted(conf["variation_tags"]) == ["hierarchical_confirmatory", "primary_confirmatory",
                                              "primary_confirmatory_legacy"]
    h1 = conf[conf.hypothesis == "H1"].iloc[0]
    assert (h1.protocol, h1.horizon, h1.model_kind, h1.method, h1.comparison, h1.region, h1.inference_method) == (
        "fixed", 10, "lightgbm", "decomposed", "M10-M00", "all", "legacy_30m_and_date")
    assert pd.isna(h1.mean_block_seconds)
    h21 = conf[conf.hypothesis == "H2-1"].iloc[0]
    assert (h21.protocol, h21.horizon, h21.model_kind, h21.method, h21.target, h21.mean_block_seconds) == (
        "expanding", 10, "lightgbm", "direct", "c_total", 1800)
    h22 = conf[conf.hypothesis == "H2-2"].iloc[0]
    assert (h22.protocol, h22.method, h22.target, h22.mean_block_seconds) == ("expanding", "decomposed", "c_nav-c_etf", 1800)
    assert bool(h22.confirmatory_eligible) == bool(h21.decision_pass)
    assert h22.gate_hypothesis == "H2-1" and bool(h22.gate_passed) == bool(h21.decision_pass)
    assert bool(h1.confirmatory_eligible) and bool(h21.confirmatory_eligible)
    others = p.drop(conf.index)
    assert not others["confirmatory_eligible"].any()
    assert not p[p.hypothesis == "H2-3"]["confirmatory_eligible"].any()
    assert (p[p.hypothesis == "H2-3"]["analysis_role"] == "secondary").all()
    assert h1.decision_pass == bool(h1.lower > 0 and h1.lower_day > 0)
    assert h21.decision_pass == bool(h21.lower > 0)
    if h22.gate_passed:
        assert h22.decision_pass == bool(h22.lower > 0)
    else:
        assert pd.isna(h22.decision_pass)                                         # gate 가 닫힌 H2-2


def test_fixed_h30_row_is_secondary_with_fixed_tag_order(tables):
    p = tables.primary
    r = p[(p.hypothesis == "H2-1") & (p.protocol == "fixed") & (p.horizon == 30) & (p.model_kind == "lightgbm")
          & (p.method == "direct") & (p.comparison == "M10-M00")].iloc[0]
    assert (r.analysis_role, r.variation_tags) == ("secondary", "robustness_protocol|secondary_horizon")
    assert pd.isna(r.decision_pass) and not r.confirmatory_eligible


def test_sensitivity_blocks_only_for_primary_cells(tables):
    p = tables.primary
    sens = p[p["variation_tags"].str.contains("sensitivity_block")]
    assert sorted(sens["mean_block_seconds"]) == [600, 600, 3600, 3600]
    assert set(sens["hypothesis"]) == {"H2-1", "H2-2"}
    assert (sens["protocol"] == "expanding").all() and (sens["horizon"] == 10).all()
    assert (sens["model_kind"] == "lightgbm").all() and (sens["comparison"] == "M10-M00").all()
    assert (sens["analysis_role"] == "robustness").all() and not sens["confirmatory_eligible"].any()


def test_tags_join_multiple_variations():
    tags, primary = tags_for("H2-1", protocol="fixed", horizon=30, model_kind="ridge", method="direct",
                             comparison="M10-M00", block_seconds=1800)
    assert tags == "robustness_protocol|secondary_horizon|robustness_model" and not primary
    tags, primary = tags_for("H1", protocol="fixed", horizon=10, model_kind="lightgbm", method="direct",
                             comparison="M10-M00", region="abs_z_ge_1")
    assert tags == "robustness_method|heterogeneity_gap_region" and not primary
    tags, primary = tags_for("H2-1", protocol="expanding", horizon=10, model_kind="lightgbm", method="decomposed",
                             comparison="M11-M01", block_seconds=1800)
    assert tags == "robustness_featureset|robustness_method"
    tags, primary = tags_for("H2-3", protocol="expanding", horizon=10, model_kind="lightgbm", method="decomposed",
                             comparison="M10-M00", block_seconds=1800)
    assert tags == "secondary_descriptive" and not primary


def test_h2_2_gate_follows_h2_1_primary_without_suppressing_results():
    base = pd.DataFrame([
        {"hypothesis": "H1", "variation_tags": "primary_confirmatory_legacy", "inference_method": "legacy_30m_and_date",
         "lower": 0.02, "lower_day": -0.01},
        {"hypothesis": "H2-1", "variation_tags": "primary_confirmatory", "inference_method": "stationary", "lower": 0.01,
         "lower_day": np.nan},
        {"hypothesis": "H2-2", "variation_tags": "hierarchical_confirmatory", "inference_method": "stationary", "lower": -0.2,
         "lower_day": np.nan},
        {"hypothesis": "H2-2", "variation_tags": "secondary_horizon", "inference_method": "stationary", "lower": 0.3,
         "lower_day": np.nan},
    ])
    out = with_gate(base)
    assert out["gate_hypothesis"][:2].isna().all() and out["gate_passed"][:2].isna().all()   # 선행 가설이 없는 행
    assert list(out["gate_hypothesis"][2:]) == ["H2-1", "H2-1"]
    assert list(out["gate_passed"][2:]) == [True, True]
    assert list(out["confirmatory_eligible"]) == [True, True, True, False]
    assert out["decision_pass"][0] == False                                   # H1 은 날짜 하한도 0 초과여야 한다
    assert out["decision_pass"][1] == True and out["decision_pass"][2] == False   # H2-2 는 자기 결과가 나빠도 확증 행
    assert pd.isna(out["decision_pass"][3])
    failed = base.assign(lower=[0.02, -0.01, 0.5, 0.5])
    out = with_gate(failed)
    assert not out["confirmatory_eligible"][2] and not out["gate_passed"][2]
    assert pd.isna(out["decision_pass"][2])                                   # gate 가 닫힌 H2-2
    assert len(out) == 4 and out["lower"][2] == 0.5                           # 계산·보고는 그대로


def signed_frame(panel, protocol, h, model, drop_zero):
    g = panel[(panel.protocol == protocol) & (panel.horizon == h) & (panel.model_kind == model)]
    w = g.pivot_table(index=["row_id", "date", "z"], columns=["target", "feature_set"], values="y_pred")
    y = g[g.feature_set == "M00"].pivot_table(index=["row_id", "date", "z"], columns="target", values="y_true")
    w = w.reset_index()
    y = y.reset_index()
    if drop_zero:
        keep = y.z != 0
        w, y = w[keep.to_numpy()], y[keep]
    return w, y


def test_h2_2_uses_signed_contributions_on_nonzero_z_rows():
    panel = make_complete_panel(seed=3, protocols=("expanding",), zero_z_rows=5)
    t = h2_continuous_table(panel, n_boot=20)
    row = t[(t.hypothesis == "H2-2") & (t.variation_tags == "hierarchical_confirmatory")].iloc[0]
    w, y = signed_frame(panel, "expanding", 10, "lightgbm", drop_zero=True)
    s = np.sign(y.z.to_numpy())
    dates = y.date.to_numpy()
    ic = lambda yy, pp: point_metrics(yy, pp, dates=dates)["ic"]
    c_nav, c_etf = s * y["r_nav"].to_numpy(), -s * y["r_etf"].to_numpy()
    nav = ic(c_nav, s * w[("r_nav", "M10")].to_numpy()) - ic(c_nav, s * w[("r_nav", "M00")].to_numpy())
    etf = ic(c_etf, -s * w[("r_etf", "M10")].to_numpy()) - ic(c_etf, -s * w[("r_etf", "M00")].to_numpy())
    assert abs(row.estimate - (nav - etf)) < 1e-12
    assert row.n_rows == len(y) == 2 * (60 - 5)
    raw = (ic(y["r_nav"], w[("r_nav", "M10")]) - ic(y["r_nav"], w[("r_nav", "M00")])
           - ic(y["r_etf"], w[("r_etf", "M10")]) + ic(y["r_etf"], w[("r_etf", "M00")]))
    assert abs(row.estimate - raw) > 1e-6                                          # 부호 없는 경로 IC 와 다르다


def test_h2_1_direct_uses_c_total_and_keeps_zero_z_rows():
    panel = make_complete_panel(seed=4, protocols=("expanding",), zero_z_rows=5)
    t = h2_continuous_table(panel, n_boot=20)
    row = t[(t.hypothesis == "H2-1") & (t.variation_tags == "primary_confirmatory")].iloc[0]
    w, y = signed_frame(panel, "expanding", 10, "lightgbm", drop_zero=False)
    s = -np.sign(y.z.to_numpy())
    c = s * y["delta_gap"].to_numpy()
    dates = y.date.to_numpy()
    est = (point_metrics(c, s * w[("delta_gap", "M10")].to_numpy(), dates=dates)["ic"]
           - point_metrics(c, s * w[("delta_gap", "M00")].to_numpy(), dates=dates)["ic"])
    assert abs(row.estimate - est) < 1e-12
    assert row.n_rows == 120
    assert (row.n_boot_requested, row.n_boot_valid + row.n_boot_dropped) == (20, 20)
    for c_ in ("mae_diff", "auc_new", "auc_base", "auc_diff"):
        assert np.isfinite(row[c_])
    assert set(json.loads(row.daily_effects)) == {"20260921", "20260922"}


def test_h2_3_excludes_undefined_and_reports_counts():
    panel = make_complete_panel(seed=5, protocols=("expanding",), zero_z_rows=4)
    prim, detail = cause_classification_table(panel, n_boot=20)
    assert set(prim["metric"]) == {"macro_f1_diff", "balanced_accuracy_diff"}
    assert not prim["confirmatory_eligible"].any()
    d = detail[(detail.horizon == 10) & (detail.model_kind == "lightgbm") & (detail.feature_set == "M00")].iloc[0]
    assert d.n_undefined == 2 * 4
    assert d.n_true_NO_CLOSE + d.n_true_ETF + d.n_true_NAV == 2 * (60 - 4)
    cm = sum(d[f"cm_{a}_{b}"] for a in ("NO_CLOSE", "ETF", "NAV") for b in ("NO_CLOSE", "ETF", "NAV"))
    assert cm == 2 * (60 - 4)


def test_daily_spearman_is_secondary_and_matches_scipy():
    panel = make_complete_panel(seed=6, protocols=("fixed",))
    d = daily_spearman_table(panel)
    g = panel[(panel.date == "20260921") & (panel.model_kind == "ridge") & (panel.feature_set == "M11")
              & (panel.target == "r_nav") & (panel.horizon == 30)]
    r = d[(d.date == "20260921") & (d.model_kind == "ridge") & (d.feature_set == "M11") & (d.target == "r_nav")
          & (d.horizon == 30)].iloc[0]
    assert abs(r.daily_spearman_ic - stats.spearmanr(g.y_true, g.y_pred).statistic) < 1e-12
    assert (d["analysis_role"] == "secondary").all()
    assert "ic" not in d.columns


def test_h1_rejects_missing_required_inputs():
    panel = make_complete_panel(protocols=("fixed",))
    with pytest.raises(ValueError):
        h1_legacy_table(panel[panel.feature_set.isin(["M00", "M10"])])          # M01/M11 누락
    with pytest.raises(ValueError):
        h1_legacy_table(panel[panel.target != "delta_gap"])                    # 필수 target 누락
    with pytest.raises(ValueError):
        h1_legacy_table(panel, n_boot=500)


NOT_ESTIMABLE = {"estimable": False, "not_estimable_reason": "no_rows", "n_rows": 0, "confirmatory_eligible": False}


def assert_not_estimable(rows):
    assert len(rows) > 0
    for c, v in NOT_ESTIMABLE.items():
        assert (rows[c] == v).all(), c
    for c in ("estimate", "lower", "upper", "lower_day", "upper_day", "decision_pass"):
        assert rows[c].isna().all(), c


def test_empty_optional_region_is_not_estimable_and_pipeline_continues():
    import run_research_models as RRM
    original = RRM.SUBSETS
    panel = make_complete_panel(protocols=("fixed",))
    t = h1_legacy_table(panel[panel.z.abs() < 2])
    assert RRM.SUBSETS is original
    empty = t[t.region == "abs_z_ge_2"]
    assert len(empty) == 2 * 2 * 2 * 2                         # h × model × 방식 × 비교
    assert_not_estimable(empty)
    rest = t[t.region != "abs_z_ge_2"]
    assert rest["estimable"].all() and rest["estimate"].notna().all()
    assert t[t.variation_tags == "primary_confirmatory_legacy"]["decision_pass"].notna().all()


def test_scoped_subsets_restores_identity_and_refuses_misuse():
    import run_research_models as RRM
    original, snapshot = RRM.SUBSETS, dict(RRM.SUBSETS)
    with scoped_subsets(["전체", "|z|≥1"]):
        assert RRM.SUBSETS is not original and list(RRM.SUBSETS) == ["전체", "|z|≥1"]
        with pytest.raises(RuntimeError):                                      # 중첩 거부
            with scoped_subsets(["전체"]):
                pass
    assert RRM.SUBSETS is original and dict(original) == snapshot             # 정상 종료: identity·내용 그대로
    with pytest.raises(ZeroDivisionError):
        with scoped_subsets(["전체"]):
            1 / 0
    assert RRM.SUBSETS is original and dict(original) == snapshot             # 예외 종료 후에도 복원
    with pytest.raises(ValueError):
        with scoped_subsets(["|z|≥1", "|z|≥2"]):                               # 전체 구간은 제거 불가
            pass
    assert RRM.SUBSETS is original


def test_empty_full_region_is_fatal():
    sec = to_phase1_sec(make_complete_panel(protocols=("fixed",)))
    with pytest.raises(ValueError, match="full region"):
        region_counts(sec.iloc[:0])
    with pytest.raises(ValueError, match="full region"):
        legacy_rescore(sec.iloc[:0])


def test_h1_legacy_rows_report_valid_bootstrap_counts(tables):
    h1 = tables.primary[tables.primary.hypothesis == "H1"]
    assert len(h1) == 2 * 2 * 2 * 2 * 3 * 2                 # protocol × h × model × 방식 × 구간 × 비교
    assert (h1.n_boot_requested == 2000).all()
    assert ((h1.n_boot_valid + h1.n_boot_dropped) == 2000).all()
    assert ((h1.n_boot_valid_day + h1.n_boot_dropped_day) == 2000).all()


C1 = [D.ROOT / f"analysis/phase1/fixed_c1_f{i}_sec.parquet" for i in range(6)]
C1_QI = D.ROOT / "docs/research/artifacts/phase1/fixed_c1_qi_increment.csv"


@pytest.mark.skipif(not all(p.exists() for p in C1), reason="Phase 1 C1 OOF 없음")
def test_h1_legacy_matches_frozen_phase1_qi_increment():
    """Phase 1 C1 OOF → canonical → Phase 1 형식으로 되돌려 qi_increment 를 그대로 부르면 동결 산출물과 같아야 한다."""
    import run_research_models as RRM
    from phase2_forecast import to_canonical
    sec = pd.concat([pd.read_parquet(p) for p in C1], ignore_index=True)
    canon = pd.concat([to_canonical(s, "fixed", s.time.min().strftime("%Y%m%d")) for _, s in sec.groupby("fold")],
                      ignore_index=True)
    back = to_phase1_sec(canon)
    new = RRM.qi_increment(back)
    old = pd.read_csv(C1_QI)
    pd.testing.assert_frame_equal(new, old, check_dtype=False, rtol=0, atol=1e-12)
    wrapped, missing = legacy_rescore(back)                                    # 모든 구간이 있으면 교체 없이 그대로
    assert missing == [] and RRM.SUBSETS is ORIGINAL_SUBSETS
    pd.testing.assert_frame_equal(wrapped, old, check_dtype=False, rtol=0, atol=1e-12)

    h1 = h1_legacy_table(canon)
    cell = h1[h1.variation_tags == "primary_confirmatory_legacy"].iloc[0]
    ref = old[(old.h == 10) & (old.model == "lgbm") & (old.method == "decomposed") & (old["구간"] == "전체")
              & (old.comparison == "confirmatory")].iloc[0]
    assert (cell.estimate, cell.lower, cell.upper, cell.lower_day, cell.upper_day) == (
        ref.dIC, ref.lo_block, ref.hi_block, ref.lo_day, ref.hi_day)
    assert bool(cell.decision_pass) == bool(ref.effect)


@pytest.mark.skipif(not all(p.exists() for p in C1), reason="Phase 1 C1 OOF 없음")
def test_h1_fallback_on_development_panel_matches_qi_increment(monkeypatch):
    """개발 panel 에서 |z|≥2 를 일부러 빈 구간으로 보고 실행: 남은 행은 qi_increment 원래 행과 같고, 빠진 구간은 not estimable."""
    import phase2_scientific_eval as SE
    import run_research_models as RRM
    from phase2_forecast import to_canonical
    sec = pd.concat([pd.read_parquet(p) for p in C1], ignore_index=True)
    canon = pd.concat([to_canonical(s, "fixed", s.time.min().strftime("%Y%m%d")) for _, s in sec.groupby("fold")],
                      ignore_index=True)
    old = pd.read_csv(C1_QI)
    real = SE.region_counts
    monkeypatch.setattr(SE, "region_counts", lambda s: real(s) | {"|z|≥2": 0})
    q, missing = SE.legacy_rescore(to_phase1_sec(canon))
    assert RRM.SUBSETS is ORIGINAL_SUBSETS
    assert sorted(missing) == [(10, "|z|≥2"), (30, "|z|≥2")]
    key = ["h", "model", "method", "구간", "comparison"]
    ref = old[old["구간"] != "|z|≥2"].sort_values(key).reset_index(drop=True)
    got = q.sort_values(key).reset_index(drop=True)[ref.columns]
    pd.testing.assert_frame_equal(got, ref, check_dtype=False, rtol=0, atol=1e-12)

    t = SE.h1_legacy_table(canon)
    assert RRM.SUBSETS is ORIGINAL_SUBSETS
    assert_not_estimable(t[t.region == "abs_z_ge_2"])
    est = t[t.region != "abs_z_ge_2"]
    assert est["estimable"].all() and len(est) == len(ref)
    cell = est[est.variation_tags == "primary_confirmatory_legacy"].iloc[0]
    r0 = ref[(ref.h == 10) & (ref.model == "lgbm") & (ref.method == "decomposed") & (ref["구간"] == "전체")
             & (ref.comparison == "confirmatory")].iloc[0]
    assert (cell.estimate, cell.lower, cell.lower_day) == (r0.dIC, r0.lo_block, r0.lo_day)
