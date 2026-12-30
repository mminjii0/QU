"""Phase 1 독립 검증 (2026-11-22): 서버 코드의 계산 로직을 믿지 않고, 교란(perturbation)과 따로 짠 재계산으로 확인한다.

읽는 날짜: 개발 날짜(dataset.TRAIN 앞 3일)만. 9/21~9/30 은 읽지 않는다. 결과 파일·기존 코드는 바꾸지 않는다.
검사:
  T1  정보 누수(인과성): 시점 t0 이후 원자료를 뒤섞어도 t0 까지의 입력 feature 가 변하지 않는가 (양성 대조 포함)
  T1b 날짜 경계: 전날 자료를 바꾸면 어떤 feature 가 바뀌는가 (설계상 괴리 이력의 전일 평균 보충만 허용)
  T2  목표 정렬: h초 뒤 수익률을 numpy 로 직접 계산해 서버 목표(path_targets, taskb)와 비교, 하루 경계에서 NaN
  T3  분할: fold 별 학습<검증 날짜, 학습 통계가 학습 날짜만 읽는지(스케일), 입력 자르기가 학습 분위수만 쓰는지
  T4  지표: 날짜 안 순위 → 이어 붙인 상관(IC)과 오차 감소율을 scipy·numpy 로 다시 계산해 서버 함수와 비교

사용: python audit_independent.py    (출력은 PASS/FAIL 요약)
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import dataset as D
from baselines import QuantileClipper, make_model
from continuous_metrics import point_metrics
from fv_analysis import all_deviations
from path_targets import future_targets
from research_features import build_day
from run_baselines import needed_columns
from taskb import REF, targets

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def changed_columns(X0, X1, rows):
    bad = []
    for c in X0.columns:
        a, b = X0[c].to_numpy()[rows], X1[c].to_numpy()[rows]
        if not np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True):
            bad.append(c)
    return bad


def scramble_after(df, cut, rng):
    """cut 이후 행을 열마다 독립적으로 뒤섞는다 (분포는 유지, 시점 관계는 파괴)."""
    out = df.copy()
    for c in out.columns:
        v = out[c].to_numpy().copy()
        v[cut + 1:] = rng.permutation(v[cut + 1:])
        out[c] = v
    return out


# ------------------------------------------------------------------ T1, T1b
def t1_causality():
    days = D.TRAIN[:3]
    raw = D.load_days(days, needed_columns())
    d0, d1, d2 = days
    scales = D.stock_scales(days)                     # 스케일은 고정 (이 검사는 feature 계산 자체의 누수만 본다)
    rng = np.random.default_rng(0)

    def feats(raw_, devs_, d):
        return build_day(D.add_features(raw_[d], scales), devs_[d])

    X0 = feats(raw, all_deviations(raw, REF), d1)
    cut = 11000
    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2[d1] = scramble_after(raw[d1], cut, rng)      # d1 의 cut 이후를 뒤섞음
    raw2[d2] = scramble_after(raw[d2], -1, rng)       # 이후 날짜 전체를 뒤섞음
    X1 = feats(raw2, all_deviations(raw2, REF), d1)
    bad = changed_columns(X0, X1, slice(0, cut + 1))
    report("T1 입력 feature 가 t0 이후 정보를 쓰지 않는다", not bad,
           f"검사 열 {X0.shape[1]}개, t0=행 {cut}, 변한 열 {len(bad)}개 {bad[:5]}")

    # 양성 대조: 일부러 미래 값을 쓰는 feature 를 만들면 같은 검사가 잡아내는가
    def leaky(raw_):
        return pd.DataFrame({"leak": raw_[d1].etf_mid_last.shift(-5).to_numpy()}, index=raw_[d1].index)
    L0, L1 = leaky(raw), leaky(raw2)
    caught = len(changed_columns(L0, L1, slice(0, cut + 1))) == 1
    report("T1 대조: 미래 값을 쓰는 가짜 feature 를 이 검사가 잡아낸다", caught, "검사의 민감도 확인")

    # 날짜 경계: 전날(d0)을 통째로 뒤섞으면 d1 의 어떤 feature 가 바뀌는가
    raw3 = {k: v.copy() for k, v in raw.items()}
    raw3[d0] = scramble_after(raw[d0], -1, rng)
    X3 = feats(raw3, all_deviations(raw3, REF), d1)
    bad_b = changed_columns(X0, X3, slice(0, len(X0)))
    only_hist = all(c.startswith("HIST__") for c in bad_b)
    # dev 는 처음 WINDOW(1800)행만 전일 평균으로 보충되고, dev 에서 파생된 열은 이동 길이(3·5·30행)만큼 더 번질 수 있다
    limit = 1800 + 30
    late_rows = changed_columns(X0[bad_b] if bad_b else X0.iloc[:, :0], X3[bad_b] if bad_b else X3.iloc[:, :0], slice(limit, None))
    report("T1b 전날 자료는 괴리 이력(HIST)의 초반 30분(전일 평균 보충)과 파생 이동 길이(30행)까지만 영향을 준다",
           only_hist and not late_rows,
           f"바뀐 열 {bad_b}, {limit}행 이후에도 바뀐 열 {late_rows}")


# ------------------------------------------------------------------ T2
def t2_targets():
    days = D.TRAIN[:2]
    raw = D.load_days(days, ["etf_mid_last", "nav_mid"])
    ok_all, max_err, nan_ok = True, 0.0, True
    for d in days:
        e, n = raw[d].etf_mid_last.to_numpy("float64"), raw[d].nav_mid.to_numpy("float64")
        for h in (5, 10, 30, 60):
            r_etf = np.full(len(e), np.nan)
            r_nav = np.full(len(n), np.nan)
            r_etf[:-h] = (e[h:] / e[:-h] - 1) * 1e4          # 직접 슬라이싱 (shift 를 쓰지 않음)
            r_nav[:-h] = (n[h:] / n[:-h] - 1) * 1e4
            ft = future_targets(raw[d], h)
            tb = targets(raw[d], h)
            for mine, theirs in ((r_etf, ft.r_etf.to_numpy()), (r_etf, tb[0].to_numpy()),
                                 (r_nav, ft.r_nav.to_numpy()), (r_nav, tb[1].to_numpy()),
                                 (r_etf - r_nav, ft.delta_gap.to_numpy())):
                fin = np.isfinite(mine)
                max_err = max(max_err, float(np.nanmax(np.abs(mine[fin] - theirs[fin]))))
                nan_ok &= bool((np.isnan(theirs) == ~fin).all())      # 마지막 h초가 정확히 NaN
            ok_all &= bool(np.isclose(max_err, 0, atol=1e-8))
    report("T2 목표(h초 뒤 수익률, 괴리 변화)가 직접 계산과 같고 하루 끝 h초는 NaN", ok_all and nan_ok,
           f"최대 절대 차이 {max_err:.2e} bp, NaN 위치 일치 {nan_ok}")


# ------------------------------------------------------------------ T3
def t3_split():
    ok = True
    rows = []
    for f in D.WALK_FORWARD:
        tr, va = f["train"], f["val"][0]
        good = (max(tr) < va) and (va in D.DEV) and (not set(tr + [va]) & set(D.TEST)) and tr == D.DEV[:len(tr)]
        ok &= good
        rows.append(f"{tr[0][4:]}~{tr[-1][4:]}({len(tr)}일)→{va[4:]}")
    report("T3 walk-forward 모든 fold 에서 학습 날짜 < 검증 날짜이고 테스트 날짜 미포함", ok, "; ".join(rows))

    # 스케일 계산이 학습 날짜만 읽는가 (load_days 호출 기록)
    called = []
    orig = D.load_days
    D.load_days = lambda dates, columns=None: (called.extend(dates), orig(dates, columns))[1]
    try:
        tr = D.WALK_FORWARD[0]["train"]
        D.stock_scales(tr)
    finally:
        D.load_days = orig
    report("T3 종목 스케일(stock_scales)이 학습 날짜만 읽는다", set(called) == set(tr),
           f"요청 날짜 {sorted(set(called))[:3]}… 총 {len(set(called))}일, 학습 {len(tr)}일")

    # 입력 자르기: 경계가 학습 분위수와 같고, 검증 데이터가 경계를 바꾸지 못하는가
    rng = np.random.default_rng(1)
    Xtr = rng.standard_normal((5000, 4)) * [1, 2, 3, 4]
    Xte = rng.standard_normal((500, 4)) * 100               # 학습 범위를 크게 벗어난 값
    clip = QuantileClipper().fit(Xtr)
    exp_lo, exp_hi = np.quantile(Xtr, [0.001, 0.999], axis=0)
    lo_before = clip.lo_.copy()
    out = clip.transform(Xte)
    cond = (np.allclose(clip.lo_, exp_lo) and np.allclose(clip.hi_, exp_hi) and np.allclose(clip.lo_, lo_before)
            and (out.min(0) >= exp_lo - 1e-12).all() and (out.max(0) <= exp_hi + 1e-12).all())
    pipe = make_model("linear", "reg").fit(Xtr, Xtr[:, 0])
    cond &= np.allclose(pipe.steps[0][1].lo_, exp_lo)
    report("T3 선형 입력 자르기가 학습 데이터 분위수만 쓰고 검증 데이터로 바뀌지 않는다", cond)


# ------------------------------------------------------------------ T4
def pooled_ic(y, p, day):
    """날짜 안 백분위 순위(평균 순위/표본 수) → 이어 붙인 상관. scipy 로 따로 계산."""
    ry, rp = np.empty(len(y)), np.empty(len(y))
    for d in np.unique(day):
        m = day == d
        ry[m], rp[m] = rankdata(y[m]) / m.sum(), rankdata(p[m]) / m.sum()
    return float(np.corrcoef(ry, rp)[0, 1])


def t4_metrics():
    rng = np.random.default_rng(2)
    day = np.repeat([0, 1, 2], [4000, 5000, 3000])
    scale = np.array([1.0, 5.0, 0.3])[day]                 # 날짜마다 규모가 달라야 "날짜 안 순위" 가 의미가 있다
    y = rng.standard_normal(len(day)) * scale
    p = 0.3 * y + rng.standard_normal(len(day)) * scale + (day == 1) * 2.0
    mine = pooled_ic(y, p, day)
    theirs = point_metrics(y, p, dates=day)["ic"]
    report("T4 서버 IC(point_metrics)가 따로 계산한 '날짜 안 순위를 이어 붙인 상관'과 같다 (합성 3일)",
           abs(mine - theirs) < 1e-10, f"직접 {mine:.8f} / 서버 {theirs:.8f}")
    glob = float(np.corrcoef(rankdata(y), rankdata(p))[0, 1])
    report("T4 대조: 날짜를 무시한 전체 순위 상관은 위 값과 다르다 (날짜 안 순위가 실제로 적용됨)",
           abs(glob - mine) > 1e-3, f"전체 순위 상관 {glob:.5f} vs 날짜 안 {mine:.5f}")

    try:
        import taskb_sec as TS
        sec = pd.read_parquet("analysis/repro_int_sec.parquet")
        sec = sec[sec.h == 10]
        model, group = "lgbm", "G0+G1+G2"
        sums, folds = TS.block_sums(sec, model, group, 0.0)
        m = TS.metrics_from(sums.sum(0))
        f64 = lambda c: sec[c].to_numpy("float64")          # 저장된 예측은 float32 이므로 float64 로 올린 뒤 계산
        dd = f64("r_etf") - f64("r_nav")
        dh = f64(f"pe|{model}|{group}") - f64(f"pn|{model}|{group}")
        ic = pooled_ic(dd, dh, sec.fold.to_numpy())
        er = 1 - np.sum((dd - dh) ** 2) / np.sum(dd ** 2)
        report("T4 서버 B′ 채점(taskb_sec)의 IC·오차 감소율이 실제 예측에서 따로 계산한 값과 같다",
               abs(float(m["ic"]) - ic) < 1e-9 and abs(float(m["err_red"]) - er) < 1e-9,
               f"IC 직접 {ic:.6f} / 서버 {float(m['ic']):.6f}, 오차 감소율 직접 {er:.6f} / 서버 {float(m['err_red']):.6f}")
    except FileNotFoundError:
        report("T4 B′ 채점 비교", False, "analysis/repro_int_sec.parquet 없음")


if __name__ == "__main__":
    for fn in (t1_causality, t2_targets, t3_split, t4_metrics):
        try:
            fn()
        except Exception as e:          # 검사 코드 자체의 오류도 실패로 기록
            report(f"{fn.__name__} 실행", False, f"{type(e).__name__}: {e}")
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n요약: {n_ok}/{len(RESULTS)} 통과")
