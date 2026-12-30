"""과제 B′ (NOTES 'RQ2 주 결과와 과제 B′ 정의'): 매 1초 괴리 변화 예측의 채점과 묶음 비교 부트스트랩.

입력: run_baselines.py 과제 B 가 저장한 {out}_f{i}_sec.parquet (검증일 모든 초의 실제·예측 r_etf, r_nav, 평활 괴리 z = 평활/σ)
괴리 변화 Δ = r_etf − r_nav, 예측 Δ̂ = r̂_etf − r̂_nav (bp)
지표  ic      : 순위상관(Δ̂, Δ). 검증일 안에서 (구간별로) 순위로 바꾼 뒤 모든 검증일을 합쳐 상관
      err_red : 1 − Σ(Δ − Δ̂)² / ΣΔ²  ("괴리 변화 없음" 예측 대비 오차 감소율, 찍기 = 0)
      ic_etf, ic_nav : 순위상관(r̂_etf, r_etf), 순위상관(r̂_nav, r_nav)  (누가 움직이나)
      ic_conv, hit_conv : 수렴 점수 c = −sign(z)·Δ 의 순위상관(ĉ, c) 과 수렴 방향 적중률 (c = 0 제외)
                          (docs/superpowers/specs/2026-10-31-confirmatory-plan.md 2절, |z|≥1 에서 해석)
구간  전체 / |z| ≥ 1 / |z| ≥ 2
부트스트랩: 30분 블록마다 합계(Σx, Σy, Σx², Σy², Σxy, SSE, SS0)를 만들어 두고 블록을 복원 추출해 합계를 더한다.
  순위는 원표본에서 한 번만 매긴다. 단위 day = 검증일 통째로, block = 30분 블록. 두 묶음에 같은 재표본을 쓴다.

사용: python taskb_sec.py --runs b2  → analysis/b2_sec_scores.csv, analysis/b2_sec_bootstrap.csv, analysis/b2_sec_days.csv
"""
import argparse

import numpy as np
import pandas as pd

from bootstrap_ci import COMPARISONS, N_BOOT
from fv_analysis import OUT

SUBSETS = {"전체": 0.0, "|z|≥1": 1.0, "|z|≥2": 2.0}
METRICS = ("ic", "err_red", "ic_etf", "ic_nav", "ic_conv", "hit_conv")
PAIRS = {"ic": ("dhat", "d"), "ic_etf": ("pe", "r_etf"), "ic_nav": ("pn", "r_nav"), "ic_conv": ("chat", "c")}
SSE, SS0, HIT, NHIT = 6 * len(PAIRS), 6 * len(PAIRS) + 1, 6 * len(PAIRS) + 2, 6 * len(PAIRS) + 3
BLOCK = "30min"


def _corr(s, k):
    n, sx, sy, sxx, syy, sxy = (s[..., j] for j in range(6 * k, 6 * k + 6))
    cov, vx, vy = sxy - sx * sy / n, sxx - sx ** 2 / n, syy - sy ** 2 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt(vx * vy)


DIRECT = "@직접"


def block_sums(sec, model, group, zmin):
    """구간 안 행만 남기고 검증일(fold) 안에서 순위를 매긴 뒤 (fold, 30분 블록) 별 합계 행렬과 블록의 fold 를 돌려준다.
    group 이 '…@직접' 이면 직접 학습 예측(pd| 열)을 Δ̂ 로 쓴다 (ic_etf·ic_nav 는 정의되지 않아 NaN)."""
    t = sec[sec.z.abs() >= zmin] if zmin > 0 else sec
    direct = group.endswith(DIRECT)
    g = group.removesuffix(DIRECT)
    nan = np.full(len(t), np.nan)
    t = pd.DataFrame({"fold": t.fold.to_numpy(), "block": pd.to_datetime(t.time).dt.floor(BLOCK).to_numpy(),
                      "pe": nan if direct else t[f"pe|{model}|{g}"].to_numpy(float),
                      "pn": nan if direct else t[f"pn|{model}|{g}"].to_numpy(float),
                      "dhat": t[f"pd|{model}|{g}"].to_numpy(float) if direct
                      else t[f"pe|{model}|{g}"].to_numpy(float) - t[f"pn|{model}|{g}"].to_numpy(float),
                      "r_etf": t.r_etf.to_numpy(float), "r_nav": t.r_nav.to_numpy(float), "s": -np.sign(t.z.to_numpy(float))})
    t["d"] = t.r_etf - t.r_nav
    t["c"], t["chat"] = t.s * t.d, t.s * t.dhat
    cols = []
    for x, y in PAIRS.values():
        rx, ry = (t.groupby("fold")[c].rank(pct=True) for c in (x, y))       # 검증일마다 0~1 로 맞춤
        t[f"{x}_rk"], t[f"{y}_rk"] = rx, ry
        t[f"{x}{y}_xx"], t[f"{x}{y}_yy"], t[f"{x}{y}_xy"] = rx ** 2, ry ** 2, rx * ry
        t[f"{x}{y}_n"] = 1.0
        cols += [f"{x}{y}_n", f"{x}_rk", f"{y}_rk", f"{x}{y}_xx", f"{x}{y}_yy", f"{x}{y}_xy"]
    t["sse"], t["ss0"] = (t.d - t.dhat) ** 2, t.d ** 2
    t["nhit"] = (t.c != 0).astype(float)
    t["hit"] = ((np.sign(t.chat) == np.sign(t.c)) & (t.c != 0)).astype(float)
    g = t.groupby(["fold", "block"])[cols + ["sse", "ss0", "hit", "nhit"]].sum()
    return g.to_numpy(), g.index.get_level_values("fold").to_numpy()


def metrics_from(s):
    """s: 합계 (…, 28). 반환: {지표: 값 배열}."""
    out = {name: _corr(s, k) for k, name in enumerate(PAIRS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["err_red"] = 1 - s[..., SSE] / s[..., SS0]
        out["hit_conv"] = s[..., HIT] / s[..., NHIT]
    return out


def by_day(sa, sb, folds, metric="ic"):
    """짝지은 비교의 날짜별 차이, leave-one-day-out 차이 (확인 계획 5절)."""
    days = np.unique(folds)
    one = {int(f): float(metrics_from(sa[folds == f].sum(0))[metric] - metrics_from(sb[folds == f].sum(0))[metric])
           for f in days}
    lodo = {int(f): float(metrics_from(sa[folds != f].sum(0))[metric] - metrics_from(sb[folds != f].sum(0))[metric])
            for f in days}
    return one, lodo


def resample_weights(folds, unit, n_boot, seed=0):
    """블록별 추출 횟수 (n_boot × 블록 수). day: 검증일을 통째로, block: 블록을 복원 추출."""
    rng = np.random.default_rng(seed)
    nb = len(folds)
    if unit == "block":
        return np.stack([np.bincount(rng.integers(nb, size=nb), minlength=nb) for _ in range(n_boot)])
    keys = np.unique(folds)
    member = (folds[None, :] == keys[:, None]).astype(float)                # 검증일 × 블록
    picks = np.stack([np.bincount(rng.integers(len(keys), size=len(keys)), minlength=len(keys))
                      for _ in range(n_boot)])
    return picks @ member


def paired(sa, sb, folds, unit, n_boot=N_BOOT, seed=0):
    """같은 블록(같은 순서)의 두 묶음 합계. 반환: {지표: (점 추정 차이, 2.5%, 97.5%, 차이 > 0 비율)}."""
    w = resample_weights(folds, unit, n_boot, seed)
    pa, pb = metrics_from(sa.sum(0)), metrics_from(sb.sum(0))
    ba, bb = metrics_from(w @ sa), metrics_from(w @ sb)
    res = {}
    for m in METRICS:
        d = ba[m] - bb[m]
        d = d[np.isfinite(d)]
        if len(d) == 0:                # 정의되지 않는 지표 (예: 직접 학습의 ic_etf·ic_nav)
            res[m] = (np.nan, np.nan, np.nan, np.nan)
            continue
        res[m] = (float(pa[m] - pb[m]), *np.percentile(d, [2.5, 97.5]), float((d > 0).mean()))
    return res


def score(sec):
    rows, boots, days = [], [], []
    groups = sorted({c.split("|")[2] for c in sec.columns if c.startswith("pe|")})
    models = sorted({c.split("|")[1] for c in sec.columns if c.startswith("pe|")})
    for h, s in sec.groupby("h"):
        for model in models:
            for sub, zmin in SUBSETS.items():
                sums = {}
                for g in groups:
                    sums[g], folds = block_sums(s, model, g, zmin)
                    m = metrics_from(sums[g].sum(0))
                    rows.append({"h": h, "model": model, "구간": sub, "group": g, "n": int(sums[g][:, 0].sum())}
                                | {k: float(v) for k, v in m.items()})
                for label, new, base in COMPARISONS:
                    if new not in sums or base not in sums:
                        continue
                    for m in ("ic", "err_red", "ic_conv", "hit_conv"):
                        one, lodo = by_day(sums[new], sums[base], folds, m)
                        days.append({"h": h, "model": model, "구간": sub, "비교": label, "metric": m}
                                    | {f"day{f}": v for f, v in one.items()} | {f"lodo{f}": v for f, v in lodo.items()}
                                    | {"wins": sum(v > 0 for v in one.values()), "lodo_min": min(lodo.values()),
                                       "lodo_max": max(lodo.values())})
                    for unit in ("day", "block"):
                        for m, (d, lo, hi, p) in paired(sums[new], sums[base], folds, unit).items():
                            boots.append({"h": h, "model": model, "구간": sub, "비교": label, "new": new,
                                          "base": base, "metric": m, "unit": unit, "diff": d, "ci_lo": lo,
                                          "ci_hi": hi, "p_gt0": p})
    return pd.DataFrame(rows), pd.DataFrame(boots), pd.DataFrame(days)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="b2", help="run_baselines --out 접두어 ({runs}_f0.._f5_sec.parquet)")
    a = p.parse_args(argv)
    sec = pd.concat([pd.read_parquet(OUT / f"{a.runs}_f{i}_sec.parquet") for i in range(6)])
    scores, boots, days = score(sec)
    scores.to_csv(OUT / f"{a.runs}_sec_scores.csv", index=False)
    boots.to_csv(OUT / f"{a.runs}_sec_bootstrap.csv", index=False)
    days.to_csv(OUT / f"{a.runs}_sec_days.csv", index=False)     # 날짜별 차이, leave-one-day-out (fold 0 = 9/11)
    pd.set_option("display.width", 220)
    print("[과제 B′ 점수] 검증 6일 합산")
    print(scores.round(4).to_string(index=False))
    print("\n[과제 B′ 묶음 비교] 차이 (95% 구간)")
    print(boots.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
