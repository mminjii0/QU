"""ETF 반응 검증: QI(·OFI)가 만든 NAV 예측분(신호)에 대해 ETF 가 h초 안에 NAV 의 몇 %를 따라가는가.

신호 s = 한 묶음에서 다른 묶음으로 갈 때 생긴 NAV 수익률 예측값의 차이 (예: QI 증분 = pn[G0+G1+G2] − pn[G0+G1]).
날짜(검증일)별로 s 의 평균을 뺀 뒤
  B_nav = Σ s·r_nav / Σ s²   (신호 1단위당 실제 NAV 수익률)
  B_etf = Σ s·r_etf / Σ s²   (신호 1단위당 실제 ETF 수익률)
  ρ     = B_etf / B_nav      (ETF 가 NAV 움직임을 h초 안에 따라간 비율: 0 = 안 따라감, 1 = 완전히 따라감)
ρ 가 h 가 길수록 1 에 가까워지면 괴리가 벌어진 뒤 ETF 가 따라와 해소된다는 뜻이다.
불확실성: 검증일 안 시간 순서를 유지하는 paired stationary bootstrap (평균 블록 1,800초 주, 600·3,600초 민감도),
날짜별 결과를 함께 보고한다. 입력: analysis/bprime_oof_sec.parquet (run_baselines.py --tasks B 의 검증일 초 단위 예측).

사용: python etf_follow.py [--n-boot 500]
"""
import argparse

import numpy as np
import pandas as pd

from fv_analysis import OUT

SIGNALS = {                                             # 이름: (큰 묶음, 작은 묶음)
    "QI 증분 (G0+G1+G2 − G0+G1)": ("G0+G1+G2", "G0+G1"),
    "OFI 증분 (G0+G1 − G0)": ("G0+G1", "G0"),
}
MODELS = ("lgbm", "linear")
HS = (10, 30, 60)


def stat_boot_idx(n, mean_block, B, rng):
    """stationary bootstrap 인덱스 (B × n): 각 위치에서 확률 1/mean_block 로 새 블록을 시작, 아니면 직전 다음 위치 (순환)."""
    restart = rng.random((B, n)) < 1.0 / mean_block
    restart[:, 0] = True
    start = rng.integers(0, n, size=(B, n))
    pos = np.arange(n)[None, :]
    last_restart = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    base = np.take_along_axis(start, last_restart, axis=1)
    return (base + (pos - last_restart)) % n


def sums(s, rn, re, idx=None):
    if idx is not None:
        s, rn, re = s[idx], rn[idx], re[idx]
    ax = -1
    return s @ s if idx is None else (s * s).sum(ax), (s * rn).sum(ax), (s * re).sum(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bprime_oof")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--blocks", nargs="+", type=int, default=[1800, 600, 3600])
    a = ap.parse_args()
    sec = pd.read_parquet(OUT / f"{a.run}_sec.parquet")
    rng = np.random.default_rng(0)
    rows = []
    for h in HS:
        sh = sec[sec.h == h].sort_values(["fold", "time"])
        days = {f: g for f, g in sh.groupby("fold")}
        for L in a.blocks:
            # 날짜마다 같은 재표집 인덱스를 모든 모델·신호가 공유 (paired)
            idxs = {f: stat_boot_idx(len(g), L, a.n_boot, rng) for f, g in days.items()}
            for model in MODELS:
                for sname, (big, small) in SIGNALS.items():
                    S = {"ss": 0.0, "sn": 0.0, "se": 0.0}
                    Sb = {k: np.zeros(a.n_boot) for k in S}
                    per_day = []
                    for f, g in days.items():
                        s = (g[f"pn|{model}|{big}"].to_numpy(float) - g[f"pn|{model}|{small}"].to_numpy(float))
                        s = s - s.mean()
                        rn, re = g.r_nav.to_numpy(float), g.r_etf.to_numpy(float)
                        ss, sn, se = sums(s, rn, re)
                        for k, v in zip(S, (ss, sn, se)):
                            S[k] += v
                        per_day.append(se / sn if sn > 0 else np.nan)
                        bs = sums(s, rn, re, idxs[f])
                        for k, v in zip(Sb, bs):
                            Sb[k] += v
                    b_nav, b_etf = S["sn"] / S["ss"], S["se"] / S["ss"]
                    rho = b_etf / b_nav if b_nav > 0 else np.nan
                    bn, be = Sb["sn"] / Sb["ss"], Sb["se"] / Sb["ss"]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rb = np.where(bn > 0, be / bn, np.nan)
                    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
                    rows.append({"h": h, "block": L, "model": model, "신호": sname,
                                 "B_nav": b_nav, "B_nav_lo": q(bn)[0], "B_nav_hi": q(bn)[1],
                                 "B_etf": b_etf, "B_etf_lo": q(be)[0], "B_etf_hi": q(be)[1],
                                 "rho": rho, "rho_lo": q(rb)[0], "rho_hi": q(rb)[1],
                                 "rho_by_day": ",".join(f"{x:.2f}" for x in per_day)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"{a.run}_etf_follow.csv", index=False)
    pd.set_option("display.width", 230)
    show = ["h", "model", "신호", "B_nav", "B_nav_lo", "B_nav_hi", "B_etf", "B_etf_lo", "B_etf_hi", "rho", "rho_lo", "rho_hi"]
    print("[주 설정: 평균 블록 1,800초] B = 신호 1단위당 실제 수익률(bp), ρ = ETF 가 NAV 움직임을 따라간 비율")
    print(R[R.block == 1800][show].round(3).to_string(index=False))
    print("\n[날짜별 ρ (fold 0~5 = 9/11, 9/14, 9/15, 9/16, 9/17, 9/18), 1,800초]")
    print(R[R.block == 1800][["h", "model", "신호", "rho_by_day"]].to_string(index=False))
    print("\n[블록 길이 민감도: QI 증분, ρ 구간]")
    t = R[R.신호.str.startswith("QI")][["h", "model", "block", "rho", "rho_lo", "rho_hi"]].round(3)
    print(t.sort_values(["model", "h", "block"]).to_string(index=False))


if __name__ == "__main__":
    main()
