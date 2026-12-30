"""기준선(선형·LightGBM) × 입력 묶음(G0 / G0+G1 / G0+G1+G2) × 과제 A·B, walk-forward fold.

과제 A: 매 1초, label_{h} (1초 평균 mid, δ=2bp) 3분류 → 검증일 전체 macro F1
과제 B: 매 1초, h초 뒤 ETF·mid NAV 수익률 회귀 → 검증일 2σ 이벤트에서 라벨① AUC, 라벨② macro F1
        검증일 모든 초의 두 수익률 예측도 {out}_sec.parquet 로 저장 (과제 B′, taskb_sec.py 가 채점)
fold 마다 종목 스케일·σ·정규화(파이프라인)는 그 fold 의 학습 날짜로만 계산. 개발 14일만 읽는다.

사용 예: python run_baselines.py --out baselines
        python run_baselines.py --split fixed --tasks A --futures --out fixed_a   (고정 분할, 과제 A 만)
        python run_baselines.py --folds 0 --models linear --horizons 10 --stride 20 --out smoke
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import dataset as D
from baselines import fit, make_model
from features import build_day, select
from fv_analysis import OUT, all_deviations
from event_labels import SMOOTH
from taskb import L2, REF, derive, fold_events, fold_sigma, targets

GROUPS = ("G0", "G0+G1", "G0+G1+G2")


def needed_columns():
    """기준선에 쓰는 컬럼만 (features·add_features·taskb·event_labels·과제 A 라벨)."""
    etf = [f"etf_ofi_{i}" for i in range(1, 6)] + ["etf_qi", "etf_spread_bps", "etf_trade_imb", "etf_lp_share",
                                                     "etf_mid_last"]
    stock = [f"{tk}_{c}" for tk in D.STOCKS for c in [f"ofi_{i}" for i in range(1, 6)] + ["qi", "trade_imb", "w", "halted"]]
    other = ["nav_mid", "micro_mid_bps", "anomaly_day"] + [f"label_{k}" for k in (5, 10, 30, 60)]
    return etf + stock + other


def stack_rows(X, days, idx):
    """pd.concat([X[d] for d in days]).iloc[idx] 와 같은 결과를, 전체를 이어 붙이지 않고 만든다 (메모리 절약)."""
    parts, off = [], 0
    for d in days:
        n = len(X[d])
        local = idx[(idx >= off) & (idx < off + n)] - off
        parts.append(X[d].iloc[local])
        off += n
    return pd.concat(parts)


def run_task_a(X, raw, train, val, groups, models, horizons, stride):
    rows = []
    for h in horizons:
        lab = f"label_{h}"
        ytr = pd.concat([raw[d][lab] for d in train])
        idx = np.flatnonzero(ytr.notna().to_numpy())[::stride]
        Xtr_rows = stack_rows(X, train, idx)
        yv = raw[val][lab]
        mv = yv.notna().to_numpy()
        for g in groups:
            Xtr, Xv = select(Xtr_rows, g), select(X[val], g)[mv]
            for name in models:
                model = fit(make_model(name, "clf"), Xtr, ytr.iloc[idx].astype(int).to_numpy(), "clf")
                f1 = f1_score(yv[mv].astype(int), model.predict(Xv), average="macro")
                rows.append({"task": "A", "h": h, "group": g, "model": name, "metric": "macro_f1",
                             "value": f1, "n": int(mv.sum())})
    return rows


def theta_for_day(raw, date, nav_dir):
    """비용 기반 진입 문턱 θ_t (bp) = ETF 반스프레드 + NAV 반스프레드 (구성종목 1호가 NAV 매수·매도값, nav_bidask.py)."""
    f = Path(nav_dir) / f"{date}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} 없음: python nav_bidask.py 로 먼저 계산")
    nb = pd.read_parquet(f)
    d = raw[date]
    assert len(nb) == len(d) and nb.index.equals(d.index), date
    return (d.etf_spread_bps.to_numpy("float64") / 2
            + (nb.nav_ask - nb.nav_bid).to_numpy("float64") / 2 / d.nav_mid.to_numpy("float64") * 1e4)


def make_event_sets(raw, devs, sigma, val, names, nav_dir):
    """names: 'cost'(비용 기반 진입, 복귀·붙음 0.5σ) 또는 σ 배수 문자열('1.0', '1.5', '2.0'). 이름 -> 이벤트 표."""
    sets = {}
    for nm in names:
        if nm == "cost":
            theta = theta_for_day(raw, val, nav_dir)
            sets[nm] = fold_events(raw, devs, sigma, [val], thr_in={val: theta},
                                   thr_out={val: np.full(len(theta), 0.5 * sigma)})
        else:
            sets[nm] = fold_events(raw, devs, sigma, [val], enter=float(nm))
    return sets


def run_task_b(X, raw, devs, train, val, groups, models, horizons, stride, direct=False, event_sets=("2.0",),
               nav_dir=None):
    """event_sets 가 기본(2.0 하나)이면 기존 출력 열 구성을 그대로 낸다. 그 밖이면 event_set 열을 추가한다.
    모델은 fold 마다 한 번만 학습(이벤트와 무관)하고 이벤트 집합마다 평가한다."""
    sigma = fold_sigma(devs, train)
    sets = make_event_sets(raw, devs, sigma, val, event_sets, nav_dir)
    multi = tuple(event_sets) != ("2.0",)
    smooth = devs[val].rolling(SMOOTH, min_periods=1).mean()      # 이벤트 정의와 같은 평활 (B′ 구간 나누기)
    rows, events, secs = [], [], []
    for h in horizons:
        tr = [targets(raw[d], h) for d in train]
        r_etf, r_nav = pd.concat([t[0] for t in tr]), pd.concat([t[1] for t in tr])
        idx = np.flatnonzero((r_etf.notna() & r_nav.notna()).to_numpy())[::stride]
        evhs = {}
        for nm, ev in sets.items():
            # 이벤트 라벨은 event_labels.HORIZONS(5·10·30초)에만 있다. 그 밖의 h(예: 60)는 예측만 만들고 이벤트 채점은 건너뜀
            evh = ev.dropna(subset=[f"label2_{h}"]) if (len(ev) and f"label2_{h}" in ev.columns) else ev.iloc[0:0]
            if len(evh):
                pos = raw[val].index.get_indexer(pd.to_datetime(evh.time))
                assert (pos >= 0).all()
                evhs[nm] = (evh, pos, evh[f"label1_{h}"].astype(int).to_numpy(), evh[f"label2_{h}"].to_numpy())
        v_etf, v_nav = targets(raw[val], h)
        mv = (v_etf.notna() & v_nav.notna()).to_numpy()
        sec = pd.DataFrame({"h": h, "time": raw[val].index[mv], "r_etf": v_etf[mv].to_numpy(),
                            "r_nav": v_nav[mv].to_numpy(), "z": (smooth[mv] / sigma).to_numpy()})
        Xtr_rows = stack_rows(X, train, idx)
        for g in groups:
            Xtr, Xv = select(Xtr_rows, g), select(X[val], g)
            for name in models:
                pe_all = fit(make_model(name, "reg"), Xtr, r_etf.iloc[idx].to_numpy(), "reg").predict(Xv)
                pn_all = fit(make_model(name, "reg"), Xtr, r_nav.iloc[idx].to_numpy(), "reg").predict(Xv)
                sec[f"pe|{name}|{g}"] = pe_all[mv].astype("float32")
                sec[f"pn|{name}|{g}"] = pn_all[mv].astype("float32")
                if direct:                 # ③ 직접 학습: 괴리 변화 Δ = r_etf − r_nav 를 바로 회귀 (B′ 채점만)
                    pd_all = fit(make_model(name, "reg"), Xtr, (r_etf - r_nav).iloc[idx].to_numpy(), "reg").predict(Xv)
                    sec[f"pd|{name}|{g}"] = pd_all[mv].astype("float32")
                for nm, (evh, pos, y1, y2) in evhs.items():   # 검증일에 이벤트가 없는 집합은 채점만 건너뜀
                    s1, l2 = derive(evh.dev_bps, evh.sign, pe_all[pos], pn_all[pos])
                    auc = roc_auc_score(y1, s1) if len(set(y1)) == 2 else np.nan
                    f1 = f1_score(y2, l2, labels=L2, average="macro", zero_division=0)
                    base = {"task": "B", "h": h, "group": g, "model": name, "n": len(evh), "sigma": sigma}
                    ecols = {"event_set": nm} if multi else {}
                    rows += [base | ecols | {"metric": "label1_auc", "value": auc},
                             base | ecols | {"metric": "label2_macro_f1", "value": f1}]
                    # 이벤트별 예측 (풀링 채점용, NOTES '평가 기준')
                    events.append(pd.DataFrame(ecols | {"h": h, "group": g, "model": name, "time": evh.time.to_numpy(),
                                                        "y1": y1, "y2": y2, "score1": s1, "pred2": l2}))
        secs.append(sec)
    return rows, events, secs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["A", "B"])
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--models", nargs="+", default=["linear", "lgbm"])
    p.add_argument("--horizons", nargs="+", type=int, default=[10, 30])
    p.add_argument("--folds", nargs="*", type=int, default=None, help="walk-forward fold 번호 (기본 전체)")
    p.add_argument("--stride", type=int, default=2, help="학습 표본을 몇 초마다 쓸지 (검증은 전부)")
    p.add_argument("--out", default="baselines")
    p.add_argument("--direct", action="store_true", help="과제 B: 괴리 변화 Δ 직접 회귀도 학습 (③ 설계, {out}_sec 의 pd| 열)")
    p.add_argument("--event-sets", nargs="+", default=["2.0"],
                   help="과제 B 이벤트 진입 문턱 집합: σ 배수(예: 1.0 1.5 2.0) 또는 cost (비용 기반 θ_t, 복귀·붙음 0.5σ). 기본 2.0 = 기존과 동일")
    p.add_argument("--nav-dir", default=str(Path(__file__).parent / "analysis" / "nav_bidask_out"),
                   help="cost 용 NAV 매수·매도값 폴더 (nav_bidask.py)")
    p.add_argument("--g1-max-level", type=int, default=5, choices=range(1, 6),
                   help="G1 종목별 OFI 에 쓰는 최대 호가 단계 (기본 5 = 기존과 동일, 1 = 1호가만)")
    p.add_argument("--futures", action="store_true", help="선물 OFI(G3) 를 feature 에 추가 (processed_futures 필요)")
    p.add_argument("--split", choices=["walk", "fixed"], default="walk",
                   help="fixed: 학습 11일 / 검증 3일을 이어 붙여 한 번에 채점 (논문 모델과 같은 비교, 과제 A 만)")
    a = p.parse_args(argv)
    if a.split == "fixed" and "B" in a.tasks:
        p.error("--split fixed 는 과제 A 만 (과제 B 는 walk-forward 이벤트 풀링으로 채점)")

    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns()).items()}   # 메모리 절약: 필요한 컬럼만, float32
    devs = all_deviations(raw, REF)
    fut = {}
    if a.futures:                                   # 선물 OFI 만 float32 로 (메모리 절약)
        from preprocess_futures import OUT as FUT_DIR
        for d in D.DEV:
            f = pd.read_parquet(FUT_DIR / f"{d}.parquet")
            fut[d] = f[[c for c in f.columns if "_ofi_" in c]].astype("float32")
    folds = list(enumerate(D.WALK_FORWARD))
    if a.folds is not None:
        folds = [folds[i] for i in a.folds]
    if a.split == "fixed":
        folds = [("fixed", {"train": D.TRAIN, "val": ["VAL"]})]

    parts = OUT / f"{a.out}_parts"      # fold 별 중간 저장: 중간에 죽어도 끝난 fold 는 다시 안 돌린다
    parts.mkdir(exist_ok=True)
    rows, events, secs = [], [], []
    for i, f in folds:
        train, val = f["train"], f["val"][0]
        part = parts / f"fold{i}.pkl"
        if part.exists():
            r_i, e_i, s_i = pd.read_pickle(part)
            rows += r_i
            events += e_i
            secs += s_i
            print(f"fold {i} (검증 {val}) 저장본 사용", flush=True)
            continue
        n_rows, n_events, n_secs = len(rows), len(events), len(secs)
        scales = D.stock_scales(train)
        days = train + (D.VAL if val == "VAL" else [val])
        X = {d: build_day(D.add_features(raw[d], scales), devs[d], fut.get(d)) for d in days}
        if val == "VAL":                     # 검증 3일: 날짜별로 feature 를 만든 뒤 이어 붙임 (rolling 은 하루 안에서만)
            X["VAL"] = pd.concat([X.pop(d) for d in D.VAL])
            raw["VAL"] = pd.concat([raw[d] for d in D.VAL])
        if a.g1_max_level < 5:      # 종목별 OFI 의 깊은 호가 열 제거 (wsum 은 원래 1호가)
            drop = re.compile(rf"^G1__\d+_ofi_[{a.g1_max_level + 1}-5]_r")
            X = {d: x.drop(columns=[c for c in x.columns if drop.match(c)]) for d, x in X.items()}
        assert all(X[d].index.equals(raw[d].index) for d in X)
        tag = {"fold": i, "val_date": val}
        if i in (0, "fixed"):              # 묶음별 feature 수 (③ 선택 규칙의 '단순한 것 우선')
            n_feat = {g: int(select(X[val], g).shape[1]) for g in a.groups}
            (OUT / f"{a.out}_n_feat.json").write_text(json.dumps(n_feat))
        if "A" in a.tasks:
            rows += [r | tag for r in run_task_a(X, raw, train, val, a.groups, a.models, a.horizons, a.stride)]
        if "B" in a.tasks:
            b_rows, b_events, b_secs = run_task_b(X, raw, devs, train, val, a.groups, a.models, a.horizons, a.stride,
                                                  a.direct, a.event_sets, a.nav_dir)
            rows += [r | tag for r in b_rows]
            events += [e.assign(**tag) for e in b_events]
            secs += [s.assign(**tag) for s in b_secs]
        pd.to_pickle((rows[n_rows:], events[n_events:], secs[n_secs:]), part)
        print(f"fold {i} (검증 {val}) 완료", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"{a.out}_folds.csv", index=False)
    if events:
        pd.concat(events).to_csv(OUT / f"{a.out}_events.csv", index=False)
    if secs:
        pd.concat(secs).to_parquet(OUT / f"{a.out}_sec.parquet", index=False)
    summary = res.groupby(["task", "h", "metric", "model", "group"]).value.agg(["mean", "std", "count"])
    summary.to_csv(OUT / f"{a.out}_summary.csv")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    return res


if __name__ == "__main__":
    main()
