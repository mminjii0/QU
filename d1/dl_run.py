"""방향 1 딥러닝 학습·튜닝·평가 (개발 14일만, walk-forward 6 fold). 평가 구간 날짜는 코드에서 거부.

표본 = 장 중 매 1초(사건 여부와 무관), 입력 = 그 시각 직전 T 칸(100ms)의 종목별 채널 [QI, OFI1, mid 변화(bp), 호가 폭, 비중] + 전역(괴리 상태).
목표(괴리 방향으로 부호를 맞춘 값):
  (a) 회귀: h초 뒤 ETF mid 가 현재 NAV mid 대비 어디에 있나 a_h = (etf_{t+h}/nav_t − 1)·1e4·o , h=5·10·30 (학습 표준편차로 표준화)
  연속 해소량 y_h = |dev_{t+h}| − |dev_t| , h=5·10·30 (표준화)
  (b) 분류: 평활 SM∈{없음, 3초}, h=5·10·30 에서 부분 해소(|dev_{t+h}| ≤ 0.5·|평활 괴리_t|). 학습은 |평활 괴리| ≥ 1σ 인 시점만 마스크, 평가는 사건 시작 시점(기준선과 같은 표본).
손실 = λ·(회귀 MSE) + (1−λ)·(분류 BCE).  QI 없음 변형: QI 채널과 micro−mid 전역 변수를 0으로.
사용: PYTHONPATH=. QU_FINE_DIR=processed_100ms python d1/dl_run.py {smoke|tune|eval} [옵션]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score

from dataset import DEV, TRAIN, WALK_FORWARD
from event_labels import find_events
from fv_analysis import REF_FV, all_deviations, load
from dl_model import CrossAssetNet

assert max(DEV) <= "20260918"
FINE = Path(os.environ.get("QU_FINE_DIR", "processed_100ms"))
HS, SMS, STEPS, CH = (5, 10, 30), (1, 3), 10, ["qi", "ofi", "dmid", "spr", "w"]
SIGNED = [0, 1, 2]                                   # 부호가 있는 채널 (괴리 방향으로 곱함)
DEV_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COARSE = os.environ.get("QU_COARSE", "0") == "1"      # 1초 입력 변형(B-2). 기본 0 = 기존 100ms 입력
STATS_DAYS = DEV[:8]                                # 표준화 통계는 모든 fold 가 공통으로 갖는 첫 8일에서만 계산


def day_arrays(date, tks):
    """100ms 파일 → [rows, N, 5] 원시 채널, 전역에 쓰는 micro−mid. 자산 순서: ETF, 구성종목."""
    cols = ["etf_qi", "etf_ofi_1", "etf_mid_last", "etf_spread_bps", "micro_mid_bps"] + \
           [f"{t}_{c}" for t in tks for c in ("qi", "ofi_1", "mid_last", "spread_bps", "w")]
    F = pd.read_parquet(FINE / f"{date}.parquet", columns=cols)
    def a(name):
        return np.stack([F[f"{t}_{name}"].to_numpy(np.float32) for t in tks], 1)
    qi = np.concatenate([F.etf_qi.to_numpy(np.float32)[:, None], a("qi")], 1)
    ofi = np.concatenate([F.etf_ofi_1.to_numpy(np.float32)[:, None], a("ofi_1")], 1)
    mid = np.concatenate([F.etf_mid_last.to_numpy(np.float32)[:, None], a("mid_last")], 1)
    spr = np.concatenate([F.etf_spread_bps.to_numpy(np.float32)[:, None], a("spread_bps")], 1)
    w = np.concatenate([np.zeros((len(F), 1), np.float32), a("w")], 1)
    with np.errstate(all="ignore"):
        dmid = np.diff(mid, axis=0, prepend=mid[:1]) / np.where(mid == 0, np.nan, mid) * 1e4
    X = np.stack([qi, ofi, dmid, spr, w], -1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), F.micro_mid_bps.to_numpy(np.float32)


class Data:
    def __init__(self, dates, T, smoke=False):
        self.T, self.dates = T, list(dates)
        first = pq.read_schema(FINE / f"{self.dates[0]}.parquet").names
        self.tks = sorted({c.split("_")[0] for c in first if c.endswith("_qi") and not c.startswith("etf_")})
        days = load()
        devs = all_deviations(days, REF_FV)
        self.sig = {SM: pd.concat([devs[d].rolling(SM, min_periods=1).mean() for d in TRAIN]).std() for SM in SMS}
        raw, self.day = {}, {}
        for d in self.dates:
            raw[d] = day_arrays(d, self.tks)
        base = np.concatenate([raw[d][0][::STEPS] for d in STATS_DAYS if d in raw] or [raw[self.dates[0]][0][::STEPS]])
        self.mu, self.sd = base.mean(0), base.std(0) + 1e-6          # [N,5] 종목·채널별
        self.mu[:, 4], self.sd[:, 4] = 0.0, 0.1                      # 비중은 상수에 가까워 표준편차로 나누지 않고 0.1 로 스케일
        offs, X, rows = 0, [], []
        for d in self.dates:
            x, mm = raw[d]
            x = np.clip((x - self.mu) / self.sd, -10, 10).astype(np.float32)
            dev = devs[d].to_numpy(); n = len(dev)
            sm = {1: dev, 3: devs[d].rolling(3, min_periods=1).mean().to_numpy()}
            etf, nav = days[d].etf_mid_last.to_numpy(), days[d].nav_mid.to_numpy()
            i = np.arange(max(5, (self.T + STEPS - 1) // STEPS + 1), n - max(HS) - 1)
            o = np.sign(sm[3][i]); o = np.where(o == 0, np.sign(dev[i]), o); o = np.where(o == 0, 1.0, o)
            s1 = self.sig[1]
            g = np.stack([o * dev[i] / s1, o * sm[3][i] / s1, o * (dev[i] - dev[i - 1]) / s1, o * (dev[i] - dev[i - 5]) / s1,
                          (days[d].index[i].hour * 60 + days[d].index[i].minute - 545) / 400.0, o * mm[i * STEPS] / s1,
                          o * (etf[i] / nav[i] - 1) * 1e4 / s1], 1)          # 마지막 열: 괴리 자체(ETF vs NAV, 평소 대비 아님) → (a) 의 지속 기준선을 모델도 볼 수 있게
            a = np.stack([(etf[i + h] / nav[i] - 1) * 1e4 * o for h in HS], 1)
            y = np.stack([np.abs(dev[i + h]) - np.abs(dev[i]) for h in HS], 1)
            cl, mk = [], []
            for SM in SMS:
                for h in HS:
                    cl.append((np.abs(dev[i + h]) <= 0.5 * np.abs(sm[SM][i])).astype(np.float32))
                mk.append((np.abs(sm[SM][i]) >= self.sig[SM]).astype(np.float32))
            ok = np.isfinite(g).all(1) & np.isfinite(a).all(1) & np.isfinite(y).all(1)
            ev = {SM: set(find_events(pd.Series(sm[SM]), self.sig[SM], 1.0, 0.5)) for SM in SMS}
            self.day[d] = dict(i=i[ok], o=o[ok], g=g[ok].astype(np.float32), a=a[ok].astype(np.float32), y=y[ok].astype(np.float32),
                               cl=np.stack(cl, 1)[ok], mk=np.stack(mk, 1)[ok], off=offs,
                               ev={SM: np.array([int(k) in ev[SM] for k in i[ok]]) for SM in SMS}, base_pred=mm[i[ok] * STEPS], persist=((etf[i] / nav[i] - 1) * 1e4 * o)[ok])
            X.append(x); offs += len(x)
        self.X = torch.tensor(np.concatenate(X)).to(DEV_)
        tr = [d for d in STATS_DAYS if d in self.day]
        self.a_sd = np.concatenate([self.day[d]["a"] for d in tr]).std(0) + 1e-6
        self.y_sd = np.concatenate([self.day[d]["y"] for d in tr]).std(0) + 1e-6

    def pack(self, dates):
        D = [self.day[d] for d in dates]
        cat = lambda k: np.concatenate([x[k] for x in D])
        start = np.concatenate([x["off"] + x["i"] * STEPS - (self.T - 1) for x in D])
        return dict(start=torch.tensor(start), o=torch.tensor(cat("o"), dtype=torch.float32), g=torch.tensor(cat("g")),
                    a=torch.tensor(cat("a") / self.a_sd, dtype=torch.float32), y=torch.tensor(cat("y") / self.y_sd, dtype=torch.float32),
                    cl=torch.tensor(cat("cl")), mk=torch.tensor(cat("mk")), date=np.concatenate([[d] * len(self.day[d]["i"]) for d in dates]),
                    ev1=cat_ev(D, 1), ev3=cat_ev(D, 3), raw_a=cat("a"), mm=np.concatenate([x["o"] * x["base_pred"] for x in D]),
                    persist=cat("persist"))


def cat_ev(D, SM):
    return np.concatenate([x["ev"][SM] for x in D])


def batch(data, P, idx, qi_on):
    ar = torch.arange(data.T)
    rows = (P["start"][idx][:, None] + ar[None, :]).to(DEV_)
    x = data.X[rows]                                                 # [B,T,N,C]
    if COARSE:                                                       # 1초 입력 변형: 100ms 10칸을 1칸으로 합침 (흐름 채널 ofi·dmid 는 합/√10, 나머지는 마지막 값)
        B, T, N, C = x.shape
        g10 = x.view(B, T // STEPS, STEPS, N, C)
        x = torch.cat([g10[:, :, -1, :, :1], g10[:, :, :, :, 1:3].sum(2) / STEPS ** 0.5, g10[:, :, -1, :, 3:]], -1)
    o = P["o"][idx].to(DEV_)
    x = x.clone()
    x[..., SIGNED] = x[..., SIGNED] * o[:, None, None, None]
    g = P["g"][idx].to(DEV_).clone()
    if qi_on is True or qi_on == "all":
        pass                                  # QI 채널과 micro−mid 모두 사용
    elif qi_on is False or qi_on == "none":
        x[..., 0] = 0.0                       # 모든 자산의 QI 채널(ETF + 구성종목)
        g[:, 5] = 0.0                         # micro−mid(구성종목 기반 전역 변수)
    elif qi_on == "etf":                      # ETF 자신의 QI 만 사용: 구성종목 QI 와 micro−mid 제거 (자산 순서: 0 = ETF)
        x[:, :, 1:, 0] = 0.0
        g[:, 5] = 0.0
    elif qi_on == "cons":                     # 구성종목 QI 와 micro−mid 만 사용: ETF QI 제거
        x[:, :, 0, 0] = 0.0
    else:
        raise ValueError(qi_on)
    return x, g


def losses(out, P, idx, lam, h_slice=None):
    reg, cls, _ = out
    tgt = torch.cat([P["a"][idx], P["y"][idx]], 1).to(DEV_)
    mse = ((reg - tgt) ** 2).mean()
    cl, mk = P["cl"][idx].to(DEV_), P["mk"][idx].to(DEV_)
    mk6 = torch.repeat_interleave(mk, len(HS), dim=1)
    bce = nn.functional.binary_cross_entropy_with_logits(cls, cl, reduction="none")
    bce = (bce * mk6).sum() / mk6.sum().clamp(min=1)
    return lam * mse + (1 - lam) * bce, mse, bce


def fit(data, tr_days, va_days, cfg, qi_on, lam, seed, max_epochs=12, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    Ptr, Pva = data.pack(tr_days), data.pack(va_days)
    net = CrossAssetNet(len(data.tks) + 1, len(CH), 7, 2 * len(HS), len(SMS) * len(HS), cfg["d_model"], cfg["heads"], cfg["blocks"], cfg["dropout"]).to(DEV_)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n, best, best_state, bad = len(Ptr["start"]), np.inf, None, 0
    for ep in range(max_epochs):
        net.train(); perm = torch.randperm(n)
        for s in range(0, n, 512):
            idx = perm[s:s + 512]
            x, g = batch(data, Ptr, idx, qi_on)
            loss, _, _ = losses(net(x, g), Ptr, idx, lam)
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate_loss(net, data, Pva, qi_on)
        if log: log(f"  epoch {ep} 내부 검증 분류 BCE {v:.4f}")
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: break
    net.load_state_dict(best_state)
    return net, best


@torch.no_grad()
def predict(net, data, P, qi_on):
    net.eval(); R, C = [], []
    for s in range(0, len(P["start"]), 1024):
        idx = torch.arange(s, min(s + 1024, len(P["start"])))
        x, g = batch(data, P, idx, qi_on)
        r, c, _ = net(x, g)
        R.append(r.cpu()); C.append(torch.sigmoid(c).cpu())
    return torch.cat(R).numpy(), torch.cat(C).numpy()


def evaluate_loss(net, data, P, qi_on):
    _, C = predict(net, data, P, qi_on)
    cl = P["cl"].numpy(); mk = np.repeat(P["mk"].numpy(), len(HS), axis=1) > 0
    return float(np.mean([log_loss(cl[mk[:, k], k], np.clip(C[mk[:, k], k], 1e-4, 1 - 1e-4), labels=[0, 1]) for k in range(C.shape[1]) if mk[:, k].sum() > 20]))


def sample_cfg(rng):
    return {"d_model": int(rng.choice([16, 32, 64])), "heads": int(rng.choice([2, 4])), "blocks": int(rng.choice([1, 2])),
            "dropout": float(rng.choice([0.1, 0.3])), "lr": float(rng.choice([3e-4, 1e-3])), "wd": float(rng.choice([1e-4, 1e-2])),
            "T": int(rng.choice([10, 30])), "lam": float(rng.choice([0.3, 0.5, 0.7]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "tune", "eval"])
    ap.add_argument("--qi", type=int, default=1)
    ap.add_argument("--qi_mode", choices=["all", "none", "etf", "cons"], default=None,
                    help="지정하면 --qi 대신 사용. etf = ETF QI 만, cons = 구성종목 QI+micro−mid 만 (분리 실험)")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="dl_out")
    ap.add_argument("--smoke_dates", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    qi_on = a.qi_mode if a.qi_mode else bool(a.qi)
    tag = a.qi_mode if a.qi_mode else str(a.qi)         # 출력 파일 이름용: 기존 실행은 "0"/"1" 그대로
    if a.mode == "smoke":
        dts = a.smoke_dates or DEV[:1]
        data = Data(dts, 10)
        d = dts[0]; n = len(data.day[d]["i"]); half = n // 2

        def cut(dd, lo, hi):
            return {k: (v[lo:hi] if isinstance(v, np.ndarray) else ({s: x[lo:hi] for s, x in v.items()} if isinstance(v, dict) else v)) for k, v in dd.items()}
        full = data.day[d]
        data.day[d], data.day[d + "_b"] = cut(full, 0, half), cut(full, half, n)
        cfg = {"d_model": 16, "heads": 2, "blocks": 1, "dropout": 0.1, "lr": 1e-3, "wd": 1e-4}
        net, best = fit(data, [d], [d + "_b"], cfg, qi_on, 0.5, 0, max_epochs=1, log=log)
        r, c = predict(net, data, data.pack([d + "_b"]), qi_on)
        log(f"smoke 통과: 표본 {n}, reg {r.shape}, cls {c.shape}, 내부 검증 BCE {best:.4f}, 장치 {DEV_}")
        return
    data_dates = DEV
    if a.mode == "tune":
        cfgs_path = out / f"tune_qi{a.qi}.json"
        rng = np.random.default_rng(0)
        tr = DEV[:8]
        res = []
        data_cache = {}
        for k in range(a.trials):
            cfg = sample_cfg(rng)
            if cfg["T"] not in data_cache:
                data_cache[cfg["T"]] = Data(tr, cfg["T"])
            data = data_cache[cfg["T"]]
            net, best = fit(data, tr[:-2], tr[-2:], cfg, qi_on, cfg["lam"], 0, max_epochs=10)
            res.append({**cfg, "inner_bce": best})
            log(f"trial {k} {cfg} → 내부 검증 분류 BCE {best:.4f}")
            json.dump(res, open(cfgs_path, "w"), ensure_ascii=False, indent=1)
        best = min(res, key=lambda r: r["inner_bce"])
        json.dump(best, open(out / f"best_qi{a.qi}.json", "w"), ensure_ascii=False, indent=1)
        log(f"선택된 설정: {best}")
        return
    cfg = json.load(open(a.cfg))
    data = Data(DEV, cfg["T"])
    rows = []
    for fi, fold in enumerate(WALK_FORWARD):
        for seed in range(a.seeds):
            tr, va = fold["train"], fold["val"]
            net, best = fit(data, tr[:-2], tr[-2:], {k: cfg[k] for k in ("d_model", "heads", "blocks", "dropout", "lr", "wd")}, qi_on, cfg["lam"], seed)
            P = data.pack(va)
            r, c = predict(net, data, P, qi_on)
            rows.append({"fold": fi, "seed": seed, "date": va[0], "reg": r, "cls": c, "P": P})
            log(f"fold {fi} seed {seed} 완료 (내부 BCE {best:.4f})")
    # 지표: 사건 시작 시점 AUC (SM × h), (a) MAE
    summ = []
    for SM in SMS:
        for hi, h in enumerate(HS):
            k = SMS.index(SM) * len(HS) + hi
            ys, ps, ds = [], [], []
            for sd in range(a.seeds):
                R = [x for x in rows if x["seed"] == sd]
                ys.append(np.concatenate([x["P"]["cl"].numpy()[x["P"][f"ev{SM}"], k] for x in R]))
                ps.append(np.concatenate([x["cls"][x["P"][f"ev{SM}"], k] for x in R]))
                ds = np.concatenate([x["P"]["date"][x["P"][f"ev{SM}"]] for x in R])
            p = np.mean(ps, 0)
            summ.append({"qi": tag, "smooth": SM, "h": h, "n_events": len(ys[0]), "pos": float(ys[0].mean()), "auc_seedmean_pred": roc_auc_score(ys[0], p),
                         "auc_per_seed": [roc_auc_score(ys[0], q) for q in ps]})
            np.save(out / f"pred_qi{tag}_sm{SM}_h{h}.npy", np.stack([ys[0], p]))
            np.save(out / f"dates_sm{SM}_h{h}.npy", ds)
    mae = []
    for hi, h in enumerate(HS):
        err = {"model": [], "mid_nav": [], "micro_nav": [], "persist": []}
        for x in [r for r in rows if r["seed"] == 0]:
            P = x["P"]; m = P["mk"].numpy()[:, 0] > 0
            truth = P["raw_a"][m, hi]
            err["model"].append(np.abs(x["reg"][m, hi] * data.a_sd[hi] - truth))
            err["mid_nav"].append(np.abs(truth))
            err["micro_nav"].append(np.abs(P["mm"][m] - truth))
            err["persist"].append(np.abs(P["persist"][m] - truth))
        mae.append({"qi": tag, "h": h, **{k: float(np.concatenate(v).mean()) for k, v in err.items()}})
    json.dump({"auc": summ, "mae_in_gap": mae, "cfg": cfg}, open(out / f"summary_qi{tag}.json", "w"), ensure_ascii=False, indent=1)
    log("완료: " + json.dumps(summ[:2], ensure_ascii=False))


if __name__ == "__main__":
    main()
