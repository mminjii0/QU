"""논문 구조 기반 모델(deep_model.CrossAssetOFINet) 학습·평가: 과제 A (ETF 가격 방향, 논문 라벨).

입력 = ETF + KOSPI200 선물 + 구성종목 주식선물의 OFI 1~5호가 (논문 KF+CF 에 해당, G0+G3 대응). 선물이 없는 종목·PDF 밖 종목은 0.
분할: dataset.TRAIN(9/1~9/15) 으로 학습, dataset.VAL(9/16~9/18) 로 조기 종료와 평가 (방식 C). 테스트 날짜는 읽지 않는다.
논문과 다른 점·임의 값은 deep_model.py 상단과 NOTES '논문 모델 재구현 결정' 참조.

사용 (서버, GPU 1장): CUDA_VISIBLE_DEVICES=0 python train_deep.py --k 10 --out runs/k10
점검 (CPU): python train_deep.py --smoke
데이터 위치: 환경변수 QU_PROCESSED_DIR (현물), QU_FUTURES_DIR (선물) 로 지정 가능 (dataset.py · preprocess_futures.py 기본값 참조).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import dataset as D
from deep_model import CrossAssetOFINet
from metrics import class_weights
from preprocess_futures import OUT as FUT_DIR

LEVELS = range(1, 6)
CLIP = 10.0       # 학습 표준편차로 나눈 뒤 ±10 으로 자른다 (OFI 의 두꺼운 꼬리, 임의 값)


def asset_list(dates):
    """ETF, KOSPI200 선물, 그리고 개발 날짜 중 하루라도 주식선물이 있는 종목."""
    tks = set()
    for d in dates:
        cols = pd.read_parquet(FUT_DIR / f"{d}.parquet").columns
        tks |= {c.split("F_ofi_1")[0] for c in cols if c.endswith("F_ofi_1") and not c.startswith("k200f")}
    return ["ETF", "K200F"] + sorted(tks)


def load_day(date, assets, ks):
    """하루치 [n, N, 5] OFI 와 라벨. PDF 밖 종목의 선물 OFI 는 0 (features.group_g3 과 같은 처리)."""
    stock_cols = ["etf_ofi_%d" % i for i in LEVELS] + [f"{tk}_w" for tk in assets[2:]] + [f"label_{k}" for k in ks]
    base = pd.read_parquet(D.SRC / f"{date}.parquet", columns=stock_cols)
    miss = [tk for tk in assets[2:] if f"{tk}_w" not in base]
    assert not miss, f"현물 자료에 없는 선물 종목: {miss}"
    fut = pd.read_parquet(FUT_DIR / f"{date}.parquet")
    assert fut.index.equals(base.index), date
    n = len(base)
    x = np.zeros((n, len(assets), len(LEVELS)), np.float32)
    x[:, 0] = base[["etf_ofi_%d" % i for i in LEVELS]].to_numpy(np.float32)
    k2 = [f"k200f_ofi_{i}" for i in LEVELS]
    if all(c in fut for c in k2):
        x[:, 1] = fut[k2].to_numpy(np.float32)
    for j, tk in enumerate(assets[2:], start=2):
        cols = [f"{tk}F_ofi_{i}" for i in LEVELS]
        if all(c in fut for c in cols):
            v = fut[cols].to_numpy(np.float32)
            v[(base[f"{tk}_w"] <= 0).to_numpy()] = 0.0
            x[:, j] = v
    x = np.nan_to_num(x)
    return x, {k: base[f"label_{k}"].to_numpy(np.float32) for k in ks}


def make_windows(n, labels, T, P, stride, offset=0):
    """하루 안의 윈도만: 입력 [t-T+1, t], 예측 [t+1, t+P], 라벨 유효."""
    t = np.arange(T - 1 + offset, n - P, stride)
    return t[np.isfinite(labels[t])]


class WindowSet:
    """하루 단위 자료를 이어 붙여 GPU 에 올리고, 윈도는 하루를 넘지 않게 전역 인덱스로 벡터화해서 뽑는다."""

    def __init__(self, x_days, lab_days, T, P, k, stride, device):
        self.T, self.P, self.dev = T, P, device
        offs = np.concatenate([[0], np.cumsum([len(x) for x in x_days])])
        self.x = torch.from_numpy(np.concatenate(x_days)).to(device)
        lab = np.concatenate([l[k] for l in lab_days])
        self.lab = torch.from_numpy(np.nan_to_num(lab, nan=-1)).to(device)
        day, tg = [], []
        for d, (x, l) in enumerate(zip(x_days, lab_days)):
            t = make_windows(len(x), l[k], T, P, stride)
            day.append(np.full(len(t), d))
            tg.append(t + offs[d])
        self.day, self.t = np.concatenate(day), torch.from_numpy(np.concatenate(tg)).to(device)
        self.y = self.lab[self.t].long()
        self.ar_in, self.ar_out = torch.arange(-T + 1, 1, device=device), torch.arange(1, P + 1, device=device)

    def __len__(self):
        return len(self.t)

    def batch(self, idx):
        t = self.t[torch.as_tensor(idx, device=self.dev)]
        x = self.x[t[:, None] + self.ar_in]                              # [B,T,N,C]
        fut = self.x[t[:, None] + self.ar_out].permute(0, 2, 1, 3)       # [B,N,P,C]
        return x, fut, self.lab[t].long()


def run_epoch(model, ws, order, bs, loss_fn, lam, opt=None, P=10):
    train = opt is not None
    model.train(train)
    tot, n, preds, ys = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for s in range(0, len(order), bs):
            x, fut, y = ws.batch(order[s:s + bs])
            logits, pred, _ = model(x, P)
            loss = lam * nn.functional.mse_loss(pred, fut) + (1 - lam) * loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
            preds.append(logits.argmax(-1).cpu().numpy())
            ys.append(y.cpu().numpy())
    return tot / max(n, 1), np.concatenate(preds), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="예측 구간(초) = Informer 예측 길이 P")
    ap.add_argument("--T", type=int, default=60, help="입력 윈도(초)")
    ap.add_argument("--stride", type=int, default=5, help="학습 윈도 간격(초). 검증은 1초 간격 전부")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.5, help="예측 손실 비중 (식 12)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2, help="검증 손실이 개선되지 않는 에폭 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/deep")
    ap.add_argument("--smoke", action="store_true", help="CPU 점검용: 학습 3일·검증 1일, 작은 모델, 1 에폭")
    a = ap.parse_args()
    if a.smoke:
        a.T, a.stride, a.d_model, a.heads, a.blocks, a.epochs, a.bs, a.k = 20, 200, 16, 2, 1, 1, 64, 5
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else (a.device if a.device != "auto" else "cpu"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train_days, val_days = (D.TRAIN[:3], D.VAL[:1]) if a.smoke else (D.TRAIN, D.VAL)
    assert not set(train_days + val_days) & set(D.TEST)          # 테스트 날짜는 읽지 않는다
    assets = asset_list(train_days + val_days)
    ks = (5, 10, 30, 60)
    tr = [load_day(d, assets, ks) for d in train_days]
    va = [load_day(d, assets, ks) for d in val_days]
    # 학습 날짜만으로 자산·호가 단계별 표준편차 → 스케일
    allx = np.concatenate([x for x, _ in tr])
    sd = allx.reshape(len(allx), -1).std(0).reshape(allx.shape[1:])
    sd[sd == 0] = 1.0
    prep = lambda x: np.clip(x / sd, -CLIP, CLIP).astype(np.float32)
    tr_x, va_x = [prep(x) for x, _ in tr], [prep(x) for x, _ in va]
    tr_l, va_l = [l for _, l in tr], [l for _, l in va]

    P = a.k
    ws_tr = WindowSet(tr_x, tr_l, a.T, P, a.k, a.stride, dev)
    ws_va = WindowSet(va_x, va_l, a.T, P, a.k, 1 if not a.smoke else 100, dev)
    cw = class_weights(ws_tr.y.cpu().numpy())
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([cw[c] for c in sorted(cw)], dtype=torch.float32, device=dev))
    model = CrossAssetOFINet(len(assets), 5, 3, a.d_model, a.heads, 1, 1, a.blocks, dropout=a.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    print(f"자산 {len(assets)}개, 학습 윈도 {len(ws_tr)}, 검증 윈도 {len(ws_va)}, 파라미터 {sum(p.numel() for p in model.parameters()):,}, device={dev}", flush=True)

    best, bad, hist = (1e18, None), 0, []
    for ep in range(a.epochs):
        t0 = time.time()
        order = np.random.permutation(len(ws_tr))
        tl, _, _ = run_epoch(model, ws_tr, order, a.bs, loss_fn, a.lam, opt, P)
        vl, vp, vy = run_epoch(model, ws_va, np.arange(len(ws_va)), a.bs, loss_fn, a.lam, None, P)
        f1 = f1_score(vy, vp, average="macro")
        hist.append({"epoch": ep, "train_loss": tl, "val_loss": vl, "val_macro_f1": f1})
        print(f"epoch {ep} train {tl:.4f} val {vl:.4f} val macro F1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best[0]:
            best, bad = (vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best[1])
    vl, vp, vy = run_epoch(model, ws_va, np.arange(len(ws_va)), a.bs, loss_fn, a.lam, None, P)
    # 일별 점수와 찍기
    day_of = ws_va.day
    per_day = {val_days[d]: float(f1_score(vy[day_of == d], vp[day_of == d], average="macro")) for d in np.unique(day_of)}
    mode = int(pd.Series(vy).mode().iloc[0])
    guess = float(f1_score(vy, np.full(len(vy), mode), average="macro"))
    # VSN 가중치 (RQ3 용): 검증 윈도 평균
    with torch.no_grad():
        ws_ = []
        model.eval()
        for s in range(0, len(ws_va), a.bs):
            x, _, _ = ws_va.batch(np.arange(s, min(s + a.bs, len(ws_va))))
            ws_.append(model(x, P)[2].mean(1).cpu().numpy())
    vsn = np.concatenate(ws_).mean(0)
    res = {"args": vars(a), "assets": assets, "val_macro_f1": float(f1_score(vy, vp, average="macro")),
           "val_macro_f1_per_day": per_day, "guess_macro_f1": guess, "best_val_loss": vl,
           "n_train_windows": len(ws_tr), "n_val_windows": len(ws_va), "history": hist,
           "vsn_mean_weight": dict(zip(assets, map(float, vsn)))}
    (out / f"result_k{a.k}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save({"model": best[1], "assets": assets, "scale": sd}, out / f"model_k{a.k}.pt")
    print(f"최종 val macro F1 {res['val_macro_f1']:.4f} (찍기 {guess:.4f}), 일별 {per_day}")


if __name__ == "__main__":
    main()
