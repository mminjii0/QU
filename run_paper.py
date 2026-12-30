"""논문 벤치마크 모델(paper_model.py) 학습·평가, 과제 A (label_h 3분류).

입력: 자산별 1초 OFI 1~5 호가 [T × N × 5]. 자산 0 = ETF (논문의 지수선물), 나머지 = 구성종목 현물 37개
      (논문 Table 2 의 KF+CS 대응). 그날 PDF 밖 종목은 0 으로 가리고 마스크로 제외.
정규화: 자산·호가별 OFI 를 학습 날짜(그날 PDF 안 시점)의 표준편차로 나눔. 창이 하루 시작 전이면 0 으로 채움.
분할 (NOTES '분할')
  --split fixed : 학습 11일 / 검증 3일, 검증 macro F1 로 조기 종료 → 최적 epoch 를 기록
  --split walk  : walk-forward fold, --epochs 고정 학습 후 검증일 macro F1 → 기준선과 같은 *_folds.csv 형식
GPU 는 예약한 카드만: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<번호> python run_paper.py --device cuda ...

사용 예: python run_paper.py --split fixed --h 30 --device cuda --out paper_fixed_h30
        python run_paper.py --split walk --h 30 --epochs 3 --device cuda --out paper_walk_h30
        python run_paper.py --split fixed --h 10 --T 30 --max-steps 5 --epochs 1 --out smoke   (CPU 확인)
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import dataset as D
from fv_analysis import OUT
from metrics import class_weights
from paper_model import Config, PaperModel, loss_fn

LEVELS = range(1, 6)
GROUP = "OFI:ETF+CS"


def load_raw(dates, h):
    cols = ([f"etf_ofi_{i}" for i in LEVELS] + [f"{tk}_ofi_{i}" for tk in D.STOCKS for i in LEVELS]
            + [f"{tk}_w" for tk in D.STOCKS] + [f"label_{h}"])
    return D.load_days(dates, cols)


def day_arrays(df, h):
    """→ ofi [S, N, 5] (자산 0 = ETF, PDF 밖 0), mask [S, N], label [S] (NaN = 없음)."""
    S = len(df)
    ofi = np.empty((S, 1 + len(D.STOCKS), 5), np.float32)
    ofi[:, 0] = df[[f"etf_ofi_{i}" for i in LEVELS]].to_numpy(np.float32)
    for j, tk in enumerate(D.STOCKS, 1):
        ofi[:, j] = df[[f"{tk}_ofi_{i}" for i in LEVELS]].to_numpy(np.float32)
    mask = np.ones((S, ofi.shape[1]), bool)
    mask[:, 1:] = df[[f"{tk}_w" for tk in D.STOCKS]].to_numpy() > 0
    ofi[~mask] = 0.0
    return ofi, mask, df[f"label_{h}"].to_numpy(np.float32)


def ofi_scales(arrays, train):
    """자산·호가별 표준편차 [N, 5] (학습 날짜, PDF 안 시점만)."""
    ofi = np.concatenate([arrays[d][0] for d in train])
    mask = np.concatenate([arrays[d][1] for d in train])
    sd = np.ones(ofi.shape[1:], np.float32)
    for j in range(ofi.shape[1]):
        if mask[:, j].any():
            s = ofi[mask[:, j], j].std(axis=0)
            sd[j] = np.where(s > 0, s, 1.0)
    return sd


class Windows(torch.utils.data.Dataset):
    """표본 (날짜, t) → 과거 창 x [T, N, 5], 마스크 [T, N], 미래 OFI [P, N, 5], 라벨. 창에 t 이후 값은 없다."""

    def __init__(self, arrays, dates, sd, T, P, stride=1):
        self.T, self.P, self.days, self.index = T, P, [], []
        for k, d in enumerate(dates):
            ofi, mask, y = arrays[d]
            ofi = ofi / sd
            pad = lambda a, n, after=False: np.concatenate(
                [a, np.zeros((n,) + a.shape[1:], a.dtype)] if after else [np.zeros((n,) + a.shape[1:], a.dtype), a])
            self.days.append((pad(pad(ofi, T - 1), P, after=True), pad(pad(mask, T - 1), P, after=True), y))
            ts = np.flatnonzero(~np.isnan(y))[::stride]
            self.index.append(np.stack([np.full(len(ts), k), ts], 1))
        self.index = np.concatenate(self.index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, t = self.index[i]
        ofi, mask, y = self.days[k]
        s = t + self.T - 1                                       # 패딩 뒤 t 의 위치
        return (torch.from_numpy(ofi[t:s + 1]), torch.from_numpy(mask[t:s + 1]),
                torch.from_numpy(ofi[s + 1:s + 1 + self.P]), int(y[t]))

    def labels(self):
        return np.array([self.days[k][2][t] for k, t in self.index], int)


def batches(ds, batch_size, shuffle, seed=0, pin=False):
    """pin 은 cuda 일 때만 (CPU 실행에서 pin_memory 를 켜면 GPU 0 에 CUDA 문맥이 생긴다)."""
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=4,
                                       pin_memory=pin)


def to_dev(b, device):
    x, m, fut, y = b
    return (x.to(device, non_blocking=True), m.to(device, non_blocking=True),
            fut.to(device, non_blocking=True).permute(0, 2, 1, 3), y.to(device, non_blocking=True))


@torch.no_grad()
def predict(model, ds, device, batch_size):
    model.eval()
    preds, vs = [], []
    for b in batches(ds, batch_size, shuffle=False, pin=device.type == "cuda"):
        x, m, _, _ = to_dev(b, device)
        logits, _, v = model(x, m)
        preds.append(logits.argmax(-1).cpu())
        vs.append(v[:, -1].cpu())                                # 현재 시점 VSN 가중치 (RQ3 해석용)
    return torch.cat(preds).numpy(), torch.cat(vs).numpy()


def train(cfg, arrays, train_dates, val_date_list, a, device):
    """학습. val 이 있으면 epoch 마다 검증 macro F1. 반환: (model, epoch 기록, 최적 state)."""
    torch.manual_seed(a.seed)
    sd = ofi_scales(arrays, train_dates)
    tr = Windows(arrays, train_dates, sd, cfg.T, cfg.P, stride=a.stride)
    va = Windows(arrays, val_date_list, sd, cfg.T, cfg.P) if val_date_list else None
    w = class_weights(tr.labels())
    cw = torch.tensor([w[c] for c in range(cfg.n_classes)], dtype=torch.float32, device=device)
    model = PaperModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)    # Informer 'type1': epoch 마다 절반
    log, best = [], (-1.0, None, 0)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), np.zeros(3), 0
        pin = device.type == "cuda"
        for step, b in enumerate(batches(tr, a.batch_size, shuffle=True, seed=a.seed + ep, pin=pin)):
            if a.max_steps and step >= a.max_steps:
                break
            x, m, fut, y = to_dev(b, device)
            logits, ofi_pred, _ = model(x, m)
            loss, mse, ce = loss_fn(logits, ofi_pred, y, fut, m[:, -1].float(), cw, a.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += [loss.item(), mse.item(), ce.item()]
            n += 1
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "loss": tot[0] / n, "mse": tot[1] / n,
               "ce": tot[2] / n, "sec": time.time() - t0}
        sched.step()
        if va is not None:
            pred, _ = predict(model, va, device, a.batch_size * 2)
            rec["val_macro_f1"] = f1_score(va.labels(), pred, average="macro")
            if rec["val_macro_f1"] > best[0]:
                best = (rec["val_macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if va is not None and ep - best[2] >= a.patience:
            break
    return model, log, best, sd


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["fixed", "walk"], default="fixed")
    p.add_argument("--folds", nargs="*", type=int, default=None, help="walk-forward fold 번호 (기본 전체)")
    p.add_argument("--h", type=int, default=30)
    p.add_argument("--T", type=int, default=60)
    # 크기·학습 설정 기본값 = Informer 공개 코드 기본값 (d_model 512, head 8, dropout 0.05, Adam lr 1e-4 를
    # epoch 마다 절반, batch 32, 최대 6 epoch, patience 3). λ 는 공식 기본값이 없어 0.5.
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--st-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lam", type=float, default=0.5, help="손실의 예측 비중 λ")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--stride", type=int, default=2, help="학습 표본을 몇 초마다 쓸지 (검증은 전부, 기준선과 같음)")
    p.add_argument("--max-steps", type=int, default=0, help="epoch 당 최대 step (0 = 전부, 확인용)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="paper")
    a = p.parse_args(argv)
    if a.device == "cpu":                       # CPU 실행은 GPU 를 하나도 보지 않게 (예약 없는 GPU 사용 방지)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        torch.set_num_threads(8)
    device = torch.device(a.device)

    arrays = {d: day_arrays(df, a.h) for d, df in load_raw(D.DEV, a.h).items()}
    cfg = Config(n_assets=1 + len(D.STOCKS), T=a.T, P=a.h, d_model=a.d_model, n_heads=a.n_heads,
                 st_layers=a.st_layers, dropout=a.dropout, vsn_hidden=a.d_model)
    meta = {"args": vars(a), "config": asdict(cfg)}

    if a.split == "fixed":
        model, log, best, _ = train(cfg, arrays, D.TRAIN, D.VAL, a, device)
        meta |= {"best_epoch": best[2], "best_val_macro_f1": best[0], "log": log}
        if best[1] is not None:
            torch.save(best[1], OUT / f"{a.out}_best.pt")
        (OUT / f"{a.out}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"최적 epoch {best[2]}, 검증 macro F1 {best[0]:.4f}")
        return meta

    folds = list(enumerate(D.WALK_FORWARD))
    if a.folds is not None:
        folds = [folds[i] for i in a.folds]
    rows, vsn = [], []
    for i, f in folds:
        val = f["val"][0]
        model, log, _, sd = train(cfg, arrays, f["train"], None, a, device)
        va = Windows(arrays, [val], sd, cfg.T, cfg.P)
        pred, v = predict(model, va, device, a.batch_size * 2)
        y = va.labels()
        rows.append({"task": "A", "h": a.h, "group": GROUP, "model": "paper", "metric": "macro_f1",
                     "value": f1_score(y, pred, average="macro"), "n": len(y), "fold": i, "val_date": val})
        vsn.append(pd.DataFrame(v, columns=D.STOCKS).mean().rename(val))
        meta.setdefault("logs", {})[val] = log
        print(f"fold {i} (검증 {val}) macro F1 {rows[-1]['value']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"{a.out}_folds.csv", index=False)
    pd.concat(vsn, axis=1).to_csv(OUT / f"{a.out}_vsn.csv")         # 검증일 평균 VSN 종목 가중치
    (OUT / f"{a.out}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(res[["fold", "val_date", "value"]].round(4).to_string(index=False), "\n평균", round(res.value.mean(), 4))
    return res


if __name__ == "__main__":
    main()
