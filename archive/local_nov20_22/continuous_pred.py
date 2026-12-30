"""보조 분석: h초 뒤 괴리 변화량(premium_{t+h} − premium_t, bp)의 연속형 예측. 개발 14일 walk-forward 6 fold. 테스트 미사용."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from pathlib import Path
import numpy as np, pandas as pd
import dataset as D
from baselines import fit, make_model
from features import build_day, select
from fv_analysis import all_deviations
from run_baselines import needed_columns, stack_rows
from taskb import REF

from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from baselines import LGBM_PARAMS

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "analysis" / "continuous_out")
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = ("G0", "G0+G1", "G0+G1+G2")
MODELS = ("linear", "lgbm", "lgbm_l1")     # lgbm_l1 = 사전 기록 밖 추가 분석 (L2 학습·MAE 지표 불일치 보조)
HS = (10, 30, 60)
STRIDE = 2

raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
       for d, df in D.load_days(D.DEV, needed_columns()).items()}
devs = all_deviations(raw, REF)


def target(df, h):
    prem = (df.etf_mid_last.astype("float64") / df.nav_mid.astype("float64") - 1) * 1e4
    return prem.shift(-h) - prem


rows = []
for i, f in enumerate(D.WALK_FORWARD):
    train, val = f["train"], f["val"][0]
    scales = D.stock_scales(train)
    X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
    for h in HS:
        ytr = pd.concat([target(raw[d], h) for d in train])
        idx = np.flatnonzero(np.isfinite(ytr.to_numpy()))[::STRIDE]
        Xtr_rows = stack_rows(X, train, idx)
        yv_all = target(raw[val], h); mv = np.isfinite(yv_all.to_numpy()); yv = yv_all[mv].to_numpy()
        ytr_med = float(np.median(ytr.iloc[idx].to_numpy()))
        rows.append({"fold": i, "val": val, "h": h, "group": "0예측", "model": "-", "MAE": np.mean(np.abs(yv)),
                     "RMSE": np.sqrt(np.mean(yv ** 2)), "R2": 0.0, "IC": np.nan, "ICs": np.nan, "n": int(mv.sum()),
                     "y0비율": float((yv == 0).mean())})
        rows.append({"fold": i, "val": val, "h": h, "group": "학습중앙값상수", "model": "-", "MAE": np.mean(np.abs(yv - ytr_med)),
                     "RMSE": np.sqrt(np.mean((yv - ytr_med) ** 2)), "R2": 1 - np.sum((yv - ytr_med) ** 2) / np.sum(yv ** 2),
                     "IC": np.nan, "ICs": np.nan, "n": int(mv.sum()), "y0비율": float((yv == 0).mean())})
        for g in GROUPS:
            Xtr, Xv = select(Xtr_rows, g), select(X[val], g)[mv]
            for name in MODELS:
                mdl = LGBMRegressor(**{**LGBM_PARAMS, "objective": "l1"}) if name == "lgbm_l1" else make_model(name, "reg")
                m = fit(mdl, Xtr, ytr.iloc[idx].to_numpy(), "reg")
                p = m.predict(Xv)
                sse = np.sum((yv - p) ** 2)
                rows.append({"fold": i, "val": val, "h": h, "group": g, "model": name, "MAE": np.mean(np.abs(yv - p)),
                             "RMSE": np.sqrt(np.mean((yv - p) ** 2)), "R2": 1 - sse / np.sum(yv ** 2),
                             "IC": np.corrcoef(p, yv)[0, 1], "ICs": spearmanr(p, yv)[0], "n": int(mv.sum()),
                             "y0비율": float((yv == 0).mean())})
    print(f"fold {i} (검증 {val}) 완료", flush=True)

R = pd.DataFrame(rows); R.to_csv(OUT / "continuous_folds.csv", index=False)
pd.set_option("display.width", 220)
S = R.groupby(["h", "group", "model"])[["MAE", "RMSE", "R2", "IC", "ICs"]].mean().round(4)
print(S.to_string())
print("\n[검증일 y=0 비율 fold 평균] ", R.groupby("h")["y0비율"].mean().round(3).to_dict())
print("\n[paired 차이: MAE(A) − MAE(B), 음수 = A 가 더 좋음 | fold 6개]")
pairs = [("G0+G1", "G0"), ("G0+G1+G2", "G0+G1"), ("G0+G1+G2", "G0")]
for h in HS:
    for model in MODELS:
        for a, b in pairs:
            x = R[(R.h == h) & (R.model == model) & (R.group == a)].set_index("fold").MAE
            y = R[(R.h == h) & (R.model == model) & (R.group == b)].set_index("fold").MAE
            d = (x - y).to_numpy(); se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"h={h:>2} {model:<8} {a:<9} − {b:<6}: 평균 {d.mean():+.5f}  SE {se:.5f}  차이/SE {d.mean() / se:+.2f}  {a}가 좋은 fold {(d < 0).sum()}/{len(d)}")
print("\n[paired 차이: 모델 MAE − 0예측 MAE, 음수 = 모델이 0 예측보다 좋음]")
for h in HS:
    z = R[(R.h == h) & (R.group == "0예측")].set_index("fold").MAE
    for model in MODELS:
        for g in GROUPS:
            x = R[(R.h == h) & (R.model == model) & (R.group == g)].set_index("fold").MAE
            d = (x - z).to_numpy(); se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"h={h:>2} {model:<8} {g:<9}: 평균 {d.mean():+.5f}  SE {se:.5f}  차이/SE {d.mean() / se:+.2f}  모델이 좋은 fold {(d < 0).sum()}/{len(d)}")
