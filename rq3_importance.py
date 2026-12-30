"""RQ3: 변수군(OFI · QI · 체결 흐름 · 괴리 이력 · ETF 호가 상태)과 구성종목별 기여.

주 과제 = RQ2a (괴리 변화 방향 3분류, δ=2bp), LightGBM, 개발 14일 walk-forward 6 fold, 테스트 미사용.
입력 = 서버 research_features 의 5개 블록 HIST+ETF+COFI+CQI+CTRADE (= 기존 G0+G1+G2 + 구성종목 체결 흐름, 선물 G3 는 쓰지 않는다). 방법 (NOTES 'RQ3 설계' 및 2026-11-21 수정 참조):
  1) 변수군 제거 후 재학습: 검증일 macro F1 하락
  2) 변수군 순열 중요도: 변수군의 열을 같은 행 순서로 한꺼번에 섞은 F1 하락 (N_PERM 회, 반복 간 표준편차 함께)
  3) TreeSHAP (LightGBM pred_contrib, 검증일 전체 행): 군 안 SHAP 를 행마다 부호를 유지해 합한 뒤 |.| 평균 (클래스 합산).
     열마다 |SHAP| 평균을 군 안에서 더하는 방식(상쇄 무시, 열 수가 많은 군에 유리)은 참고로 함께 저장한다.
  4) 군 간 상관 점검: 서로 다른 변수군의 열 사이 |Spearman| 최대·평균 (학습 날짜, 대체 효과 가능성)
  5) 데이터 기반 군집 순열 중요도: 열을 1−|Spearman| 거리로 계층 군집(average)해 군집 단위로 섞음 (Lopez de Prado 의 clustered MDA 방식).
     군집 수는 fold 마다 학습 날짜 열 행렬만으로 silhouette 가 최대인 값을 고른다 (레이블·중요도와 무관, 후보 격자 CLUSTER_GRID 는 임의).
     대상 h 는 시간 때문에 기본 30초만 (--cluster-hs).
fold 마다 중간 저장(pickle)해서 이어서 돌릴 수 있다.

사용: python rq3_importance.py [--out analysis/rq3_out] [--hs 10 30 60]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import f1_score, silhouette_score

import dataset as D
from baselines import fit, make_model
from research_features import build_day          # 서버 Phase 1 블록 (HIST·ETF·COFI·CQI·CTRADE)
from fv_analysis import all_deviations
from rq2a_direction import delta_y, to_label
from run_baselines import needed_columns, stack_rows
from taskb import REF

DELTA, STRIDE = 2.0, 2
N_PERM, N_PERM_CLUSTER, CORR_STRIDE = 10, 5, 5
CLUSTER_GRID = (20, 40, 60, 80, 120, 160, 200, 250, 300)      # silhouette 로 고를 군집 수 후보 (임의)
GROUPS = ("OFI", "QI", "체결흐름", "괴리이력", "ETF호가상태")


def analysis_group(col):
    """열 이름 → 분석 변수군. G1/G2/G4 는 접두어로, G0 는 이름으로 구분한다.
    ETF 호가 상태 = ETF 스프레드, LP 호가 비중(최우선호가 잔량 중 유동성공급자 몫이라 체결이 아니라 호가 쪽 변수)."""
    pre, name = col.split("__", 1)
    if pre == "COFI":
        return "OFI"
    if pre == "CQI":
        return "QI"
    if pre == "CTRADE":
        return "체결흐름"
    if pre == "HIST":
        return "괴리이력"
    if name.startswith("etf_ofi_"):          # ETF 블록
        return "OFI"
    if name == "etf_qi":
        return "QI"
    if name.startswith("etf_trade_imb"):
        return "체결흐름"
    return "ETF호가상태"


def stock_of(col):
    """종목별 열이면 종목코드, 아니면 None (wsum_*, micro_mid_bps, ETF 자체 열 등)."""
    pre, name = col.split("__", 1)
    tk = name.split("_")[0]
    return tk if pre in ("COFI", "CQI", "CTRADE") and tk in D.STOCKS else None


def macro_f1(model, X, y):
    return float(f1_score(y, model.predict(X), average="macro"))


def permuted_f1(model, Xv, yv, col_idx, rng, n_rep):
    """col_idx 의 열을 같은 행 순서로 섞은 macro F1 을 n_rep 번 반복해 리스트로 반환."""
    out = []
    for _ in range(n_rep):
        Xp = Xv.copy()
        Xp.iloc[:, col_idx] = Xp.iloc[:, col_idx].to_numpy()[rng.permutation(len(Xp))]
        out.append(macro_f1(model, Xp, yv))
    return out


def group_shap(contrib, idx):
    """군 기여 = 행마다 군 안 SHAP 를 부호를 유지해 합한 뒤 |.| 의 평균, 클래스에 대해 합산."""
    return float(np.abs(contrib[:, :, idx].sum(2)).mean(0).sum())


def group_shap_abs(contrib, idx):
    """참고(상쇄 무시): 열마다 |SHAP| 평균을 구해 군 안에서 더함."""
    return float(np.abs(contrib[:, :, idx]).mean(0).sum())


def choose_clusters(Z, dist, grid=CLUSTER_GRID):
    """군집 수 후보 중 silhouette 가 최대인 값 (변수 행렬만 사용). 후보가 너무 작아 실제 군집이 2개 미만이면 건너뜀.
    반환: (군집 라벨, 선택된 군집 수, silhouette, 후보별 silhouette)"""
    scores = {}
    for k in grid:
        lab = fcluster(Z, k, "maxclust")
        if 2 <= len(np.unique(lab)) < len(dist):
            scores[k] = float(silhouette_score(dist, lab, metric="precomputed"))
    k = max(scores, key=scores.get)
    return fcluster(Z, k, "maxclust"), k, scores[k], scores


def cross_group_corr(C, groups_arr):
    rows = []
    A = np.abs(C)
    for ia, a in enumerate(GROUPS):
        for b in GROUPS[ia + 1:]:
            ra, rb = np.where(groups_arr == a)[0], np.where(groups_arr == b)[0]
            if len(ra) and len(rb):
                m = A[np.ix_(ra, rb)]
                rows.append({"group_a": a, "group_b": b, "abs_corr_max": float(m.max()), "abs_corr_mean": float(m.mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "analysis" / "rq3_out"))
    ap.add_argument("--hs", nargs="+", type=int, default=[10, 30, 60])
    ap.add_argument("--cluster-hs", nargs="+", type=int, default=[30], help="군집 순열을 돌릴 h (시간이 오래 걸려 기본 30초만)")
    a = ap.parse_args()
    out = Path(a.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    raw = {d: df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
           for d, df in D.load_days(D.DEV, needed_columns()).items()}
    devs = all_deviations(raw, REF)

    G_rows, S_rows, C_rows, X_rows, K_rows = [], [], [], [], []
    for i, f in enumerate(D.WALK_FORWARD):
        train, val = f["train"], f["val"][0]
        part = parts / f"fold{i}.pkl"
        if part.exists():
            g_i, s_i, c_i, x_i, k_i = pd.read_pickle(part)
            G_rows += g_i; S_rows += s_i; C_rows += c_i; X_rows += x_i; K_rows += k_i
            print(f"fold {i} (검증 {val}) 저장본 사용", flush=True)
            continue
        scales = D.stock_scales(train)
        X = {d: build_day(D.add_features(raw[d], scales), devs[d]) for d in train + [val]}
        cols = list(X[val].columns)
        nf = len(cols)
        garr = np.array([analysis_group(c) for c in cols])
        gidx = {g: np.where(garr == g)[0] for g in GROUPS}
        w_val = {tk: float(raw[val][f"{tk}_w"].mean()) for tk in D.STOCKS}
        g_i, s_i, c_i, x_i, k_i = [], [], [], [], []

        # 4) 군 간 상관 + 5) 군집 (학습 날짜 행, h 와 무관하게 fold 마다 한 번)
        Xc = pd.concat([X[d][cols].iloc[::CORR_STRIDE] for d in train])
        Cm = Xc.corr(method="spearman").fillna(0).to_numpy()
        np.fill_diagonal(Cm, 1.0)
        for r in cross_group_corr(Cm, garr):
            x_i.append({"fold": i, "val": val} | r)
        dist = 1 - np.abs(Cm)
        Z = linkage(squareform(dist, checks=False), "average")
        clus, k_sel, sil, sil_all = choose_clusters(Z, dist)
        cluster_ids = np.unique(clus)
        k_i.append({"fold": i, "val": val, "k_selected": k_sel, "n_clusters": len(cluster_ids), "silhouette": sil,
                    "silhouette_by_k": str({int(k): round(v, 3) for k, v in sil_all.items()})})
        print(f"  fold {i}: silhouette 최대 군집 수 {k_sel} (silhouette {sil:.3f})", flush=True)

        for h in a.hs:
            ytr_all = pd.concat([delta_y(raw[d], h) for d in train])
            ltr = to_label(ytr_all, DELTA)
            idx = np.flatnonzero(ltr.notna().to_numpy())[::STRIDE]
            Xtr_all = stack_rows(X, train, idx)[cols]
            ytr = ltr.iloc[idx].astype(int).to_numpy()
            lv = to_label(delta_y(raw[val], h), DELTA)
            mv = lv.notna().to_numpy()
            Xv, yv = X[val][cols][mv], lv[mv].astype(int).to_numpy()
            base = {"fold": i, "val": val, "h": h}

            full = fit(make_model("lgbm", "clf"), Xtr_all, ytr, "clf")
            f1_full = macro_f1(full, Xv, yv)
            g_i.append(base | {"method": "full", "group": "전체", "n_cols": nf, "value": f1_full})

            rng = np.random.default_rng(0)
            for g in GROUPS:
                gi = gidx[g]
                if not len(gi):
                    continue
                rest = [c for c in cols if analysis_group(c) != g]
                m = fit(make_model("lgbm", "clf"), Xtr_all[rest], ytr, "clf")          # 1) 제거 후 재학습
                g_i.append(base | {"method": "drop_retrain", "group": g, "n_cols": len(gi), "value": macro_f1(m, Xv[rest], yv)})
                pf = permuted_f1(full, Xv, yv, gi, rng, N_PERM)                          # 2) 순열 (군 단위)
                g_i.append(base | {"method": "permutation", "group": g, "n_cols": len(gi),
                                   "value": float(np.mean(pf)), "sd_repeat": float(np.std(pf, ddof=1))})

            # 3) TreeSHAP (검증일 전체 행)
            contrib = np.asarray(full.predict(Xv, pred_contrib=True)).reshape(len(Xv), -1, nf + 1)[:, :, :nf]
            for g in GROUPS:
                gi = gidx[g]
                if len(gi):
                    g_i.append(base | {"method": "shap", "group": g, "n_cols": len(gi), "value": group_shap(contrib, gi),
                                       "shap_abs_sum": group_shap_abs(contrib, gi)})
            for tk in D.STOCKS:
                ti = np.array([j for j, c in enumerate(cols) if stock_of(c) == tk])
                if len(ti):
                    s_i.append(base | {"stock": tk, "weight": w_val[tk], "shap": group_shap(contrib, ti),
                                       "shap_abs_sum": group_shap_abs(contrib, ti), "n_cols": len(ti)})

            # 5) 군집 순열 중요도
            if h in a.cluster_hs:
                for cid in cluster_ids:
                    ci = np.where(clus == cid)[0]
                    pf = permuted_f1(full, Xv, yv, ci, rng, N_PERM_CLUSTER)
                    comp = pd.Series(garr[ci]).value_counts()
                    c_i.append(base | {"cluster": int(cid), "n_cols": len(ci), "dominant_group": comp.index[0],
                                       "dominant_share": float(comp.iloc[0] / len(ci)), "f1_drop": f1_full - float(np.mean(pf)),
                                       "sd_repeat": float(np.std(pf, ddof=1))})
            print(f"  fold {i} h={h}: 전체 macro F1 {f1_full:.4f}", flush=True)
        pd.to_pickle((g_i, s_i, c_i, x_i, k_i), part)
        G_rows += g_i; S_rows += s_i; C_rows += c_i; X_rows += x_i; K_rows += k_i
        print(f"fold {i} (검증 {val}) 완료", flush=True)

    G, S, Cl, Xg, Kd = pd.DataFrame(G_rows), pd.DataFrame(S_rows), pd.DataFrame(C_rows), pd.DataFrame(X_rows), pd.DataFrame(K_rows)
    Kd.to_csv(out / "rq3_cluster_k.csv", index=False)
    G.to_csv(out / "rq3_groups.csv", index=False)
    S.to_csv(out / "rq3_stocks.csv", index=False)
    Cl.to_csv(out / "rq3_clusters.csv", index=False)
    Xg.to_csv(out / "rq3_group_corr.csv", index=False)
    pd.set_option("display.width", 220)

    print("\n[군 간 상관] 학습 날짜 행, fold 평균 |Spearman| (최대 / 평균)")
    print(Xg.groupby(["group_a", "group_b"])[["abs_corr_max", "abs_corr_mean"]].mean().round(3).to_string())

    print("\n[변수군] fold 평균. 재학습·순열: 전체 대비 macro F1 하락(양수 = 기여, ± fold SE), 순열의 반복 SD, SHAP(행별 부호 합), SHAP 참고(|열| 합), 열당 평균")
    for h in a.hs:
        gh = G[G.h == h]
        full = gh[gh.method == "full"].set_index("fold").value
        rows = []
        for g in GROUPS:
            r = {"변수군": g, "열수": int(gh[gh.group == g].n_cols.iloc[0])}
            for m, name in (("drop_retrain", "재학습 하락"), ("permutation", "순열 하락")):
                x = gh[(gh.method == m) & (gh.group == g)].set_index("fold").value
                d = (full - x).dropna()
                r[name] = f"{d.mean():+.4f}±{d.std(ddof=1) / np.sqrt(len(d)):.4f}" if len(d) > 1 else ""
            r["순열 반복SD"] = round(float(gh[(gh.method == "permutation") & (gh.group == g)].sd_repeat.mean()), 5)
            sh = gh[(gh.method == "shap") & (gh.group == g)]
            r["SHAP"] = round(float(sh.value.mean()), 4)
            r["SHAP(|열|합)"] = round(float(sh.shap_abs_sum.mean()), 4)
            r["SHAP/열"] = round(float(sh.value.mean()) / r["열수"], 6)
            rows.append(r)
        T = pd.DataFrame(rows)
        print(f"h={h} (전체 macro F1 평균 {full.mean():.4f})")
        print(T.to_string(index=False))
        # 방법 간 순위 일치
        key = {n: T[n].astype(str).str.extract(r"([+-]?\d\.\d+)")[0].astype(float) if T[n].dtype == object else T[n]
               for n in ("재학습 하락", "순열 하락", "SHAP")}
        ranks = pd.DataFrame(key).rank(ascending=False)
        print("  방법 간 순위 상관(Spearman):", {f"{x}~{y}": round(float(ranks[x].corr(ranks[y])), 2)
                                           for x, y in (("재학습 하락", "순열 하락"), ("재학습 하락", "SHAP"), ("순열 하락", "SHAP"))})

    print("\n[군집 수 선택] fold 별 silhouette 최대 군집 수 (silhouette 가 낮으면 군집 구조가 약함)")
    print(Kd[["fold", "k_selected", "n_clusters", "silhouette"]].round(3).to_string(index=False))
    if len(Cl):
        print("\n[군집 순열] h=%s: 군집 단위 순열 F1 하락 fold 평균 상위 10 (군집별 지배 변수군)" % a.cluster_hs)
        top = (Cl.groupby(["h", "cluster", "n_cols", "dominant_group"]).f1_drop.mean().reset_index()
               .sort_values("f1_drop", ascending=False).head(10))
        print(top.round(4).to_string(index=False))
        print("지배 변수군별 군집 F1 하락 합(fold 평균):")
        print(Cl.groupby(["fold", "dominant_group"]).f1_drop.sum().groupby("dominant_group").mean().round(4).to_string())

    print("\n[종목] SHAP(행별 부호 합) fold 평균 상위 10, 구성 비중, 순위 안정성(fold 간 Spearman 평균)")
    for h in a.hs:
        sh = S[S.h == h].pivot(index="stock", columns="fold", values="shap")
        wt = S[S.h == h].groupby("stock").weight.mean()
        top = sh.mean(1).sort_values(ascending=False).head(10)
        rho = sh.corr(method="spearman").to_numpy()
        print(f"h={h}: 비중과의 Spearman {sh.mean(1).corr(wt, method='spearman'):+.3f}, fold 간 순위 상관 평균 {rho[np.triu_indices_from(rho, 1)].mean():+.3f}, 상위 5개 비중 {top.head(5).sum() / sh.mean(1).sum():.3f}")
        print(pd.DataFrame({"SHAP": top.round(4), "구성비중": wt[top.index].round(4)}).to_string())


if __name__ == "__main__":
    main()
