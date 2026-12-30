"""OFI 방식 결정: LightGBM·G0+G1·과제 A·h=30 의 fold 별 macro F1 비교. Cont 가 6개 중 5개 이상 이기면 cont.

사용: python ofi_decision.py  (analysis/ofi_paper_folds.csv, analysis/ofi_cont_folds.csv 필요)
"""
import pandas as pd

from fv_analysis import OUT

MIN_WINS = 5


def _f1(res):
    return res[(res.task == "A") & (res.metric == "macro_f1")].set_index("fold").value.sort_index()


def decide(paper, cont, min_wins=MIN_WINS):
    a, b = _f1(paper), _f1(cont)
    wins = int((b > a).sum())
    return {"cont_wins": wins, "n_folds": int(len(a)), "choice": "cont" if wins >= min_wins else "paper"}


def main():
    paper = pd.read_csv(OUT / "ofi_paper_folds.csv")
    cont = pd.read_csv(OUT / "ofi_cont_folds.csv")
    d = decide(paper, cont)
    pd.DataFrame([d | {"paper_mean_f1": _f1(paper).mean(), "cont_mean_f1": _f1(cont).mean()}]).to_csv(
        OUT / "ofi_decision.csv", index=False)
    print(d)


if __name__ == "__main__":
    main()
