"""과제 B: 괴리 이벤트에서 라벨①(붙음)·라벨②(누가 닫나)를 두 수익률 예측으로부터 도출.

학습: 매 1초 시점에서 h초 뒤 ETF 수익률(r_etf)과 mid NAV 수익률(r_nav)을 bp 로 회귀.
평가: fold 검증일의 2σ 이벤트 시점에서 예측값으로
  라벨① 점수 = −|dev_t + r_etf − r_nav|  (남을 괴리가 작을수록 붙을 가능성 큼)
  라벨②       = event_labels.label_events 와 같은 규칙 (e = −s·r_etf, n = s·r_nav, C = e + n)
"""
import numpy as np
import pandas as pd

from event_labels import L2, SMOOTH, label_events

REF = "nav_mid"
ETF = "etf_mid_last"
__all__ = ["L2", "REF", "ETF", "targets", "fold_sigma", "fold_events", "derive"]


def targets(df, h):
    r_etf = (df[ETF].shift(-h) / df[ETF] - 1) * 1e4
    r_nav = (df[REF].shift(-h) / df[REF] - 1) * 1e4
    return r_etf, r_nav


def fold_sigma(devs, train_dates):
    return float(pd.concat([devs[d].rolling(SMOOTH, min_periods=1).mean() for d in train_dates]).std())


def fold_events(days, devs, sigma, dates, **kw):
    """kw: enter / exit (σ 배수, 기본 2.0 / 0.5 = 기존과 동일), thr_in / thr_out (날짜별 시점 배열)."""
    return label_events({d: days[d] for d in dates}, devs, sigma, fv_col=REF, **kw)


def derive(dev_t, sign, r_etf, r_nav):
    dev_t, sign, r_etf, r_nav = (np.asarray(a, float) for a in (dev_t, sign, r_etf, r_nav))
    score1 = -np.abs(dev_t + r_etf - r_nav)
    e, n = -sign * r_etf, sign * r_nav
    c = e + n
    label2 = np.where(c < np.abs(dev_t) / 2, "안 닫힘",
                      np.where(e >= 2 / 3 * c, "ETF 이동",
                               np.where(n >= 2 / 3 * c, "NAV 이동", "둘 다")))
    return score1, label2
