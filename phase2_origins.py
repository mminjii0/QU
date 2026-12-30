"""Phase 2 예측 원점 (설계 3절): expanding-origin 은 평가일마다 그 전 거래일만, fixed-origin 은 첫 평가일 전 거래일로 한 번만 학습한다."""
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class OriginSplit:
    protocol: str
    score_date: date
    train_dates: tuple[date, ...]


def build_origin_splits(
    available_dates: tuple[date, ...],
    score_dates: tuple[date, ...],
    protocol: str,
) -> tuple[OriginSplit, ...]:
    if protocol not in {"expanding", "fixed"}:
        raise ValueError(f"unknown protocol: {protocol}")
    first_score = min(score_dates)
    fixed_train = tuple(d for d in available_dates if d < first_score)
    splits = []
    for score_date in score_dates:
        train_dates = fixed_train if protocol == "fixed" else tuple(
            d for d in available_dates if d < score_date
        )
        if not train_dates or max(train_dates) >= score_date:
            raise AssertionError("forecast-origin leakage")
        splits.append(OriginSplit(protocol, score_date, train_dates))
    return tuple(splits)
