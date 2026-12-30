"""Phase 2 H2 추론: 날짜 안에서 짝지은 Politis–Romano stationary bootstrap.

- 각 날짜의 원자료 행(date·timestamp 순)을 하나의 index 로 재표본한다. y_true·pred_m00·pred_m10 등 모든 열이 같이 움직인다.
- 재표본한 날짜들을 이어 붙인 frame 에 statistic 을 처음부터 다시 적용한다. pooled_within_day_rank_ic 라면
  날짜별 순위도 replicate 마다 다시 매긴다 (중복 행은 평균 동률순위).
- H1 legacy bootstrap(원표본 순위의 30분·날짜 블록 재표본)은 이 모듈을 쓰지 않고 taskb_sec 을 그대로 호출한다.
- index 는 (날짜, 행 수, 평균 블록 길이, n_boot, seed) 마다 한 번 만들어 캐시하고 한 평가 실행 안의 모든 비교에 같이 쓴다.
  실행이 끝나면 index_cache_stats() 를 실행 로그에 남기고 clear_index_cache() 를 부른다.
- 유한하지 않은 replicate 는 개수를 기록한다. 유효 replicate 가 요청 수의 99% 미만이면 BootstrapFailure.
설계: docs/research/plans/2026-11-05-phase2-implementation-plan.md Task 5.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEYS = ("date", "timestamp")
CHUNK = 256          # 한 번에 만드는 draw 수 (메모리 상한). 값을 바꾸면 같은 seed 의 결과도 바뀐다.
MIN_VALID_PERCENT = 99


class BootstrapFailure(RuntimeError):
    """유효 replicate 가 요청 수의 MIN_VALID_PERCENT% 미만."""


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    n_boot: int
    seed: int
    mean_block: int
    n_boot_requested: int
    n_boot_valid: int
    n_boot_dropped: int


def stationary_indices(n: int, *, mean_block: int, rng: np.random.Generator, n_boot: int | None = None) -> np.ndarray:
    """원형 stationary bootstrap index. n_boot=None 이면 (n,), 아니면 (n_boot, n).

    위치마다 확률 1/mean_block 로 새 블록을 시작하고(첫 위치는 항상 시작) 시작점은 0..n-1 균등,
    그 밖에는 앞 index + 1 (mod n). 원소 단위 반복문 없이 CHUNK 개 draw 씩 누적 최댓값으로 계산한다.
    """
    if n < 1 or mean_block < 1:
        raise ValueError("n, mean_block 은 1 이상")
    m = 1 if n_boot is None else int(n_boot)
    out = np.empty((m, n), dtype=np.int64)
    pos = np.arange(n)
    for s in range(0, m, CHUNK):
        b = min(CHUNK, m - s)
        restart = rng.random((b, n)) < 1.0 / mean_block
        restart[:, 0] = True
        start = rng.integers(0, n, size=(b, n))
        run = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)      # 지금 블록이 시작된 위치
        out[s:s + b] = (np.take_along_axis(start, run, axis=1) + pos - run) % n
    return out[0] if n_boot is None else out


def _date_key(date) -> int:
    return int(pd.Timestamp(date).strftime("%Y%m%d"))


_INDEX_CACHE: dict[tuple, np.ndarray] = {}


def date_indices(date, n: int, *, mean_block: int, n_boot: int, seed: int) -> np.ndarray:
    """한 날짜의 (n_boot, n) index. 같은 인자면 같은 (읽기 전용) 배열을 돌려준다."""
    key = (_date_key(date), int(n), int(mean_block), int(n_boot), int(seed))
    if key not in _INDEX_CACHE:
        rng = np.random.default_rng(np.random.SeedSequence([key[4], key[2], key[0]]))
        idx = stationary_indices(key[1], mean_block=key[2], rng=rng, n_boot=key[3]).astype(np.int32)
        idx.flags.writeable = False
        _INDEX_CACHE[key] = idx
    return _INDEX_CACHE[key]


def index_cache_stats() -> dict:
    """실행 로그용: cache entry 수와 index 배열이 차지하는 바이트."""
    return {"entries": len(_INDEX_CACHE), "bytes": int(sum(a.nbytes for a in _INDEX_CACHE.values()))}


def clear_index_cache() -> dict:
    """한 평가 실행이 끝날 때 부른다. 비우기 전의 index_cache_stats() 를 돌려준다."""
    stats = index_cache_stats()
    _INDEX_CACHE.clear()
    return stats


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in KEYS if c not in frame]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if frame.duplicated(list(KEYS)).any():
        raise ValueError("duplicate (date, timestamp) rows")
    return frame.sort_values(list(KEYS), kind="stable").reset_index(drop=True)


def _date_slices(f: pd.DataFrame):
    d = f["date"].to_numpy()
    cut = np.flatnonzero(d[1:] != d[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(f)]
    return [(d[s], s, e - s) for s, e in zip(starts, ends)]


def replicates_from_indices(frame: pd.DataFrame, *, statistic, indices: dict) -> np.ndarray:
    """indices: {date: (n_boot, n_date) index 배열}. replicate 마다 날짜별로 재표본해 이어 붙이고 statistic 을 적용."""
    f = _prepare(frame)
    parts = [(s, np.asarray(indices[d])) for d, s, _ in _date_slices(f)]
    n_boot = {p.shape[0] for _, p in parts}
    if len(n_boot) != 1:
        raise ValueError("n_boot differs across dates")
    out = np.empty(n_boot.pop())
    for b in range(len(out)):
        take = np.concatenate([s + p[b] for s, p in parts])
        out[b] = statistic(f.take(take))
    return out


def paired_stationary_interval(
    frame,
    *,
    statistic,
    mean_block: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> BootstrapResult:
    """Resample paired rows within each date, concatenate dates, and recompute statistic.

    95% percentile 구간. 유한하지 않은 replicate 는 개수를 기록하고 뺀다.
    유효 replicate 가 요청 수의 99% 미만이면 (2,000회면 1,980회 미만) BootstrapFailure.
    """
    f = _prepare(frame)
    estimate = float(statistic(f))
    idx = {d: date_indices(d, n, mean_block=mean_block, n_boot=n_boot, seed=seed) for d, _, n in _date_slices(f)}
    boot = replicates_from_indices(f, statistic=statistic, indices=idx)
    valid = boot[np.isfinite(boot)]
    n_valid = int(len(valid))
    if n_valid * 100 < MIN_VALID_PERCENT * int(n_boot):
        raise BootstrapFailure(f"valid replicates {n_valid}/{n_boot} < {MIN_VALID_PERCENT}%")
    lower, upper = np.percentile(valid, [2.5, 97.5])
    return BootstrapResult(estimate=estimate, lower=float(lower), upper=float(upper), n_boot=int(n_boot), seed=int(seed),
                           mean_block=int(mean_block), n_boot_requested=int(n_boot), n_boot_valid=n_valid,
                           n_boot_dropped=int(n_boot) - n_valid)
