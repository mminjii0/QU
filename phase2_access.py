"""Phase 2 평가기간 접근 단계 (설계 3.2.1절). 동결된 research_protocol 을 바꾸지 않고 감싼다.

september_prequential_evaluation (expanding-origin): 평가일 d 마다 학습 읽기 date < d, 점수 date == d 만 허용, date > d 금지
september_fixed_evaluation (fixed-origin): 학습은 개발 14일만, 점수는 테스트 6일만
평가기간 날짜가 하나라도 걸리면 (prequential 평가일 d 자체 포함) QU_ALLOW_SEPTEMBER_EVAL=1 이 필요하다.
fixed-origin 을 개발 14일로 학습하는 것만으로는 필요 없다.

ACCESS_LOG 는 테스트·개발용 관찰장치다: 허용·거부된 시도를 모두 파일을 열기 전에 남긴다. 최종 접근 증거는 runner 가
set_access_sink 로 켜는 append-only 파일 로그다 (구현계획 Task 9): 한 줄씩 쓰고 flush+fsync 한 뒤에야 판정·반환한다.
"""
import json
import os
from datetime import datetime, timezone

import dataset as D
from research_protocol import assert_stage_dates as _phase1_assert_stage_dates

ACCESS_LOG = []
_SINK = None
ROLES = ("train", "score")
PREQUENTIAL, FIXED = "september_prequential_evaluation", "september_fixed_evaluation"


def set_access_sink(path):
    """append-only 파일 로그를 켠다. 이미 있는 파일에는 붙이지 않는다 (run-id 마다 새 파일)."""
    global _SINK
    if _SINK is not None:
        raise RuntimeError(f"access sink already open: {_SINK.name}")
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _SINK = open(path, "x", encoding="utf-8")


def close_access_sink():
    global _SINK
    if _SINK is not None:
        _SINK.close()
        _SINK = None


def _log(event):
    """메모리 기록 + (켜져 있으면) 파일 한 줄. 파일이 디스크에 닿은 뒤에야 돌아온다."""
    ACCESS_LOG.append(event)
    if _SINK is not None:
        line = {"utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"), "pid": os.getpid(), **event}
        _SINK.write(json.dumps(line, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        _SINK.flush()
        os.fsync(_SINK.fileno())


def assert_stage_dates(stage, dates):
    """Phase 1 단계 (development, september_evaluation) 는 그대로 넘기고, 날짜별 단계는 전용 함수만 쓰게 한다."""
    if stage in (PREQUENTIAL, FIXED):
        raise ValueError(f"{stage} needs a role: use assert_prequential_access / assert_fixed_access")
    _phase1_assert_stage_dates(stage, dates)


def _check(stage, score_date, role, dates, bad, reason):
    """기록을 먼저 남긴 뒤 판정한다 (거부도 기록)."""
    locked = bool((set(dates) | ({score_date} if score_date else set())) & set(D.TEST)) \
        and os.environ.get("QU_ALLOW_SEPTEMBER_EVAL") != "1"
    allowed = not bad and not locked
    _log({"stage": stage, "score_date": score_date, "role": role, "dates": list(dates), "allowed": allowed,
                       "reason": reason if bad else ("locked" if locked else "")})
    if bad:
        raise PermissionError(f"{stage} {role}{' for ' + score_date if score_date else ''} cannot read dates: {sorted(bad)}"
                              + (f" ({reason})" if reason else ""))
    if locked:
        raise PermissionError("set QU_ALLOW_SEPTEMBER_EVAL=1 only after freeze review")


def _role(role):
    if role not in ROLES:
        raise ValueError(f"unknown access role: {role}")


def assert_prequential_access(score_date, dates, role):
    _role(role)
    dates = list(dates)
    if score_date not in D.TEST:
        _check(PREQUENTIAL, score_date, role, dates, [score_date], "score date must be an evaluation date")
    unknown = sorted(set(dates) - set(D.DEV) - set(D.TEST))
    if unknown:
        _check(PREQUENTIAL, score_date, role, dates, unknown, "unknown dates")
    bad = [d for d in dates if (d >= score_date if role == "train" else d != score_date)]
    _check(PREQUENTIAL, score_date, role, dates, bad, "train < d, score == d")


def assert_fixed_access(dates, role):
    _role(role)
    dates = list(dates)
    allowed = set(D.DEV) if role == "train" else set(D.TEST)
    bad = sorted(set(dates) - allowed)
    _check(FIXED, None, role, dates, bad, "train = development days, score = evaluation days")


# ---------------------------------------------------------------- raw 파일 접근 (phase2_raw_io 가 부른다)

METADATA = "metadata"


def record_attempt(**event):
    """판정 전에 접근 시도를 남긴다 (날짜를 파싱하기 전, 거부될 시도 포함)."""
    _log({"event": "attempt", **event})


def record_metadata_access(stage, target):
    """ZIP 목록 조회 같은 metadata 접근: 내용은 읽지 않으므로 날짜 검사 없이 role="metadata" 로 기록한다."""
    _log({"stage": stage, "score_date": None, "role": METADATA, "dates": [], "allowed": True,
                       "reason": "", "target": target})


def assert_access(stage, dates, role, score_date=None):
    """파일 내용 접근 한 번의 판정 (기록 포함). 날짜별 단계는 전용 함수로, Phase 1 단계는 동결된 guard 로 판정한다."""
    if stage == PREQUENTIAL:
        return assert_prequential_access(score_date, dates, role)
    if stage == FIXED:
        return assert_fixed_access(dates, role)
    _role(role)
    dates = list(dates)
    try:
        _phase1_assert_stage_dates(stage, dates)
    except (PermissionError, ValueError) as e:
        _log({"stage": stage, "score_date": score_date, "role": role, "dates": dates, "allowed": False,
                           "reason": str(e)})
        raise
    _log({"stage": stage, "score_date": score_date, "role": role, "dates": dates, "allowed": True,
                       "reason": ""})
