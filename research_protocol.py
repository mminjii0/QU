"""Research-stage date access and nested anchored split rules."""
import os


def inner_split(train_dates, n_val=2):
    dates = list(train_dates)
    if len(dates) <= n_val:
        raise ValueError("inner split needs more training dates than validation dates")
    return dates[:-n_val], dates[-n_val:]


def assert_stage_dates(stage, dates):
    import dataset as D

    dates = list(dates)
    allowed = {
        "development": set(D.DEV),
        "september_evaluation": set(D.TEST),
    }
    if stage not in allowed:
        raise ValueError(f"unknown research stage: {stage}")
    bad = set(dates) - allowed[stage]
    if bad:
        raise PermissionError(f"{stage} stage cannot read dates: {sorted(bad)}")
    if stage == "september_evaluation" and os.environ.get("QU_ALLOW_SEPTEMBER_EVAL") != "1":
        raise PermissionError("set QU_ALLOW_SEPTEMBER_EVAL=1 only after freeze review")
