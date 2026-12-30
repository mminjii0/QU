"""Phase 2 runner 파이프라인 본체 (구현계획 Task 10 Step 0). run_phase2_dev / run_phase2_test 가 함께 쓴다.

kind = "dev"  : 평가일 9/11~9/18 (Phase 1 walk-forward 와 같음). expanding = 평가일 전 모든 개발일 (Phase 1 fold 와 같아
                overlap parity 검사가 된다), fixed = 9/1~9/10 으로 한 번 학습. breakpoint 는 저장된 Phase 1 OOF 로 만든다.
kind = "test" : 평가일 9/21~9/30. expanding = 평가일 전 모든 날짜, fixed = 개발 14일로 한 번 학습. breakpoint 는 동결 파일만 읽는다.

순서: 원점 예측 (원점마다 별도 프로세스) → canonical 예측 저장·hash → 과학 평가표 (bootstrap 셀마다 별도 프로세스, 결과 순서 고정)
      → 체결 정렬 (날짜마다 별도 프로세스) → 신호 결합 → decile·coverage·QI 구간 → 내용 검증 → run manifest.
모든 파일 접근은 작업마다 analysis/phase2/logs/<run-id>/access-<작업>.jsonl 에 append-only 로 남는다.
fixed-origin 은 "한 번 학습": 같은 학습 데이터 fingerprint 의 fit 을 다시 하지 않고 처음 학습한 추정기로 6일을 채점한다.
모든 fit 직전에 코드의 파라미터와 추정기 get_params() 를 기록한다.
"""
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import resource
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as D
import phase2_access as PA
import phase2_manifest as PM
import run_research_models as RRM
from phase2_config import FEATURE_SETS, Phase2Config
from phase2_forecast import run_origin, to_canonical, validate_prediction_frame

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "docs" / "research" / "artifacts" / "phase2"
BREAKPOINTS = ARTIFACTS / "signal-breakpoints.json"
PHASE1_OOF = "analysis/phase1/fixed_c1_oof_predictions.parquet"
CFG = Phase2Config()
MAX_WORKERS = 4                                                          # 동시 작업 수 (작업마다 8 스레드)
THREAD_ENV = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
BOOT_MAX_WORKERS = 34                                                    # bootstrap 최대 동시 작업 수 (상한, 강제 아님)
BOOT_WORKER_PEAK_GIB = 7.0     # 사전 측정: dev-trial-2 worker peak RSS 최대 6.9 GiB (QI) → 올림
BOOT_MEM_FRACTION = 0.8                                                  # MemAvailable 중 bootstrap 에 쓸 비율
BOOT_THREAD_ENV = {k: "1" for k in THREAD_ENV}                           # bootstrap worker 는 스레드 1개
MODELS = ("ridge", "lgbm")                                               # Phase 1 실행 순서
STRIDE = 2
N_DEV_TRAIN = 8                                                          # Phase 1 walk-forward 첫 학습 길이 (9/1~9/10)
TRADE_HORIZONS = (10, 30)
QI_BLOCKS = (CFG.stationary_block_seconds, *CFG.stationary_sensitivity_seconds)


# ---------------------------------------------------------------- 원점

@dataclass(frozen=True)
class OriginJob:
    name: str
    kind: str                       # dev | test
    protocol: str                   # expanding | fixed
    score_dates: tuple
    train_dates: tuple
    origin: str


def score_dates(kind):
    return tuple(D.DEV[N_DEV_TRAIN:]) if kind == "dev" else tuple(D.TEST)


def origin_jobs(kind) -> list[OriginJob]:
    if kind not in ("dev", "test"):
        raise ValueError(kind)
    available = tuple(D.DEV) if kind == "dev" else tuple(D.DEV) + tuple(D.TEST)
    scores = score_dates(kind)
    jobs = [OriginJob(f"expanding-{d}", kind, "expanding", (d,), tuple(x for x in available if x < d), d)
            for d in scores]
    jobs.append(OriginJob(f"fixed-{scores[0]}", kind, "fixed", scores,
                          tuple(x for x in available if x < scores[0]), scores[0]))
    for j in jobs:
        if max(j.train_dates) >= min(j.score_dates):
            raise AssertionError(f"forecast-origin leakage: {j.name}")
    return jobs


def _stage(job):
    if job.kind == "dev":
        return "development", None
    return (PA.PREQUENTIAL, job.score_dates[0]) if job.protocol == "expanding" else (PA.FIXED, None)


def check_for(job, role):
    """한 원점의 접근 판정 함수 (기록 포함)."""
    stage, score_date = _stage(job)
    return lambda dates: PA.assert_access(stage, list(dates), role, score_date=score_date)


def read_processed(dates, *, check, role):
    """processed parquet: 시도 기록 → 판정 → (허용될 때만) Phase 1 과 같은 열·float32 로 읽기."""
    from run_baselines import needed_columns
    dates = list(dates)
    PA.record_attempt(source="processed", targets=[f"{d}.parquet" for d in dates], dates=dates, role=role)
    check(dates)
    out = {}
    for d in dates:
        df = pd.read_parquet(D.SRC / f"{d}.parquet", columns=needed_columns())
        out[d] = df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})
    return out


# ---------------------------------------------------------------- fit 기록·fixed-origin 재사용

_FIT_LOCK = threading.Lock()


def _fingerprint(name, params, X, y):
    h = hashlib.sha256(json.dumps([name, params], sort_keys=True, default=str).encode())
    h.update(np.ascontiguousarray(np.asarray(X, dtype=np.float64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y, dtype=np.float64)).tobytes())
    return h.hexdigest()


class _RecordedFit:
    """make_regressor 가 돌려주는 추정기를 감싼다: fit 직전 파라미터 기록, reuse 면 같은 학습 데이터의 fit 을 다시 하지 않는다."""

    def __init__(self, est, name, params, log, cache):
        self.est, self.name, self.params, self.log, self.cache = est, name, params, log, cache

    def fit(self, X, y):
        fp = _fingerprint(self.name, self.params, X, y)
        reused = self.cache is not None and fp in self.cache
        self.log.append({"model": self.name, "code_params": dict(self.params),
                         "get_params": PM._params(self.est), "fingerprint": fp, "reused": reused,
                         "n_rows": int(len(y)), "columns": list(getattr(X, "columns", []))})
        if reused:
            self.est = self.cache[fp]
        else:
            self.est.fit(X, y)
            if self.cache is not None:
                self.cache[fp] = self.est
        return self

    def predict(self, X):
        return self.est.predict(X)


@contextmanager
def recorded_fits(log, *, reuse):
    """RRM.make_regressor 를 이 블록 동안만 감싼다 (중첩·병렬 금지, finally 에서 원래 객체로)."""
    if not _FIT_LOCK.acquire(blocking=False):
        raise RuntimeError("recorded_fits is not re-entrant")
    original = RRM.make_regressor
    cache = {} if reuse else None
    RRM.make_regressor = lambda name, params: _RecordedFit(original(name, params), name, params, log, cache)
    try:
        yield
    finally:
        RRM.make_regressor = original
        _FIT_LOCK.release()


def run_origin_job(job: OriginJob, out_dir, log_dir) -> dict:
    """원점 하나 (별도 프로세스): 읽기 → 예측 → canonical parquet + fit 기록."""
    from fv_analysis import all_deviations
    from taskb import REF
    out_dir, log_dir = Path(out_dir), Path(log_dir)
    PA.set_access_sink(log_dir / f"access-{job.name}.jsonl")
    try:
        raw = read_processed(job.train_dates, check=check_for(job, "train"), role="train")
        raw |= read_processed(job.score_dates, check=check_for(job, "score"), role="score")
        raw = dict(sorted(raw.items()))
        devs = all_deviations(raw, REF)
        fits, parts = [], []
        with recorded_fits(fits, reuse=job.protocol == "fixed"):
            for d in job.score_dates:
                sec = run_origin(raw, devs, list(job.train_dates), d, list(MODELS), list(CFG.horizons), STRIDE,
                                 list(FEATURE_SETS), check=check_for(job, "train"))
                parts.append(to_canonical(sec, job.protocol, job.origin))
    finally:
        PA.close_access_sink()
    pred = pd.concat(parts, ignore_index=True)
    validate_prediction_frame(pred)
    n_unique = len(MODELS) * len(CFG.horizons) * len(FEATURE_SETS) * 3
    real = sum(not f["reused"] for f in fits)
    if real != (n_unique if job.protocol == "fixed" else n_unique * len(job.score_dates)):
        raise AssertionError(f"{job.name}: unexpected number of fits {real}")
    path = out_dir / f"{job.name}.parquet"
    pred.to_parquet(path, index=False)
    (out_dir / f"{job.name}-fits.json").write_text(PM.canonical_json(fits), encoding="utf-8")
    return {"job": asdict(job), "path": path.name, "sha256": PM.sha256_file(path), "n_fits": real,
            "n_reused": len(fits) - real, "n_rows": int(len(pred)),
            "fits_sha256": PM.sha256_file(out_dir / f"{job.name}-fits.json")}


# ---------------------------------------------------------------- 병렬 실행

def _pool(workers):
    for k, v in THREAD_ENV.items():
        os.environ.setdefault(k, v)
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def run_parallel(fn, args_list, workers=MAX_WORKERS):
    """결과는 입력 순서대로 (완료 순서와 무관). workers=0 이면 같은 프로세스에서 차례로."""
    if workers == 0:
        return [fn(*a) for a in args_list]
    with _pool(workers) as ex:
        futures = [ex.submit(fn, *a) for a in args_list]
        return [f.result() for f in futures]


# ---------------------------------------------------------------- bootstrap 작업 (독립 프로세스, 원자적 부분 파일)
# 병렬화는 계산 순서만 바꾼다: 작업 함수·seed·n_boot·재표본 index 규칙은 순차 실행과 같고, 결과는 작업 입력 순서로 합친다.

def _mem_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def bootstrap_workers(n_jobs, *, cap=BOOT_MAX_WORKERS, cpus=None, mem_available=None, peak_gib=BOOT_WORKER_PEAK_GIB):
    """실제 worker 수 = min(상한 34, 사용 가능 CPU, 메모리 안전 한도, 작업 수). 결정 근거를 함께 돌려준다."""
    cpus = len(os.sched_getaffinity(0)) if cpus is None else int(cpus)
    mem = _mem_available_bytes() if mem_available is None else int(mem_available)
    mem_limit = int(mem * BOOT_MEM_FRACTION // (peak_gib * 2**30))
    workers = min(cap, cpus, mem_limit, n_jobs)
    if workers < 1:
        raise RuntimeError(f"bootstrap: no safe worker count (cpus={cpus}, mem_limit={mem_limit}, n_jobs={n_jobs})")
    return workers, {"cap": cap, "cpus": cpus, "mem_available_bytes": mem, "mem_fraction": BOOT_MEM_FRACTION,
                     "worker_peak_gib": peak_gib, "mem_limit": mem_limit, "n_jobs": n_jobs, "workers": workers,
                     "thread_env": dict(BOOT_THREAD_ENV)}


class BootstrapJobsFailed(RuntimeError):
    """bootstrap 작업 실패: 실패 작업·오류와 완료·취소·미완료 작업 목록을 담는다 (FAILED.json 용)."""

    def __init__(self, failed, error, completed, cancelled, incomplete, out_dir):
        super().__init__(f"bootstrap job failed: {failed}")
        self.failed, self.error = failed, error
        self.completed, self.cancelled, self.incomplete = completed, cancelled, incomplete
        self.out_dir = str(out_dir)


@dataclass(frozen=True)
class BootJob:
    name: str
    fn: object            # 모듈 수준 함수 (spawn 으로 넘길 수 있어야 함)
    args: tuple
    seed: int
    n_boot: int


def _boot_worker_init():
    os.environ.update(BOOT_THREAD_ENV)
    from threadpoolctl import threadpool_limits
    global _BOOT_LIMITS
    _BOOT_LIMITS = threadpool_limits(limits=1)


def _append_line(path, record):
    line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def _now():
    return datetime.now(PM.KST).isoformat(timespec="seconds")


def _replicate_counts(result):
    frames = [f for f in result.values() if isinstance(f, pd.DataFrame)]
    def agg(col, how):
        cols = [pd.to_numeric(f[col], errors="coerce") for f in frames if col in f]
        if not cols:
            return None
        vals = pd.concat(cols, ignore_index=True).dropna()
        return None if vals.empty else int(getattr(vals, how)())
    return {"n_rows": int(sum(len(f) for f in frames)),
            "n_boot_requested_max": agg("n_boot_requested", "max"),
            "n_boot_valid_min": agg("n_boot_valid", "min"), "n_boot_valid_max": agg("n_boot_valid", "max"),
            "n_boot_dropped_min": agg("n_boot_dropped", "min"), "n_boot_dropped_max": agg("n_boot_dropped", "max")}


def part_name(index, job):
    return f"{index:03d}-{job.name}.pkl"


def run_boot_job(index, job, parts_dir, log_path):
    """작업 하나: 시작 기록 → 계산 → 임시 파일에 쓰고 os.replace 로 원자적 저장 → 종료 기록."""
    parts_dir = Path(parts_dir)
    base = {"job": job.name, "index": index, "pid": os.getpid(), "seed": job.seed, "n_boot": job.n_boot}
    started, t0 = _now(), time.perf_counter()
    _append_line(log_path, {**base, "event": "start", "started_kst": started})
    try:
        result = job.fn(*job.args)
    except BaseException as e:
        _append_line(log_path, {**base, "event": "failed", "started_kst": started, "finished_kst": _now(),
                                "seconds": round(time.perf_counter() - t0, 3), "error": repr(e)})
        raise
    rec = {**base, "event": "done", "started_kst": started, "finished_kst": _now(),
           "seconds": round(time.perf_counter() - t0, 3),
           "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,   # 프로세스 누적 peak
           **_replicate_counts(result)}
    final = parts_dir / part_name(index, job)
    tmp = parts_dir / f".{final.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump({"record": rec, "result": result}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    _append_line(log_path, rec)
    return rec


@contextmanager
def _boot_env():
    saved = {k: os.environ.get(k) for k in BOOT_THREAD_ENV}
    os.environ.update(BOOT_THREAD_ENV)                     # spawn 된 worker 가 numpy import 전에 보는 값
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_bootstrap_jobs(jobs, out_dir, *, workers=None):
    """jobs 를 독립 프로세스로 실행. 하나라도 실패·누락이면 RuntimeError, 부분 결과는 합치지 않는다.

    workers=None → bootstrap_workers() 로 결정, 0 → 같은 프로세스에서 차례로 (테스트·비교용).
    out_dir/parts/*.pkl 부분 파일, out_dir/jobs.jsonl 작업 로그, out_dir/workers.json 결정 근거.
    """
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True)                               # 이미 있으면 실패 (덮어쓰지 않음)
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("bootstrap job names must be unique")
    log_path = out_dir / "jobs.jsonl"
    if workers is None:
        workers, decision = bootstrap_workers(len(jobs))
    else:
        decision = {"workers": workers, "n_jobs": len(jobs), "explicit": True}
    PM.write_json(out_dir / "workers.json", decision)
    print(f"[bootstrap] {len(jobs)} jobs, workers={workers} -> {out_dir}", file=sys.stderr, flush=True)
    if workers == 0:
        for i, j in enumerate(jobs):
            try:
                run_boot_job(i, j, parts, log_path)
            except Exception as e:
                raise BootstrapJobsFailed(j.name, repr(e), names[:i], [], names[i + 1:], out_dir) from e
    else:
        with _boot_env(), ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                              initializer=_boot_worker_init) as ex:
            futures = {ex.submit(run_boot_job, i, j, parts, log_path): j.name for i, j in enumerate(jobs)}
            pending, completed = set(futures), []
            while pending:
                done, pending = wait(pending, return_when=FIRST_EXCEPTION)
                failed = [f for f in done if f.exception() is not None]
                completed += [futures[f] for f in done if f.exception() is None]
                for f in done:
                    if f.exception() is None:
                        rec = f.result()
                        print(f"[bootstrap] {len(completed)}/{len(jobs)} {rec['job']} {rec['seconds']:.0f}s "
                              f"pid={rec['pid']} peak={rec['peak_rss_bytes'] / 2**30:.1f}GiB",
                              file=sys.stderr, flush=True)
                if failed:
                    f = min(failed, key=lambda x: names.index(futures[x]))
                    cancelled = [futures[p] for p in pending if p.cancel()]
                    incomplete = [futures[p] for p in pending if not p.cancelled()]   # 실행 중이던 작업
                    for proc in list((ex._processes or {}).values()):   # 실행 중 작업을 기다리지 않고 종료
                        proc.terminate()
                    ex.shutdown(wait=False, cancel_futures=True)
                    order = lambda xs: sorted(xs, key=names.index)
                    raise BootstrapJobsFailed(futures[f], repr(f.exception()), order(completed), order(cancelled),
                                              order(incomplete + [futures[x] for x in failed if x is not f]),
                                              out_dir) from f.exception()
    return collect_bootstrap_parts(jobs, out_dir)


def collect_bootstrap_parts(jobs, out_dir):
    """모든 부분 파일이 정확히 있을 때만 입력 순서대로 결과를 돌려준다."""
    parts = Path(out_dir) / "parts"
    expected = [part_name(i, j) for i, j in enumerate(jobs)]
    found = sorted(p.name for p in parts.iterdir())
    if found != sorted(expected):
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        raise RuntimeError(f"bootstrap parts incomplete: missing={missing} extra={extra}")
    out = []
    for name, job in zip(expected, jobs):
        with open(parts / name, "rb") as fh:
            payload = pickle.load(fh)
        if payload["record"]["job"] != job.name:
            raise RuntimeError(f"bootstrap part mismatch: {name}")
        out.append(payload["result"])
    return out


def forecast(kind, run_dir, log_dir, workers=MAX_WORKERS):
    pdir = Path(run_dir) / "origins"
    pdir.mkdir(parents=True)
    jobs = origin_jobs(kind)
    results = run_parallel(run_origin_job, [(j, pdir, log_dir) for j in jobs], workers)
    pred = pd.concat([pd.read_parquet(pdir / r["path"]) for r in results], ignore_index=True)
    pred = pred.sort_values(["protocol", "model_kind", "feature_set", "target", "horizon", "date", "timestamp"],
                            kind="stable").reset_index(drop=True)
    validate_prediction_frame(pred)
    pred.to_parquet(Path(run_dir) / "predictions.parquet", index=False)
    return pred, results


# ---------------------------------------------------------------- Phase 1 overlap parity (dev)

def phase1_oof(root=ROOT):
    """저장된 Phase 1 OOF: Phase 1 manifest hash 를 먼저 확인한 뒤에만 읽는다."""
    from freeze_manifest import verify_manifest
    bad = verify_manifest(Path(root) / PM.PHASE1_MANIFEST)
    if bad:
        raise RuntimeError(f"phase1 freeze manifest mismatches: {bad}")
    return pd.read_parquet(Path(root) / PHASE1_OOF)


def overlap_parity(pred, oof) -> pd.DataFrame:
    """dev expanding 예측 vs Phase 1 OOF: (model, h) 별 최대 절대 차이 (bp), 짝 없는 행 수."""
    from phase2_forecast import MODEL_KIND
    o = oof.assign(model_kind=oof.model.map(MODEL_KIND), horizon=oof.h.astype(int),
                   timestamp=pd.to_datetime(oof.time))[["date", "timestamp", "model_kind", "feature_set", "target",
                                                        "horizon", "pred", "y"]]
    e = pred[pred.protocol == "expanding"]
    m = e.merge(o, on=["date", "timestamp", "model_kind", "feature_set", "target", "horizon"], how="outer",
                indicator=True)
    rows = []
    for (mk, h), g in m.groupby(["model_kind", "horizon"]):
        both = g["_merge"] == "both"
        rows.append({"model_kind": mk, "horizon": int(h), "n_rows": int(both.sum()),
                     "n_unmatched": int((~both).sum()),
                     "max_abs_diff_bp": float(np.abs(g.y_pred[both] - g.pred[both]).max()),
                     "max_abs_y_diff_bp": float(np.abs(g.y_true[both] - g.y[both]).max())})
    out = pd.DataFrame(rows)
    out["tolerance_bp"] = np.where(out.model_kind == "lightgbm", 0.0, 1e-7)
    out["passed"] = (out.n_unmatched == 0) & (out.max_abs_diff_bp <= out.tolerance_bp) & (out.max_abs_y_diff_bp == 0)
    return out


# ---------------------------------------------------------------- 과학 평가표 (병렬, 결과 순서 = build_scientific_tables)

def _cell_filter(pred, protocol=None, model_kind=None, horizon=None):
    m = np.ones(len(pred), bool)
    for col, v in (("protocol", protocol), ("model_kind", model_kind), ("horizon", horizon)):
        if v is not None:
            m &= (pred[col] == v).to_numpy()
    return pred[m]


def scientific_jobs(pred):
    """build_scientific_tables 와 같은 순서의 작업 목록."""
    import phase2_scientific_eval as SE
    cells = list(SE._cells(pred))
    jobs = [("h1", (p,), None) for p in sorted(pred.protocol.unique())]
    jobs += [("h2", c, (CFG.stationary_block_seconds, False)) for c in cells]
    jobs += [("h2", c, (b, True)) for b in CFG.stationary_sensitivity_seconds for c in cells if has_primary_cell(*c)]
    jobs += [("h23", c, None) for c in cells]
    return jobs


def has_primary_cell(protocol, model_kind, horizon):
    """민감도(600·3600초) 행이 생기는 셀인가: _h2_rows(primary_only=True) 와 같은 tags_for 판정 (대상 셀만 작업 생성)."""
    import phase2_scientific_eval as SE
    for new, base in SE.COMPARISONS:
        for hyp, method in (("H2-1", "direct"), ("H2-1", "decomposed"), ("H2-2", "decomposed")):
            cell = dict(protocol=protocol, horizon=horizon, model_kind=model_kind, method=method,
                        comparison=f"{new}-{base}", region="all", block_seconds=CFG.stationary_block_seconds)
            if SE.tags_for(hyp, **cell)[1]:
                return True
    return False


def scientific_job_name(kind, cell, extra):
    name = "-".join([kind, *[str(x) for x in cell]])
    return name if extra is None else f"{name}-b{extra[0]}" + ("-primary" if extra[1] else "")


def run_scientific_job(kind, cell, extra, pred_path, seed=0, n_boot=2000):
    import phase2_inference as PI
    import phase2_scientific_eval as SE
    pred = pd.read_parquet(pred_path)
    sub = _cell_filter(pred, *cell)
    try:
        if kind == "h1":
            return {"primary": SE.h1_legacy_table(sub)}
        if kind == "h2":
            block, primary_only = extra
            return {"primary": pd.DataFrame(SE._h2_rows(sub, block_seconds=block, seed=seed, n_boot=n_boot,
                                                       primary_only=primary_only))}
        rows, detail = SE.cause_classification_table(sub, seed=seed, n_boot=n_boot)
        return {"primary": rows, "detail": detail}
    finally:
        PI.clear_index_cache()


def scientific_tables(pred, pred_path, *, out_dir, workers=None, seed=0, n_boot=2000):
    import phase2_scientific_eval as SE
    SE._check_complete(pred)
    jobs = [BootJob(scientific_job_name(k, c, e), run_scientific_job, (k, c, e, str(pred_path), seed, n_boot),
                    seed, n_boot) for k, c, e in scientific_jobs(pred)]
    res = run_bootstrap_jobs(jobs, out_dir, workers=workers)
    primary = SE.with_gate(pd.concat([r["primary"] for r in res if len(r["primary"])], ignore_index=True))
    detail = pd.concat([r["detail"] for r in res if "detail" in r], ignore_index=True)
    return SE.ScientificTables(primary=primary, path=SE._path_table(pred), classification=detail,
                               daily=SE.daily_spearman_table(pred))


# ---------------------------------------------------------------- breakpoint 동결

def dev_oof_signals(oof):
    """Phase 1 OOF (긴 표) → make_signals 입력 형식."""
    from phase2_forecast import MODEL_KIND
    t = pd.to_datetime(oof.time)
    canon = pd.DataFrame({"date": oof.date.to_numpy(), "timestamp": t.to_numpy(), "origin": oof.date.to_numpy(),
                          "protocol": "phase1_dev_oof", "model_kind": oof.model.map(MODEL_KIND).to_numpy(),
                          "feature_set": oof.feature_set.to_numpy(), "target": oof.target.to_numpy(),
                          "horizon": oof.h.astype(int).to_numpy(), "y_true": oof.y.to_numpy(float),
                          "y_pred": oof.pred.to_numpy(float), "z": 0.0,
                          "row_id": (oof.date + "T" + t.dt.strftime("%H:%M:%S")).to_numpy()})
    from phase2_trade_eval import make_signals
    return make_signals(canon)


def build_breakpoints(oof, *, commit, root=ROOT):
    """동결 순서 1~4: 개발 OOF 만 읽어 breakpoint 와 메타데이터를 만든다 (key·record 순서 고정)."""
    from phase2_trade_eval import QUANTILES, fit_signal_breakpoints
    records = fit_signal_breakpoints(dev_oof_signals(oof))
    records = sorted(records, key=lambda r: (r["model_kind"], r["feature_set"], r["horizon"], r["signal_name"],
                                             r["breakpoint_type"], r["quantile"]))
    meta = {"quantiles": list(QUANTILES), "searchsorted_side": "right", "decile": "searchsorted(side='right') + 1",
            "breakpoint_types": ["signed", "absolute"], "keys": ["model_kind", "feature_set", "horizon", "signal_name"],
            "source": PHASE1_OOF, "source_sha256": PM.sha256_file(Path(root) / PHASE1_OOF),
            "source_dates": sorted(oof.date.unique().tolist()), "generating_commit": commit}
    return {"metadata": meta, "breakpoints": records}


def write_frozen_breakpoints(payload, path):
    """경로 필수: 시험 실행은 run 폴더, 중앙 게시는 run_phase2_dev 의 공식 실행만."""
    PM.write_json(path, payload)
    return PM.sha256_file(path)


def load_frozen_breakpoints(path, expected_sha256):
    """동결 순서 6~7: 새로 계산하지 않고 파일만 읽는다. hash 가 다르면 (테스트 데이터를 읽기 전에) 실패."""
    if PM.sha256_file(path) != expected_sha256:
        raise RuntimeError("signal breakpoint file does not match the freeze manifest hash")
    return json.loads(Path(path).read_text(encoding="utf-8"))["breakpoints"]


# ---------------------------------------------------------------- 체결

def trade_stage(kind, date):
    return ("development", None) if kind == "dev" else (PA.PREQUENTIAL, date)


def run_trade_day(kind, date, out_dir, log_dir) -> dict:
    """하루 체결 (별도 프로세스): 원자료 → 연속매매 체결의 직전·미래 호가 정렬 → 스프레드 분해."""
    import phase2_raw_io as RIO
    from phase2_spreads import trade_spread_table
    stage, score_date = trade_stage(kind, date)
    PA.set_access_sink(Path(log_dir) / f"access-trades-{date}.jsonl")
    try:
        fills = RIO.load_fill_frame(date, stage=stage, role="score", score_date=score_date)
        quotes = RIO.load_quote_frame(date, stage=stage, role="score", score_date=score_date)
    finally:
        PA.close_access_sink()
    out, excl = trade_spread_table(fills, quotes, horizons=TRADE_HORIZONS)
    gaps = [float((out.effective_half_spread_bp - out[f"price_impact_{h}_bp"] - out[f"realized_half_spread_{h}_bp"])
                  .abs()[out[f"mid_{h}"].notna()].max()) for h in TRADE_HORIZONS]
    path = Path(out_dir) / f"trades-{date}.parquet"
    out.assign(date=date).to_parquet(path, index=False)
    return {"date": date, "path": path.name, "exclusions": excl.assign(date=date).to_dict("records"),
            "identity_max_error_bp": max(gaps), "n_raw_trades": int(len(fills))}


def join_signals(trades, signals):
    """신호 계열마다 (protocol, model_kind, feature_set, horizon, signal_name) 체결에 신호를 붙인다."""
    from phase2_trade_eval import align_signals_with_exclusions
    keys = ["protocol", "model_kind", "feature_set", "horizon", "signal_name"]
    aligned, excl = [], []
    for k, s in signals.groupby(keys, sort=True):
        a, e = align_signals_with_exclusions(trades, s[["timestamp", "y_pred"]])
        aligned.append(a.assign(**dict(zip(keys, k))))
        excl.append(e.assign(**dict(zip(keys, k))))
    return pd.concat(aligned, ignore_index=True), pd.concat(excl, ignore_index=True)


def run_qi_job(aligned, breakpoints, grid, block, n_boot, seed):
    import phase2_inference as PI
    import phase2_trade_eval as TE
    try:
        return {"qi": TE.qi_decile_spread_interval(aligned, breakpoints, grid, mean_block=block, n_boot=n_boot,
                                                   seed=seed)}
    finally:
        PI.clear_index_cache()


def qi_intervals(aligned, breakpoints, grid, *, out_dir, workers=None, n_boot=2000, seed=0):
    jobs = [BootJob(f"qi-b{block}", run_qi_job, (aligned, breakpoints, grid, block, n_boot, seed), seed, n_boot)
            for block in QI_BLOCKS]
    return pd.concat([r["qi"] for r in run_bootstrap_jobs(jobs, out_dir, workers=workers)], ignore_index=True)


def trade_tables(trades, predictions, breakpoints, *, out_dir, workers=None, n_boot=2000, seed=0):
    import phase2_trade_eval as TE
    aligned, sig_excl = join_signals(trades, TE.make_signals(predictions))
    decile = pd.concat([TE.spread_by_signal_decile(aligned, breakpoints, w) for w in TE.WEIGHTS], ignore_index=True)
    coverage = pd.concat([TE.coverage_markout_curve(aligned, breakpoints, w) for w in TE.WEIGHTS], ignore_index=True)
    grid = TE.mid_return_grid(predictions)
    qi = qi_intervals(aligned, breakpoints, grid, out_dir=out_dir, workers=workers, n_boot=n_boot, seed=seed)
    return {"decile": decile, "coverage": coverage, "qi_interval": qi, "signal_exclusions": sig_excl}


def trades_stage(kind, run_dir, log_dir, workers=MAX_WORKERS):
    tdir = Path(run_dir) / "trades"
    tdir.mkdir(parents=True)
    res = run_parallel(run_trade_day, [(kind, d, tdir, log_dir) for d in score_dates(kind)], workers)
    trades = pd.concat([pd.read_parquet(tdir / r["path"]) for r in res], ignore_index=True)
    trades.to_parquet(Path(run_dir) / "trade_metrics.parquet", index=False)
    excl = pd.DataFrame([e for r in res for e in r["exclusions"]])
    return trades, excl, res


def spread_impact_results(tt, quote_excl):
    """체결 결과 한 표 (table 열로 구분): decile, coverage, QI 구간, 호가 정렬 제외, 신호 결합 제외."""
    parts = [tt["decile"].assign(table="decile"), tt["coverage"].assign(table="coverage"),
             tt["qi_interval"].assign(table="qi_interval"),
             quote_excl.assign(table="quote_exclusions"), tt["signal_exclusions"].assign(table="signal_exclusions")]
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- 결과 저장

TABLE_FILES = {"primary": "primary-results.csv", "path": "path-attribution.csv",
               "classification": "closure-classification.csv", "daily": "daily-results.csv",
               "spread": "spread-impact-results.csv"}


def write_tables(tables_dir, sci, spread) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frames = {"primary": sci.primary, "path": sci.path, "classification": sci.classification, "daily": sci.daily,
              "spread": spread}
    out = {}
    for k, f in frames.items():
        p = tables_dir / TABLE_FILES[k]
        f.to_csv(p, index=False)
        out[TABLE_FILES[k]] = PM.sha256_file(p)
    return out


def access_log_dates(log_dir) -> dict:
    """작업별 access log 에서 시도·허용된 날짜 (평가일 노출 검사용)."""
    attempted, allowed = set(), set()
    for p in sorted(Path(log_dir).glob("access*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            attempted |= set(e.get("dates") or [])
            if e.get("allowed") is True:
                attempted |= set(e.get("dates") or [])
                allowed |= set(e.get("dates") or [])
    return {"attempted": sorted(attempted), "allowed": sorted(allowed),
            "logs": {p.name: PM.sha256_file(p) for p in sorted(Path(log_dir).glob("access*.jsonl"))}}


def bootstrap_records(out_dir):
    out_dir = Path(out_dir)
    done = [json.loads(l) for l in (out_dir / "jobs.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"workers": json.loads((out_dir / "workers.json").read_text(encoding="utf-8")),
            "jobs_log_sha256": PM.sha256_file(out_dir / "jobs.jsonl"),
            "jobs": sorted([r for r in done if r["event"] == "done"], key=lambda r: r["index"])}


def failure_record(run_dir, exc, *, run_id, kind, commit) -> dict:
    """FAILED.json 내용: 실패 작업·오류, 완료·취소·미완료 작업, 작업 로그·worker 결정 hash, 실패 시각, commit."""
    run_dir = Path(run_dir)
    stages = {}
    for st in sorted((run_dir / "bootstrap").glob("*")) if (run_dir / "bootstrap").exists() else []:
        log = st / "jobs.jsonl"
        events = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        done = sorted({e["job"] for e in events if e["event"] == "done"})
        started = sorted({e["job"] for e in events if e["event"] == "start"})
        stages[st.name] = {"jobs_jsonl_sha256": PM.sha256_file(log) if log.exists() else None,
                           "workers_json_sha256": PM.sha256_file(st / "workers.json")
                           if (st / "workers.json").exists() else None,
                           "logged_done": done, "logged_started_not_done": sorted(set(started) - set(done)),
                           "logged_failed": sorted({e["job"] for e in events if e["event"] == "failed"})}
    rec = {"run_id": run_id, "kind": kind, "status": "failed", "official_result": False,
           "failed_kst": datetime.now(PM.KST).isoformat(timespec="seconds"), "commit": commit,
           "error": repr(exc), "error_type": type(exc).__name__, "bootstrap_stages": stages,
           "failed_job": None, "completed_jobs": None, "cancelled_jobs": None, "incomplete_jobs": None}
    if isinstance(exc, BootstrapJobsFailed):
        rec |= {"failed_job": exc.failed, "failed_job_error": exc.error, "failed_stage_dir": exc.out_dir,
                "completed_jobs": exc.completed, "cancelled_jobs": exc.cancelled, "incomplete_jobs": exc.incomplete}
    return rec


def run_pipeline(kind, run_id, run_dir, log_dir, *, breakpoints, commit, workers=MAX_WORKERS, boot_workers=None,
                 n_boot=2000):
    """dev·test 공통 본체. breakpoints 는 dev 면 방금 만든 record, test 면 동결 파일에서 읽은 record.

    workers: 원점·체결 날짜 작업 수, boot_workers: bootstrap 작업 수 (None → bootstrap_workers()).
    어느 단계든 실패하면 예외가 그대로 올라가 결과표·run manifest 를 만들지 않는다.
    """
    run_dir = Path(run_dir)
    started = datetime.now(PM.KST).isoformat(timespec="seconds")
    pred, origin_results = forecast(kind, run_dir, log_dir, workers)
    sci = scientific_tables(pred, run_dir / "predictions.parquet", out_dir=run_dir / "bootstrap" / "scientific",
                            workers=boot_workers, n_boot=n_boot)
    trades, quote_excl, trade_results = trades_stage(kind, run_dir, log_dir, workers)
    tt = trade_tables(trades, pred, breakpoints, out_dir=run_dir / "bootstrap" / "qi", workers=boot_workers,
                      n_boot=n_boot)
    spread = spread_impact_results(tt, quote_excl)
    table_hashes = write_tables(run_dir / "tables", sci, spread)
    return {"run_id": run_id, "kind": kind, "commit": commit, "started_kst": started,
            "finished_kst": datetime.now(PM.KST).isoformat(timespec="seconds"),
            "score_dates": list(score_dates(kind)), "origins": origin_results,
            "prediction_hashes": {"predictions.parquet": PM.sha256_file(run_dir / "predictions.parquet"),
                                  "trade_metrics.parquet": PM.sha256_file(run_dir / "trade_metrics.parquet")},
            "table_hashes": table_hashes,
            "trades": [{k: v for k, v in r.items() if k != "exclusions"} for r in trade_results],
            "identity_max_error_bp": max(r["identity_max_error_bp"] for r in trade_results),
            "environment": PM.environment(), "access": access_log_dates(log_dir),
            "bootstrap": {k: bootstrap_records(run_dir / "bootstrap" / k) for k in ("scientific", "qi")},
            "n_boot": n_boot}
