#!/bin/bash
# Phase 1 단계 1: fold 0 을 기존 b3·m3 명령 그대로 CPU 재학습 (b3: run_v3.sh, m3: run_m3.sh 와 같은 인자)
cd /data/minji/QU
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
.venv/bin/python - > analysis/phase1/retrain_f0_env.json <<'PY'
import json, os, platform, subprocess, sys
import lightgbm, numpy, pandas, sklearn, scipy
from baselines import LGBM_PARAMS
print(json.dumps({
  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
  "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()),
  "host": platform.node(), "python": sys.version.split()[0], "device": "cpu",
  "cpu_count": os.cpu_count(),
  "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
  "versions": {"lightgbm": lightgbm.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__,
               "sklearn": sklearn.__version__, "scipy": scipy.__version__},
  "lgbm_params": LGBM_PARAMS,
  "commands": {"b3": "run_baselines.py --tasks B --futures --folds 0 --groups G0 G0+G1 G0+G1+G2 G0+G3 G0+G1+G3 G0+G1+G2+G3 --out phase1/retrain_b3_f0",
               "m3": "run_baselines.py --tasks B --direct --models lgbm --folds 0 --groups G0+G1+G2 --out phase1/retrain_m3_f0"},
  "original_b3_threads_note": "original b3 run (run_v3.sh) had LightGBM n_jobs=8 but uncapped BLAS threads for linear",
}, indent=1, ensure_ascii=False))
PY
.venv/bin/python run_baselines.py --tasks B --futures --folds 0 --groups G0 G0+G1 G0+G1+G2 G0+G3 G0+G1+G3 G0+G1+G2+G3 \
  --out phase1/retrain_b3_f0 > analysis/phase1/retrain_b3_f0_log.txt 2>&1 &
.venv/bin/python run_baselines.py --tasks B --direct --models lgbm --folds 0 --groups G0+G1+G2 \
  --out phase1/retrain_m3_f0 > analysis/phase1/retrain_m3_f0_log.txt 2>&1 &
wait
echo RETRAIN_F0_DONE $(date +%H:%M)
