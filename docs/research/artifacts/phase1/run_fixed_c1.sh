#!/bin/bash
# Phase 1 최종 재실행: 1055be1 깨끗한 작업트리, 고정 C1, 6 fold, CPU
cd <1055be1 worktree>
export QU_PROCESSED_DIR=/data/minji/QU/processed OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
git status --porcelain --untracked-files=no; git rev-parse HEAD
for i in 0 1 2 3 4 5; do
  /data/minji/QU/.venv/bin/python run_research_models.py --folds $i --out fixed_c1 > analysis/phase1/fixed_c1_f${i}_log.txt 2>&1 &
done
wait
echo FOLDS_DONE $(date +%H:%M)
/data/minji/QU/.venv/bin/python run_research_models.py --summarize --out fixed_c1 > analysis/phase1/fixed_c1_summary_log.txt 2>&1
echo SUMMARY rc=$? $(date +%H:%M)
