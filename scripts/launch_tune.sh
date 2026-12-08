#!/bin/sh
# usage: AUTOGRAD_SRC=... sh scripts/launch_tune.sh   (two detached processes)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
setsid nohup python3 scripts/tune.py --family ours --alphas 2 8 32 --betas 0.02 >> logs/tune_ours_b002.log 2>&1 < /dev/null &
setsid nohup python3 scripts/tune.py --family ours --alphas 2 8 32 --betas 0.2 >> logs/tune_ours_b02.log 2>&1 < /dev/null &
