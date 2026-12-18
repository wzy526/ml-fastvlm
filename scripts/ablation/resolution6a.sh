#!/usr/bin/env bash
# E6A. One frozen model per GPU, question sharding, no timing or cache experiments.
# CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=1 bash scripts/ablation/resolution6a.sh
# CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=0 bash scripts/ablation/resolution6a.sh
EVAL_NPROC=${EVAL_NPROC:-4}
source "$(dirname "${BASH_SOURCE[0]}")/resolution.sh"
