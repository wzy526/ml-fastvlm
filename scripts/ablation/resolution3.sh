#!/usr/bin/env bash
# Experiment 3A (predicted vs oracle crops) + 3B (two source-resolution sweeps).
# CUDA_VISIBLE_DEVICES=0 SMOKE=1 EVAL_NPROC=1 bash scripts/ablation/resolution3.sh
# EVAL_NPROC=4 bash scripts/ablation/resolution3.sh
# python scripts/ablation/check_resolution3.py /tmp/ablation/resolution3_v1/<run>
# The shared launcher selects checkpoints and a distinct archive using this script's name.
source "$(dirname "${BASH_SOURCE[0]}")/resolution.sh"
