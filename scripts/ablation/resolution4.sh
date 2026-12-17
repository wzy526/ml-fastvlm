#!/usr/bin/env bash
# Experiment 4. Paired GT/CN centre and extent interventions at two source resolutions.
# CUDA_VISIBLE_DEVICES=0 SMOKE=1 EVAL_NPROC=1 bash scripts/ablation/resolution4.sh
# CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 bash scripts/ablation/resolution4.sh
# python scripts/ablation/check_resolution4.py "$(cat /tmp/ablation/resolution4.last)" --expect full
source "$(dirname "${BASH_SOURCE[0]}")/resolution.sh"
