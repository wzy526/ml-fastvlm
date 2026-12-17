#!/usr/bin/env bash
# E5. Use a single idle GPU for latency comparisons by default.
# CUDA_VISIBLE_DEVICES=0 SMOKE=1 bash scripts/ablation/resolution5.sh
# CUDA_VISIBLE_DEVICES=0 SMOKE=0 bash scripts/ablation/resolution5.sh
# python scripts/ablation/check_resolution5.py "$(cat /tmp/ablation/resolution5.last)" --expect full
EVAL_NPROC=${EVAL_NPROC:-1}
source "$(dirname "${BASH_SOURCE[0]}")/resolution.sh"
