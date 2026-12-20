#!/usr/bin/env bash
# Run the offline E7 audit if available, then E8B smoke and full. No timers.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CONDA_ENV=${CONDA_ENV:-fastvlm}
[[ "$CONDA_ENV" == */* && ! -d "$CONDA_ENV" ]] && CONDA_ENV=fastvlm
export CONDA_ENV
source "${CONDA_SH:-$HOME/miniconda3/bin/activate}" "$CONDA_ENV"
set -u
X=${X:-/data/oss_bucket_0/wangziyi/vldat_experiments/sa1b_ldat}
A=${A:-$X/ablation}
L=${L:-/tmp/ablation}
mkdir -p "$L"
d7=${D7:-}
if [[ -z "$d7" && -s "$L/resolution7.last" ]]; then
    d7=$(cat "$L/resolution7.last")
    [[ -f "$d7/mode" ]] || d7=
fi
if [[ -z "$d7" ]]; then
    # Default full run names contain a sortable timestamp.
    for run in "$A"/resolution7_v1/full_*; do
        if [[ -f "$run/mode" && -f "$run/summary.txt" ]] && grep -q '^PASS full: 7ABC' "$run/summary.txt"; then
            d7=$run
        fi
    done
fi
if [[ -n "$d7" ]]; then
    echo "8A E7 source $d7"
    python scripts/ablation/check_resolution8a.py "$d7" --expect full \
        --sa1b_hd "$X/data/sa1b_hd_qa_eval.json" | tee "$L/resolution8a_$(date +%Y%m%d_%H%M%S)_$$.txt"
else
    echo "E7 run not found. 8B will recompute the single, blank and real views and include the count audit."
fi
unset RUN_ID
export EVAL_NPROC=${EVAL_NPROC:-4}
SMOKE=1 bash scripts/ablation/resolution8b.sh
SMOKE=0 bash scripts/ablation/resolution8b.sh
