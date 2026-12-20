#!/usr/bin/env bash
# E8B quality-only fixed four-window comparison. Respect the notebook's actual allocation.
EVAL_NPROC=${EVAL_NPROC:-4}
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    if [[ ! "$EVAL_NPROC" =~ ^[1-9][0-9]*$ || "$EVAL_NPROC" -gt "${#devices[@]}" ]]; then
        echo "EVAL_NPROC exceeds the visible device list or is invalid" >&2
        exit 1
    fi
fi
source "$(dirname "${BASH_SOURCE[0]}")/resolution.sh"
