#!/usr/bin/env bash
# Experiment 2, frozen checkpoint. No where/box/density heads or training.
# CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 SMOKE=1 bash scripts/ablation/resolution.sh
# EVAL_NPROC=4 bash scripts/ablation/resolution.sh
# python scripts/ablation/check_resolution.py /tmp/ablation/resolution_v1/<run>
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -e
sa=$X/data/sa1b_hd_qa_eval.json
vc=$OSS_DATA/extra_0916/viscot_bbox.heldout.json
need "$sa" "$vc"
mode=full
[[ "${SMOKE:-0}" == 1 ]] && mode=smoke
[[ "$EVAL_NPROC" =~ ^[1-9][0-9]*$ ]] || { say "invalid EVAL_NPROC"; exit 1; }
run=${RUN_ID:-${mode}_$(date +%Y%m%d_%H%M%S)_$$}
dir=$L/resolution_v1/$run
mkdir -p "$L/resolution_v1"
mkdir "$dir" || { say "choose a fresh RUN_ID (already exists: $dir)"; exit 1; }
if [[ "$mode" == full ]]; then
    archive=$A/resolution_v1/$run
    mkdir -p "$A/resolution_v1"
    mkdir "$archive" || { say "cannot reserve $archive, choose a fresh RUN_ID"; exit 1; }
fi
echo "$mode" > "$dir/mode"
echo "$EVAL_NPROC" > "$dir/world"
log=$dir/worker.log
say "$mode run $dir, $EVAL_NPROC rank(s), log $log"
if [[ "$EVAL_NPROC" == 1 ]]; then
    # Restrict enumeration before torch sees the elastic vGPU pool.
    visible=${CUDA_VISIBLE_DEVICES-0}
    launcher=(env "CUDA_VISIBLE_DEVICES=${visible%%,*}" WORLD_SIZE=1 LOCAL_RANK=0 RANK=0 python -u)
else
    launcher=(torchrun --nproc_per_node "$EVAL_NPROC" --master_port "$PORT")
fi
if ! "${launcher[@]}" scripts/resolution_probe.py --model "$M2" --mode "$mode" \
    --image_root "$HOME/sft_data/train_split" --sa1b_hd "$sa" --viscot "$vc" --out "$dir" > "$log" 2>&1; then
    say "FAILED, see $log"
    grep -am 1 -E '^[[:alnum:]_.]+(Error|Exception):' "$log" || true
    tail -n 35 "$log"
    exit 1
fi
python scripts/ablation/check_resolution.py "$dir" | tee "$dir/summary.txt"
if [[ "$mode" == full ]]; then
    cp "$dir"/{mode,world,rank-*.json,summary.txt} "$archive/"
    say "archived $archive"
fi
say "done $dir"
