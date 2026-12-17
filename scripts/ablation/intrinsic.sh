#!/usr/bin/env bash
# Frozen Qwen3.5-2B, LR 640. Compare the original maps with attention / neutral attention.
# SA-1B also gets two prompts per eligible image, changing only the named object.
# SMOKE=1 EVAL_NPROC=1 bash scripts/ablation/intrinsic.sh
# For a pair-scoring retry only, SMOKE_VISCOT_FROM=<previous smoke directory>
# explicitly reuses its unpaired VisCoT split. Full runs always require fresh data.
# EVAL_NPROC=8 bash scripts/ablation/intrinsic.sh
# python3 scripts/ablation/check_intrinsic.py /tmp/ablation/intrinsic_v2/<run>
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -e
WC=$A/heads/where_lm8_smcn_hd.pt
SA=$X/data/sa1b_hd_qa_eval.json
VC=$OSS_DATA/extra_0916/viscot_bbox.heldout.json
need "$WC" "$SA" "$VC"
mode=full
[[ "${SMOKE:-0}" == 1 ]] && mode=smoke
reuse=${SMOKE_VISCOT_FROM:-}
if [[ -n "$reuse" ]]; then
    [[ "$mode" == smoke ]] || { say "SMOKE_VISCOT_FROM is only valid for smoke"; exit 1; }
    need "$reuse/mode" "$reuse/viscot.expected" "$reuse/viscot.json"
    [[ $(cat "$reuse/mode") == smoke && $(cat "$reuse/viscot.expected") == 16 ]] || {
        say "expected a 16-row smoke run at $reuse"; exit 1
    }
    python -c 'import sys; from pathlib import Path; from scripts.ablation.check_intrinsic import validate; validate(Path(sys.argv[1]), 16, False)' "$reuse/viscot.json"
fi
run=${RUN_ID:-${mode}_$(date +%Y%m%d_%H%M%S)_$$}
dir=$L/intrinsic_v2/$run
mkdir -p "$L/intrinsic_v2"
mkdir "$dir" || { say "choose a fresh RUN_ID (already exists: $dir)"; exit 1; }
if [[ "$mode" == full ]]; then
    # A different node can have an empty /tmp and the same shared archive.
    archive=$A/intrinsic_v2/$run
    mkdir -p "$A/intrinsic_v2"
    mkdir "$archive" || { say "cannot reserve $archive, choose a fresh RUN_ID"; exit 1; }
fi
echo "$mode" > "$dir/mode"
say "$mode run $dir, $EVAL_NPROC rank(s)"
if [[ "$EVAL_NPROC" == 1 ]]; then
    # Elastic vGPU can advertise the whole pool before allocating a single GPU.
    # Restrict enumeration before importing torch. Respect scheduler masks and UUIDs.
    visible=${CUDA_VISIBLE_DEVICES-0}
    visible=${visible%%,*}
    say "single process: python -u, CUDA_VISIBLE_DEVICES=$visible"
    launcher=(env "CUDA_VISIBLE_DEVICES=$visible" WORLD_SIZE=1 LOCAL_RANK=0 RANK=0 python -u)
fi
for name in sa1b_hd viscot; do
    if [[ "$name" == viscot && -n "$reuse" ]]; then
        cp "$reuse/viscot.json" "$reuse/viscot.expected" "$dir/"
        printf '%s\n' "$reuse" > "$dir/viscot.source"
        continue
    fi
    json=$VC
    fraction=8
    flags=(--intrinsic)
    if [[ "$name" == sa1b_hd ]]; then
        json=$SA
        fraction=9
        flags+=(--intrinsic_pairs)
    fi
    n=$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$json")
    held=$((n * fraction / 10))
    [[ "$held" -gt 3000 ]] && held=3000
    expected=$held
    if [[ "$mode" == smoke ]]; then
        expected=16
        flags+=(--held_eval_n 16)
    fi
    echo "$expected" > "$dir/$name.expected"
    log=$dir/$name.log
    say "$name ($expected rows) -> $log"
    if [[ "$EVAL_NPROC" != 1 ]]; then
        launcher=(torchrun --nproc_per_node "$EVAL_NPROC" --master_port "$PORT")
    fi
    if ! "${launcher[@]}" scripts/offset_feat_train.py \
        --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$WC" --n_win 1 \
        --crop_tok 400 --pe global --dat_alpha 0.8 --dat_ratio 0 --train_json "$json" \
        --image_root "$HOME/sft_data/train_split" --max_train 1 --held_from_train "$held" \
        --steps 0 --cfgs crop --train_cfg crop --cerr_only "${flags[@]}" \
        --out "$dir/$name.json" > "$log" 2>&1; then
        say "FAILED $name, see $log"
        # torchrun's exit summary can push the worker exception out of the tail.
        grep -am 1 -E '^[[:alnum:]_.]+(Error|Exception):' "$log" || true
        tail -n 35 "$log"
        exit 1
    fi
    PORT=$((PORT + 10))
done
python scripts/ablation/check_intrinsic.py "$dir" | tee "$dir/summary.txt"
if [[ "$mode" == full ]]; then
    cp "$dir"/{mode,*.expected,*.json,summary.txt} "$archive/"
    say "archived $archive"
fi
say "done $dir"
