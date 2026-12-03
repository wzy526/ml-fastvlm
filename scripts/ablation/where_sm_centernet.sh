#!/usr/bin/env bash
# Softmax CenterNet where-head, 2B. Holds $L/lock, so start it while where_sce_gauss.sh is
# running and it waits, then trains when the GPUs free up.
#   Heatmap: soft CE on the same Gaussian target as --loss gauss (kappa 1/6, sigma floor 0.5,
#            equal mass per box).
#   Size / offset: 0.1 x L1 on log (w, h) and L1 on the in-cell centre offset, at the box
#            centre cells. Five outputs per cell, 2100 steps at 3e-4, same data as the others.
# Read smass and size*|nat in the score, not mass: mass normalises the sigmoid map, and this
# head trains a softmax.
#   SMOKE=1 bash scripts/ablation/where_sm_centernet.sh    one step, /tmp only
# ~45 min once it has the GPUs.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
need "${DATA[@]}" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench"

WHERE_ARGS=(--model_path "$M2" --train_json "${DATA[@]}" --max_per_json 20000 40000 60000
            --head xattn --d 384 --eval_query question --feat lm:8)
SM=(--loss sm_centernet --kappa 0.1667 --sigma_min 0.5 --size_w 0.1 --off_w 1 --lr 3e-4 --accum 4)

last_eval() {
    awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$1" \
        | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done
}

if [[ "${SMOKE:-0}" == 1 ]]; then
    ws=/tmp/abl_smoke_where_smcn.pt
    rm -f "$ws" "$ws.json"
    say "smoke: softmax CenterNet, one step"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${SM[@]}" --max_per_json 16 --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 \
        --save "$ws" > "$L/smoke_where_smcn.log" 2>&1
    [ -s "$ws" ] && grep -q "regressed box" "$L/smoke_where_smcn.log" \
        || { say "smoke FAILED, see $L/smoke_where_smcn.log"; exit 1; }
    rm -f "$ws" "$ws.json"
    say "smoke passed"
    exit 0
fi

WS=$A/heads/where_lm8_smcn.pt
if [ ! -f "$WS" ]; then
    say "train the softmax CenterNet where-head"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${SM[@]}" --steps 2100 --eval_every 700 --save "$WS" \
        --out_boxes "$A/heads/where_lm8_smcn.json" > "$L/where_smcn.log" 2>&1
    [ -f "$WS" ] || { say "softmax CenterNet FAILED, see $L/where_smcn.log"; exit 1; }
fi

say "softmax CenterNet (step 2100):"
last_eval "$L/where_smcn.log"
say "done"
