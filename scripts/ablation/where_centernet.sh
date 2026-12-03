#!/usr/bin/env bash
# Where-head with CenterNet's losses, 2B, against the main where-head (where_lm8_ce20.pt).
#   Same LM layer 8 cells, xattn head, three box sets and caps as the main head; one stage of
#   2100 steps at 3e-4 (the step count of the main head's two stages).
#   Loss: penalty-reduced focal on a size-adaptive Gaussian heatmap (sigmoid) + 0.1 x L1 on
#   log (w, h) + L1 on the in-cell centre offset, both at the box centre cells.
# Both heads are scored on the same held-out rows and V*: the existing hit / peak lines, plus
# the window the eval pipeline would open (GT centre inside, GT box covered, median area);
# the CenterNet head also with the offset-shifted centre and with 2 x its regressed size,
# and its sigmoid peaks on one- vs multi-box questions. Training only, no density head / eval.
#   SMOKE=1 bash scripts/ablation/where_centernet.sh    one step + 2 V* / held-out rows, /tmp only
# ~5.5 h.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
need "${DATA[@]}" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench"

WHERE_ARGS=(--model_path "$M2" --train_json "${DATA[@]}" --max_per_json 20000 40000 60000
            --head xattn --d 384 --eval_query question --feat lm:8)
CN=(--loss centernet --kappa 0.1667 --sigma_min 0.5 --size_w 0.1 --off_w 1 --lr 3e-4 --accum 4)

# last_eval LOG: the last held-out / V* block (the lines after the last held-out summary)
last_eval() {
    awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$1" \
        | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done
}

if [[ "${SMOKE:-0}" == 1 ]]; then
    ws=/tmp/abl_smoke_where_cn.pt
    rm -f "$ws"
    say "smoke: score the main where-head"
    CUDA_VISIBLE_DEVICES=0 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --load "$W2" --steps 0 \
        --max_per_json 16 --heldout 2 --vstar_n 2 > "$L/smoke_where_old.log" 2>&1
    grep -q "V\* window" "$L/smoke_where_old.log" \
        || { say "smoke scoring FAILED, see $L/smoke_where_old.log"; exit 1; }
    say "smoke: train the CenterNet where-head one step"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" "${CN[@]}" \
        --max_per_json 16 --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 --save "$ws" \
        > "$L/smoke_where_cn.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$ws" ] && grep -q "sigmoid peaks" "$L/smoke_where_cn.log" \
        || { say "smoke CenterNet FAILED, see $L/smoke_where_cn.log"; exit 1; }
    last_eval "$L/smoke_where_cn.log"
    rm -f "$ws" "$ws.json"
    say "smoke passed"
    exit 0
fi

WC=$A/heads/where_lm8_centernet.pt
if ! grep -qs "V\* window" "$L/where_old_win.log"; then
    say "score the main where-head on the same held-out rows and V*"
    CUDA_VISIBLE_DEVICES=0 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --load "$W2" --steps 0 \
        > "$L/where_old_win.log" 2>&1
    grep -qs "V\* window" "$L/where_old_win.log" \
        || say "main where-head scoring FAILED, see $L/where_old_win.log (the chain goes on)"
fi

if [ ! -f "$WC" ]; then
    say "train the CenterNet where-head"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" "${CN[@]}" \
        --steps 2100 --eval_every 700 --save "$WC" --out_boxes "$A/heads/where_lm8_centernet.json" \
        > "$L/where_centernet.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WC" ] || { say "CenterNet where-head FAILED, see $L/where_centernet.log"; exit 1; }
fi

say "main where-head (20 x soft CE + 50 x focal):"
last_eval "$L/where_old_win.log"
say "CenterNet where-head (step 2100):"
last_eval "$L/where_centernet.log"
say "done"
