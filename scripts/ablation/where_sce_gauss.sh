#!/usr/bin/env bash
# Two where-heads, one after the other, 2B, then compared with the main head (where_lm8_ce20.pt).
#   soft CE: uniform on the GT-box cells (focal 0, dilate 0).
#   gauss:   soft CE on a size-adaptive Gaussian at each box centre (kappa 1/6, sigma floor 0.5
#            cells, each box equal mass). Same Gaussian width as the CenterNet heatmap, no size
#            or offset head.
# Same LM layer 8, xattn head, three box sets and caps, one stage of 2100 steps at 3e-4.
# The main head is not retrained: its score is the one where_rescore.sh wrote
# ($L/rescore_old.log); if that is missing it is scored here.
#   SMOKE=1 bash scripts/ablation/where_sce_gauss.sh    one step of each, /tmp only
# ~1.5 h (the CenterNet run of the same length took ~45 min).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
need "${DATA[@]}" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench"

WHERE_ARGS=(--model_path "$M2" --train_json "${DATA[@]}" --max_per_json 20000 40000 60000
            --head xattn --d 384 --eval_query question --feat lm:8)
OPT=(--lr 3e-4 --accum 4)
GAUSS=(--loss gauss --kappa 0.1667 --sigma_min 0.5)

# last block of a log: from its last held-out summary to the end (covers that step's V* too)
last_eval() {
    awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$1" \
        | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done
}

if [[ "${SMOKE:-0}" == 1 ]]; then
    for loss in sce gauss; do
        ws=/tmp/abl_smoke_where_$loss.pt
        rm -f "$ws" "$ws.json"
        say "smoke: $loss, one step"
        extra=("${OPT[@]}" --focal_w 0 --ce_weight 1 --dilate 0)
        [ "$loss" = gauss ] && extra=("${OPT[@]}" "${GAUSS[@]}")
        torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
            "${extra[@]}" --max_per_json 16 --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 \
            --save "$ws" > "$L/smoke_where_$loss.log" 2>&1
        PORT=$((PORT + 10))
        [ -s "$ws" ] && grep -q "window " "$L/smoke_where_$loss.log" \
            || { say "smoke $loss FAILED, see $L/smoke_where_$loss.log"; exit 1; }
        rm -f "$ws" "$ws.json"
    done
    say "smoke passed"
    exit 0
fi

OLD=$L/rescore_old.log
if ! grep -qs "tok " "$OLD"; then
    say "score the main where-head"
    CUDA_VISIBLE_DEVICES=0 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --load "$W2" --steps 0 \
        > "$OLD" 2>&1
    grep -qs "tok " "$OLD" || { say "main where-head scoring FAILED, see $OLD"; exit 1; }
fi

WS=$A/heads/where_lm8_sce.pt
if [ ! -f "$WS" ]; then
    say "train the soft-CE where-head"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${OPT[@]}" --focal_w 0 --ce_weight 1 --dilate 0 --steps 2100 --eval_every 700 \
        --save "$WS" --out_boxes "$A/heads/where_lm8_sce.json" > "$L/where_sce.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WS" ] || { say "soft-CE where-head FAILED, see $L/where_sce.log"; exit 1; }
fi

WG=$A/heads/where_lm8_gauss.pt
if [ ! -f "$WG" ]; then
    say "train the Gaussian soft-CE where-head"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${OPT[@]}" "${GAUSS[@]}" --steps 2100 --eval_every 700 \
        --save "$WG" --out_boxes "$A/heads/where_lm8_gauss.json" > "$L/where_gauss.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WG" ] || { say "Gaussian where-head FAILED, see $L/where_gauss.log"; exit 1; }
fi

say "main where-head (20 x soft CE + 50 x focal):"
last_eval "$OLD"
say "uniform soft CE (step 2100):"
last_eval "$L/where_sce.log"
say "Gaussian soft CE (step 2100):"
last_eval "$L/where_gauss.log"
say "done"
