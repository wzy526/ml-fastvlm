#!/usr/bin/env bash
# Rescore the main where-head (where_lm8_ce20.pt) and the CenterNet one (where_centernet.sh) on
# the same held-out rows and V*, scoring only. Per window rule: GT centre inside, GT box covered,
# median area, tokens and resolution vs native (crops never upsample, so a window under 640 x 640
# native px only loses tokens). Rules: the pipeline's mass window, the same grown to the native
# floor, a fixed 640 px native square at the top cell (scores the top cell alone); CenterNet also
# mass on the softmax of its heatmap logits, the square at cell + offset, 1.5 / 2 / 3 x its
# regressed box (at least the native floor), and the regressed box's IoU / log-size error.
#   SMOKE=1 bash scripts/ablation/where_rescore.sh    2 held-out / V* rows
# Two GPUs, ~1 h.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
WC=$A/heads/where_lm8_centernet.pt
need "${DATA[@]}" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench" "$WC"

WHERE_ARGS=(--model_path "$M2" --train_json "${DATA[@]}" --max_per_json 20000 40000 60000
            --head xattn --d 384 --eval_query question --feat lm:8 --steps 0)
tag=rescore
if [[ "${SMOKE:-0}" == 1 ]]; then
    WHERE_ARGS+=(--max_per_json 16 --heldout 2 --vstar_n 2)
    tag=smoke_rescore
fi

say "score both where-heads ($L/${tag}_old.log, $L/${tag}_cn.log)"
CUDA_VISIBLE_DEVICES=0 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --load "$W2" \
    > "$L/${tag}_old.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --loss centernet --load "$WC" \
    > "$L/${tag}_cn.log" 2>&1 &
wait

ok=1
for h in old cn; do
    grep -qa "V\* window" "$L/${tag}_$h.log" || { say "$h head scoring FAILED, see $L/${tag}_$h.log"; ok=0; }
done
[ "$ok" = 1 ] || exit 1
for h in old cn; do
    say "$h head:"
    grep -aE "\] (held-out|V\*) [0-9]+ \(|(held-out|V\*) (window|regressed|sigmoid)" "$L/${tag}_$h.log" \
        | while IFS= read -r line; do say "  $line"; done
done
say "done"
