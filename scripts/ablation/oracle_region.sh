#!/usr/bin/env bash
# Region oracle, stage 1: which second-image region is best when the region is known (GT box)?
# Answer loss on the 400 SA-1B held-out questions of the density-head runs (same split), 400 tokens,
# one window's grid for every config, no training. 2B main where-head, analytic DAT alpha 0.8 ratio 0.
#   crop    the pipeline's window (where-head), uniform            baseline
#   dat     the same window, where-head density warp               the current DAT
#   ob0a1   the same window, all samples in the GT box             earlier best oracle
#   gb2     2 x the GT box at the grid's aspect, grown to the grid's native pixels: a GT-centred window
#   gb1u / gb2u / gb3u   1 / 2 / 3 x the GT box, not grown (upsampled): centre + extent, no floor
#   gw0.2 / gw0.5 / gw0.8   no window: the whole image warped toward the GT box (alpha)
#   gp0.5 / gp0.8           no window: the whole image warped by the where-head density (no oracle)
# Per config: mean answer loss, inbox, crop vs it per question (sign test), and per question type
# (color: one small object; relpos: the box is the pair's union).
#   SMOKE=1 bash scripts/ablation/oracle_region.sh    2 held-out rows
# 8 GPUs, ~20 min.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$QA" "$HOME/sft_data/train_split"

CFGS=crop,dat,ob0a1,gb2,gb1u,gb2u,gb3u,gw0.2,gw0.5,gw0.8,gp0.5,gp0.8
SPLIT=(--held_from_train 2000 --held_eval_n 400 --max_train 60000)
log=$L/oracle_region.log
if [[ "${SMOKE:-0}" == 1 ]]; then
    SPLIT=(--held_from_train 16 --held_eval_n 8 --max_train 32)
    log=$L/smoke_oracle_region.log
fi

say "region oracle ($log)"
torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
    --model_path "$M2" --where_head_pt "$W2" --n_win 1 --crop_tok 400 --pe global \
    --dat_alpha 0.8 --dat_ratio 0 --train_json "$QA" --image_root "$HOME/sft_data/train_split" \
    "${SPLIT[@]}" --steps 0 --cfgs "$CFGS" --train_cfg crop > "$log" 2>&1
grep -q "EVAL step 0" "$log" || { say "region oracle FAILED, see $log"; exit 1; }
grep -aE "\[oft\] (inbox per cfg|qtype|EVAL step 0)" "$log" | while IFS= read -r line; do say "  $line"; done
say "done"
