#!/usr/bin/env bash
# Localisation error of both where-heads on the 400 SA-1B held-out questions of the region
# stages (same split as oracle_region.sh / oracle_noise.sh), split by GT box size.
#   where-head (where_lm8_ce20.pt): top cell centre in the GT box, top cell overlapping it, distance
#   CenterNet (where_lm8_smcn.pt): centre = top cell + offset, in box / distance / regressed-box IoU;
#     cn_union25's peaks (tau 0.25, k 4) and window (union of 2 x the boxes, native floor): any
#     peak in the box, window holds the GT centre / covers the whole GT box
# Eval only (steps 0, cfg crop).
#   SMOKE=1 bash scripts/ablation/centre_error.sh    8 held-out rows
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WC=$A/heads/where_lm8_smcn.pt
need "$QA" "$HOME/sft_data/train_split" "$WC"

SPLIT=(--held_from_train 2000 --held_eval_n 400 --max_train 60000)
log=$L/centre_error.log
if [[ "${SMOKE:-0}" == 1 ]]; then
    SPLIT=(--held_from_train 16 --held_eval_n 8 --max_train 32)
    log=$L/smoke_centre_error.log
fi

say "centre error, where-head vs CenterNet ($log)"
torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
    --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$WC" --n_win 1 --crop_tok 400 --pe global \
    --dat_alpha 0.8 --dat_ratio 0 --train_json "$QA" --image_root "$HOME/sft_data/train_split" \
    "${SPLIT[@]}" --steps 0 --cfgs crop --train_cfg crop > "$log" 2>&1
grep -q "\[oft\] centre error all" "$log" || { say "centre error FAILED, see $log"; exit 1; }
grep -aE "\[oft\] (where-head top cell|centre error)" "$log" | while IFS= read -r line; do say "  $line"; done
say "done"
