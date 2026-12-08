#!/usr/bin/env bash
# Region oracle, stage 2: how much of the GT-box crop's gain survives realistic box errors?
# Same 400 SA-1B held-out questions, model and where-head as oracle_region.sh (stage 1). Box errors are
# drawn once per question and shared by every config, so the per-question comparisons stay paired.
#   crop gb2 gb1u gb2u              stage-1 references (window / GT crop with floor / GT crop upsampled)
#   gb1un0.5 gb1un1 gb1un2          GT size, GT centre + N(0, 0.5 / 1 / 2) LR cells: centre-error curve
#   gb2un1 gb2un2                   the same for 2 x the box
#   gb1up gb2up gb3up gb2p          centre = the where-head's top cell (its real error), GT size
#   gb1ups0.4 gb2ups0.4 gb3ups0.4   top cell + size x exp(N(0, 0.4)) (the measured x1.3 size error)
# The log also prints the where-head's real centre error (top cell in box, distance in LR cells), to
# place the synthetic curve.
#   SMOKE=1 bash scripts/ablation/oracle_noise.sh    8 held-out rows
# 8 GPUs, ~30 min.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$QA" "$HOME/sft_data/train_split"

CFGS=crop,gb2,gb1u,gb2u,gb1un0.5,gb1un1,gb1un2,gb2un1,gb2un2,gb1up,gb2up,gb3up,gb2p,gb1ups0.4,gb2ups0.4,gb3ups0.4
SPLIT=(--held_from_train 2000 --held_eval_n 400 --max_train 60000)
log=$L/oracle_noise.log
if [[ "${SMOKE:-0}" == 1 ]]; then
    SPLIT=(--held_from_train 16 --held_eval_n 8 --max_train 32)
    log=$L/smoke_oracle_noise.log
fi

say "region oracle + box noise ($log)"
torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
    --model_path "$M2" --where_head_pt "$W2" --n_win 1 --crop_tok 400 --pe global \
    --dat_alpha 0.8 --dat_ratio 0 --train_json "$QA" --image_root "$HOME/sft_data/train_split" \
    "${SPLIT[@]}" --steps 0 --cfgs "$CFGS" --train_cfg crop > "$log" 2>&1
grep -q "EVAL step 0" "$log" || { say "region oracle + box noise FAILED, see $log"; exit 1; }
grep -aE "\[oft\] (where-head top cell|inbox per cfg|qtype|EVAL step 0)" "$log" | while IFS= read -r line; do say "  $line"; done
say "done"
