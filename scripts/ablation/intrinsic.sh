#!/usr/bin/env bash
# Is the LM's own location signal good enough without a trained head? On the 2B main model, one
# LR forward per question with the where-prompt (question + "Zoomed-in view of the relevant
# region:"), untrained maps over the LR cells next to the trained heads:
#   attn<i>_last   layer i's attention from the prompt's last token to the image tokens
#   attn<i>_text   the same from every text token after the image
#   sim<i>         cosine of the mean text hidden state with each cell's (input of layer i)
#   centre         the image centre (prior baseline)
#   where_head     trained where-head (where_lm8_ce20.pt)
#   centernet      trained CenterNet head (where_lm8_smcn_hd.pt)
# Scored per map: top cell in a GT box, within 1 cell, distance (cells), targets found by 4 peaks,
# mass on GT cells. Two sets: the sa1b_hd eval json (multi-target) and VisCoT held-out (one target).
#   SMOKE=1 bash scripts/ablation/intrinsic.sh    16 rows of each
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WC=$A/heads/where_lm8_smcn_hd.pt
SETS=(sa1b_hd:"$X/data/sa1b_hd_qa_eval.json" viscot:"$OSS_DATA/extra_0916/viscot_bbox.heldout.json")
need "$WC" "$X/data/sa1b_hd_qa_eval.json" "$OSS_DATA/extra_0916/viscot_bbox.heldout.json"

for s in "${SETS[@]}"; do
    name=${s%%:*}
    json=${s#*:}
    n=$(python -c "import json; print(len(json.load(open('$json'))))")
    held=$((n * 9 / 10))
    [[ $name == viscot ]] && held=$((n * 8 / 10))
    [ "$held" -gt 3000 ] && held=3000
    log=$L/intrinsic_$name.log
    [[ "${SMOKE:-0}" == 1 ]] && { held=16; log=$L/smoke_intrinsic_$name.log; }
    if ! grep -q "\[oft\] intrinsic all" "$log" 2>/dev/null; then
        say "intrinsic: $name ($held rows)"
        torchrun --nproc_per_node "$EVAL_NPROC" --master_port "$PORT" scripts/offset_feat_train.py \
            --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$WC" --n_win 1 \
            --crop_tok 400 --pe global --dat_alpha 0.8 --dat_ratio 0 --train_json "$json" \
            --image_root "$HOME/sft_data/train_split" --max_train 1 --held_from_train "$held" \
            --steps 0 --cfgs crop --train_cfg crop --cerr_only --intrinsic > "$log" 2>&1
        PORT=$((PORT + 10))
    fi
    grep -q "\[oft\] intrinsic all" "$log" || { say "intrinsic $name FAILED, see $log"; exit 1; }
    grep -a "\[oft\] intrinsic all" "$log" | while IFS= read -r line; do say "  $name $line"; done
done
say "done"
