#!/usr/bin/env bash
# Is the 640 floor covering for a small predicted box, or for an off centre?
# A CenterNet head ($A/heads/where_lm8_$HEAD.pt, default smcn_hd) on the sa1b_hd eval rows
# (the same 90% split as hd_recall.sh). No answer loss. Prints, for c = 2 / 3 / 4 / 6 and
# k = 1 / 4 / 8 / 16 peaks:
#   pred centre, pred size     the real boxes, without and with the 640 floor
#   pred centre, gt size       size oracle: each peak takes the nearest target's true size
#   gt centre, pred size       centre oracle: one box per target, size read at its centre cell
# and the predicted/GT size ratio (1 = the object box; the window is c times it).
#   SMOKE=1 bash scripts/ablation/margin.sh    16 eval rows
#   HEAD=fcos_hd bash scripts/ablation/margin.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
HEAD=${HEAD:-smcn_hd}
QE=$X/data/sa1b_hd_qa_eval.json
WH=$A/heads/where_lm8_$HEAD.pt
need "$QE" "$WH"

n=$(python -c "import json; print(len(json.load(open('$QE'))))")
held=$((n * 9 / 10))
log=$L/margin_$HEAD.log
[[ "${SMOKE:-0}" == 1 ]] && { held=16; log=$L/smoke_margin_$HEAD.log; }
if ! grep -q "\[oft\] margin all" "$log" 2>/dev/null; then
    say "margin: $HEAD ($held rows)"
    torchrun --nproc_per_node "${NPROC:-8}" --master_port "$PORT" scripts/offset_feat_train.py \
        --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$WH" --n_win 1 \
        --crop_tok 400 --pe global --dat_alpha 0.8 --dat_ratio 0 --train_json "$QE" \
        --image_root "$HOME/sft_data/train_split" --max_train 1 --held_from_train "$held" \
        --steps 0 --cfgs crop --train_cfg crop --cerr_only > "$log" 2>&1
    PORT=$((PORT + 10))
fi
grep -q "\[oft\] margin all" "$log" || { say "margin $HEAD FAILED, see $log"; exit 1; }
grep -aE "\[oft\] (margin|centre error|recall) all" "$log" | while IFS= read -r line; do say "  $HEAD $line"; done
say "done"
