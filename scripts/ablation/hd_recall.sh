#!/usr/bin/env bash
# Two follow-ups on sa1b_hd.sh's CenterNet head (where_lm8_smcn_hd.pt).
# 1. recall   per-box recall after NMS on the sa1b_hd eval json, old and new CenterNet head: every
#             peak its own window (2 x its object box, no union), a target counts when one window
#             holds it whole; k 1..16 peaks, tau 0 / 0.25 / 0.1 / 0.05, without / with the 640 floor
# 2. g20      cn_hd_union25 without the native floor, every window resampled to a fixed 20 x 20
#             tokens (GRID=20): small windows upsample instead of growing to 640 native px
#   SMOKE=1 bash scripts/ablation/hd_recall.sh    recall on 16 eval rows only
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
QE=$X/data/sa1b_hd_qa_eval.json
WH=$A/heads/where_lm8_smcn_hd.pt
need "$QE" "$WH" "$A/heads/where_lm8_smcn.pt"

n=$(python -c "import json; print(len(json.load(open('$QE'))))")
held=$((n * 9 / 10))
[[ "${SMOKE:-0}" == 1 ]] && held=16
for head in smcn smcn_hd; do
    log=$L/hd_recall_$head.log
    [[ "${SMOKE:-0}" == 1 ]] && log=$L/smoke_hd_recall_$head.log
    if ! grep -q "\[oft\] recall all" "$log" 2>/dev/null; then
        say "recall: $head"
        torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
            --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$A/heads/where_lm8_$head.pt" --n_win 1 \
            --crop_tok 400 --pe global --dat_alpha 0.8 --dat_ratio 0 --train_json "$QE" \
            --image_root "$HOME/sft_data/train_split" --max_train 1 --held_from_train "$held" \
            --steps 0 --cfgs crop --train_cfg crop > "$log" 2>&1
        PORT=$((PORT + 10))
    fi
    grep -q "\[oft\] recall all" "$log" || { say "recall $head FAILED, see $log"; exit 1; }
    grep -aE "\[oft\] recall" "$log" | while IFS= read -r line; do say "  $head $line"; done
done
[[ "${SMOKE:-0}" == 1 ]] && { say "smoke passed"; exit 0; }

python scripts/ablation/vstar_from_local.py
row=cn_hd_union25_g20
ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" BOX_PT="$WH" BOX_C=1 NAT_FLOOR=0 GRID=20 BOX_DENSITY=1 \
    BOX_UNION_K=4 BOX_UNION_TAU=0.25
python - "$A" comp_qlas cn_union25 cn_hd_union25 "$row" <<'PY' | while IFS= read -r line; do say "$line"; done
import glob, json, sys
root = sys.argv[1]
for row in sys.argv[2:]:
    for task in ("vstar_bench", "hrbench4k", "hrbench8k"):
        f = next(iter(glob.glob(f"{root}/{row}/{task}_lr640/**/*_results.json", recursive=True)), None)
        if not f:
            print(f"SCORE {row} {task} missing")
            continue
        for key, m in json.load(open(f)).get("results", {}).items():
            if not isinstance(m, dict):
                continue
            for k, v in sorted(m.items()):
                if k.endswith(",none") and isinstance(v, (int, float)) and "stderr" not in k:
                    print(f"SCORE {row} {key} {k[:-5]} {v * 100 if v <= 1 else v:.2f}")
PY
say "done"
