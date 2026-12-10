#!/usr/bin/env bash
# The window learned end to end from the boxes, no inference rule: the head's box channels learn,
# at its own top cell, the smallest window centred there that holds every target of the question
# (90% quantile of its size). Inference reads that window at the top peak and crops it: no 2 x,
# no union of peaks, no 640 floor.
# 1. head        where_lm8_smcn_hd.pt's heatmap and data, box channels retrained (--loss peakwin)
#                -> $A/heads/where_lm8_peakwin_hd.pt
# 2. margin      margin.sh on it: "k 1 pred centre, pred size: c1" is the learned window
# 3. downstream  one window at the top peak, BOX_C=1, the head's softmax as the density:
#   cn_pw          no floor, the window's own native tokens (<= 400, fewer when it is small)
#   cn_pw_g20      no floor, every window 20 x 20
#   cn_pw_nat      with the 640 floor, for reference
#   SMOKE=1 bash scripts/ablation/peakwin_hd.sh    one training step, margin on 16 rows
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json" "$X/data/sa1b_hd_qa.json")
INIT=$A/heads/where_lm8_smcn_hd.pt
need "${DATA[@]}" "$INIT" "$X/data/sa1b_hd_qa_eval.json" "$HOME/data/vstar_bench"
LOSS=(--loss peakwin --win_q 0.9 --kappa 0.1667 --sigma_min 0.5 --size_w 1 --off_w 1 --lr 3e-4 --accum 4
      --size_scale 1 --load "$INIT")

if [[ "${SMOKE:-0}" == 1 ]]; then
    S=/tmp/abl_smoke_pw
    rm -rf "$S" && mkdir -p "$S"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 16 --head xattn --d 384 --eval_query question \
        --feat lm:8 "${LOSS[@]}" --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 --save "$S/h.pt" \
        > "$L/smoke_pw_where.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$S/h.pt" ] || { say "smoke peakwin FAILED, see $L/smoke_pw_where.log"; exit 1; }
    cp "$S/h.pt" "$A/heads/where_lm8_smoke_pw.pt"
    HEAD=smoke_pw SMOKE=1 SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1
    rm -f "$A/heads/where_lm8_smoke_pw.pt"
    rm -rf "$S"
    say "smoke passed"
    exit 0
fi

# 1. head
WP=$A/heads/where_lm8_peakwin_hd.pt
if [ ! -f "$WP" ]; then
    say "train the peak-window head from smcn_hd"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 20000 40000 60000 20000 --head xattn --d 384 \
        --eval_query question --feat lm:8 "${LOSS[@]}" --steps 2100 --eval_every 700 --save "$WP" \
        > "$L/where_peakwin_hd.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WP" ] || { say "peak-window head FAILED, see $L/where_peakwin_hd.log"; exit 1; }
fi
awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$L/where_peakwin_hd.log" \
    | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done

# 2. margin diagnostic
HEAD=peakwin_hd SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1

# 3. downstream
python scripts/ablation/vstar_from_local.py
BASE="BOX_PT=$WP BOX_C=1 BOX_DENSITY=1"
declare -A OVR=(
    [cn_pw]="$BASE NAT_FLOOR=0"
    [cn_pw_g20]="$BASE NAT_FLOOR=0 GRID=20"
    [cn_pw_nat]="$BASE NAT_FLOOR=1"
)
for row in cn_pw cn_pw_g20 cn_pw_nat; do
    # shellcheck disable=SC2086
    ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" ${OVR[$row]}
done
python - "$A" comp_qlas cn_hd_union25 cn_hd_union25_g20 cn_pw cn_pw_g20 cn_pw_nat <<'PY' \
    | while IFS= read -r line; do say "$line"; done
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
