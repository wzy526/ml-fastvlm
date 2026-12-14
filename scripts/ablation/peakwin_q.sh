#!/usr/bin/env bash
# peakwin_hd.sh's learned window came out large (38% of the image on average, q 0.9), costing
# 4K / 8K resolution. The size quantile q is the only knob: retrain at lower q, same everything
# else, and score the rule-free row (one window at the top peak, no floor).
#   q 0.7 -> where_lm8_peakwin_q07_hd.pt, row cn_pw_q07
#   q 0.5 -> where_lm8_peakwin_q05_hd.pt, row cn_pw_q05
# Each head also gets margin.sh (the c1 lines: coverage and area of the learned window).
#   QS="0.5" bash scripts/ablation/peakwin_q.sh    one q only
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json" "$X/data/sa1b_hd_qa.json")
INIT=$A/heads/where_lm8_smcn_hd.pt
need "${DATA[@]}" "$INIT" "$X/data/sa1b_hd_qa_eval.json" "$HOME/data/vstar_bench"
QS=${QS:-"0.7 0.5"}

python scripts/ablation/vstar_from_local.py
ROWS=()
for q in $QS; do
    tag=q$(echo "$q" | tr -d .)
    WP=$A/heads/where_lm8_peakwin_${tag}_hd.pt
    if [ ! -f "$WP" ]; then
        say "train the peak-window head, q $q"
        torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
            --train_json "${DATA[@]}" --max_per_json 20000 40000 60000 20000 --head xattn --d 384 \
            --eval_query question --feat lm:8 --loss peakwin --win_q "$q" --kappa 0.1667 --sigma_min 0.5 \
            --size_w 1 --off_w 1 --lr 3e-4 --accum 4 --size_scale 1 --load "$INIT" \
            --steps 2100 --eval_every 700 --save "$WP" > "$L/where_peakwin_${tag}_hd.log" 2>&1
        PORT=$((PORT + 10))
        [ -f "$WP" ] || { say "peak-window head q $q FAILED, see $L/where_peakwin_${tag}_hd.log"; exit 1; }
    fi
    HEAD=peakwin_${tag}_hd SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1
    row=cn_pw_$tag
    ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" BOX_PT="$WP" BOX_C=1 BOX_DENSITY=1 NAT_FLOOR=0
    ROWS+=("$row")
done

python - "$A" comp_qlas cn_hd_union25 cn_pw "${ROWS[@]}" <<'PY' | while IFS= read -r line; do say "$line"; done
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
