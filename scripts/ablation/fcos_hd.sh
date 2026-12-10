#!/usr/bin/env bash
# FCOS-style box regression: the margin diagnostic (margin.sh) found the predicted size unbiased
# but the box off centre. Size and offset were supervised only at each box's centre cell, so a
# peak one cell away read an untrained offset. Here every cell within 2 cells of a box centre
# regresses that box (offset to the centre + log size); heatmap, data, steps and size_scale 2 as
# sa1b_hd.sh's where_lm8_smcn_hd.pt, so the loss is the only change.
# 1. head        -> $A/heads/where_lm8_fcos_hd.pt
# 2. margin      margin.sh on it (smcn_hd's log is reused)
# 3. downstream  the cn_hd_union25 window with the new head, with the 640 floor and without it
#                (every window 20 x 20):  cn_fcos_union25, cn_fcos_union25_g20
#   SMOKE=1 bash scripts/ablation/fcos_hd.sh    one training step, margin on 16 rows, /tmp only
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json" "$X/data/sa1b_hd_qa.json")
need "${DATA[@]}" "$X/data/sa1b_hd_qa_eval.json" "$HOME/data/vstar_bench"
LOSS=(--loss fcos --reg_radius 2 --kappa 0.1667 --sigma_min 0.5 --size_w 0.1 --off_w 1 --lr 3e-4 --accum 4
      --size_scale 2)

if [[ "${SMOKE:-0}" == 1 ]]; then
    S=/tmp/abl_smoke_fcos
    rm -rf "$S" && mkdir -p "$S"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 16 --head xattn --d 384 --eval_query question \
        --feat lm:8 "${LOSS[@]}" --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 --save "$S/h.pt" \
        > "$L/smoke_fcos_where.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$S/h.pt" ] || { say "smoke fcos FAILED, see $L/smoke_fcos_where.log"; exit 1; }
    cp "$S/h.pt" "$A/heads/where_lm8_smoke_fcos.pt"
    HEAD=smoke_fcos SMOKE=1 SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1
    rm -f "$A/heads/where_lm8_smoke_fcos.pt"
    rm -rf "$S"
    say "smoke passed"
    exit 0
fi

# 1. head
WF=$A/heads/where_lm8_fcos_hd.pt
if [ ! -f "$WF" ]; then
    say "train the FCOS-style head with sa1b_hd"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 20000 40000 60000 20000 --head xattn --d 384 \
        --eval_query question --feat lm:8 "${LOSS[@]}" --steps 2100 --eval_every 700 --save "$WF" \
        > "$L/where_fcos_hd.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WF" ] || { say "FCOS head FAILED, see $L/where_fcos_hd.log"; exit 1; }
fi
awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$L/where_fcos_hd.log" \
    | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done

# 2. margin diagnostic, new head next to smcn_hd
for h in smcn_hd fcos_hd; do
    HEAD=$h SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1
done

# 3. downstream
python scripts/ablation/vstar_from_local.py
BASE="BOX_PT=$WF BOX_C=1 BOX_DENSITY=1 BOX_UNION_K=4 BOX_UNION_TAU=0.25"
declare -A OVR=(
    [cn_fcos_union25]="$BASE NAT_FLOOR=1"
    [cn_fcos_union25_g20]="$BASE NAT_FLOOR=0 GRID=20"
)
for row in cn_fcos_union25 cn_fcos_union25_g20; do
    # shellcheck disable=SC2086
    ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" ${OVR[$row]}
done
python - "$A" comp_qlas cn_hd_union25 cn_hd_union25_g20 cn_fcos_union25 cn_fcos_union25_g20 <<'PY' \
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
