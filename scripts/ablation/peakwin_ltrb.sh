#!/usr/bin/env bash
# peakwin with each side learned on its own (--loss peakltrb, q 0.9). The window read at the top
# peak can sit off that peak, so targets lying to one side do not double its area. Same decoding
# as the other CenterNet heads, so inference is unchanged: one window, no 2 x, no union, no floor.
#   where_lm8_peakltrb_hd.pt -> margin.sh -> cn_pl (V*, HR-Bench 4K / 8K)
#   SMOKE=1 bash scripts/ablation/peakwin_ltrb.sh    one training step, margin on 16 rows
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json" "$X/data/sa1b_hd_qa.json")
INIT=$A/heads/where_lm8_smcn_hd.pt
need "${DATA[@]}" "$INIT" "$X/data/sa1b_hd_qa_eval.json" "$HOME/data/vstar_bench"
LOSS=(--loss peakltrb --win_q 0.9 --kappa 0.1667 --sigma_min 0.5 --size_w 1 --off_w 1 --lr 3e-4 --accum 4
      --size_scale 1 --load "$INIT")

if [[ "${SMOKE:-0}" == 1 ]]; then
    S=/tmp/abl_smoke_pl
    rm -rf "$S" && mkdir -p "$S"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 16 --head xattn --d 384 --eval_query question \
        --feat lm:8 "${LOSS[@]}" --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 --save "$S/h.pt" \
        > "$L/smoke_pl_where.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$S/h.pt" ] || { say "smoke peakltrb FAILED, see $L/smoke_pl_where.log"; exit 1; }
    cp "$S/h.pt" "$A/heads/where_lm8_smoke_pl.pt"
    HEAD=smoke_pl SMOKE=1 SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1
    rm -f "$A/heads/where_lm8_smoke_pl.pt"
    rm -rf "$S"
    say "smoke passed"
    exit 0
fi

WP=$A/heads/where_lm8_peakltrb_hd.pt
if [ ! -f "$WP" ]; then
    say "train the four-side peak window from smcn_hd"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" --max_per_json 20000 40000 60000 20000 --head xattn --d 384 \
        --eval_query question --feat lm:8 "${LOSS[@]}" --steps 2100 --eval_every 700 --save "$WP" \
        > "$L/where_peakltrb_hd.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WP" ] || { say "peakltrb FAILED, see $L/where_peakltrb_hd.log"; exit 1; }
fi

HEAD=peakltrb_hd SKIP_LOCK=1 bash scripts/ablation/margin.sh || exit 1

python scripts/ablation/vstar_from_local.py
ev cn_pl TASKS="vstar_bench hrbench4k hrbench8k" BOX_PT="$WP" BOX_C=1 BOX_DENSITY=1 NAT_FLOOR=0
python - "$A" comp_qlas cn_hd_union25 cn_pw cn_pl <<'PY' | while IFS= read -r line; do say "$line"; done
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
