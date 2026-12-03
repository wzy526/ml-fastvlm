#!/usr/bin/env bash
# Soft CE on both heads, 2B. Every other setting is the main one.
#   where-head: soft CE on the GT-box cells only (focal 0, dilate 0), one stage of
#     2100 steps at 3e-4 (the step count of where_lm8_ce20.pt's two stages), same
#     three box sets and caps.
#   density head: KL(box target || density) alone, box lambda 0.95, on the new
#     where-head; no answer CE, trust region or hinge.
# Rows, V* (old prompt) / HR-Bench 4K / 8K at LR 640:
#   sce_where_zero  new where-head + zero residual      vs comp_dat_zero
#   sce_qlas        new where-head + new density head   vs comp_qlas
# comp_dat_zero / comp_qlas only get their missing V* (their HR-Bench points are done).
# The old where-head is scored on the same held-out rows and V* as the new one.
#   SMOKE=1 bash scripts/ablation/softce.sh   one step of each training + 8 HR-Bench
#                                             4K questions, /tmp only, ~15 min
# ~5.5 h where-head + ~3 h density head + ~2 h eval.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
need "${DATA[@]}" "$QA" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench"
mkzero "$Z2" "$M2"

SCE_LOSS="--ans_w 0 --box_w 1 --box_lambda 0.95 --tr_w 0 --hinge_w 0"
WHERE_ARGS=(--model_path "$M2" --train_json "${DATA[@]}" --max_per_json 20000 40000 60000
            --head xattn --d 384 --eval_query question --feat lm:8)
WHERE_SCE=(--focal_w 0 --ce_weight 1 --dilate 0 --lr 3e-4 --accum 4)
TASKS3="vstar_bench hrbench4k hrbench8k"

if [[ "${SMOKE:-0}" == 1 ]]; then
    ws=/tmp/abl_smoke_where_sce.pt ds=/tmp/abl_smoke_sce_ldat.pt out=/tmp/abl_smoke_sce
    rm -rf "$ws" "$ds" "$out"
    say "smoke where-head"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${WHERE_SCE[@]}" --max_per_json 16 --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 \
        --save "$ws" > "$L/smoke_where_sce.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$ws" ] || { say "smoke where-head FAILED, see $L/smoke_where_sce.log"; exit 1; }
    say "smoke density head"
    # shellcheck disable=SC2086
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
        --model_path "$M2" --where_head_pt "$ws" --n_win 1 --crop_tok 400 --pe global \
        --ldat_in native --ldat_d 256 --ldat_win dat --src_scale 4 --dat_alpha 0.8 --dat_ratio 0 \
        --image_root "$HOME/sft_data/train_split" --held_from_train 8 --held_eval_n 1 \
        --max_train 32 --accum 4 --eval_every 1000 --steps 1 --train_json "$QA" \
        --cfgs crop,dat,ldat --train_cfg ldat --lr 1e-4 $SCE_LOSS --save "$ds" \
        > "$L/smoke_sce_ldat.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$ds" ] && grep -q "EVAL step 1" "$L/smoke_sce_ldat.log" \
        || { say "smoke density head FAILED, see $L/smoke_sce_ldat.log"; exit 1; }
    say "smoke eval"
    env MODEL_PATH="$M2" WHERE_PT="$ws" LDAT_PT="$ds" CROP_TOK=400 N_WIN=1 GRID=0 TOKS=640 \
        DAT_ALPHA=0.8 DAT_K=0.6 DAT_RATIO=0 WIN_FULL=0 WHERE_LAYER=8 FAST_PREFIX=1 \
        PREFIX_CACHE=0 SAMPLE_FEAT=0 TASKS=hrbench4k LIMIT=8 PORT="$PORT" OUT="$out" \
        bash scripts/eval_ldat_pareto.sh > "$L/smoke_sce_eval.log" 2>&1
    find "$out" -name '*results.json' -print -quit | grep -q . \
        || { say "smoke eval FAILED, see $L/smoke_sce_eval.log"; exit 1; }
    rm -f "$ws" "$ds"
    say "smoke passed"
    exit 0
fi

WS=$A/heads/where_lm8_sce.pt
DS=$A/heads/sce_ldat.pt

if ! grep -qs "\[loaded\] V\*" "$L/where_old_scored.log"; then
    say "score the old where-head on the same held-out rows and V*"
    CUDA_VISIBLE_DEVICES=0 python -u scripts/where_head.py "${WHERE_ARGS[@]}" --load "$W2" --steps 0 \
        > "$L/where_old_scored.log" 2>&1
    grep -qs "\[loaded\] V\*" "$L/where_old_scored.log" \
        || say "old where-head scoring FAILED, see $L/where_old_scored.log (the chain goes on)"
fi

if [ ! -f "$WS" ]; then
    say "train where-head, soft CE only"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py "${WHERE_ARGS[@]}" \
        "${WHERE_SCE[@]}" --steps 2100 --eval_every 700 --save "$WS" \
        --out_boxes "$A/heads/where_lm8_sce.json" > "$L/where_sce.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WS" ] || { say "where-head FAILED, see $L/where_sce.log"; exit 1; }
fi

train_ldat sce_ldat "$(train_base "$M2" "$WS")" "$SCE_LOSS" || exit 1

ev comp_dat_zero LDAT_PT="$Z2" TASKS="$TASKS3"
ev comp_qlas TASKS="$TASKS3"
ev sce_where_zero WHERE_PT="$WS" LDAT_PT="$Z2" TASKS="$TASKS3"
ev sce_qlas WHERE_PT="$WS" LDAT_PT="$DS" TASKS="$TASKS3"

say "where-head, old (ce20 + focal) then new (soft CE):"
for f in "$L/where_old_scored.log" "$L/where_sce.log"; do
    grep -aE "held-out [0-9]+ \(|V\* [0-9]+ \(query" "$f" | tail -n 2 | while IFS= read -r line; do say "  $line"; done
done
say "density head, last held-out eval:"
grep -a "EVAL step" "$L/train_sce_ldat.log" | tail -n 1 | while IFS= read -r line; do say "  $line"; done
python - "$A" comp_dat_zero comp_qlas sce_where_zero sce_qlas <<'PY' | while IFS= read -r line; do say "$line"; done
import glob, json, os, sys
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
                if k.endswith(",none") and isinstance(v, (int, float)):
                    print(f"SCORE {row} {key} {k[:-5]} {v * 100 if v <= 1 else v:.2f}")
PY
say "done"
