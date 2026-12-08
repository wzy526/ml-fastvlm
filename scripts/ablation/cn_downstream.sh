#!/usr/bin/env bash
# Region stage 3: CenterNet window vs the current window rule, downstream (V*, HR-Bench 4K / 8K,
# LR 640 + one 400-token window, 2B main setting). Eval only, no training.
#   comp_qlas      the current rule: 4-cell square, pad 2 / >= 20 HD cells, adaptive 0.6 mass
#   cn_nat         the same + native floor (window >= 400 native tokens, token grid follows it)
#   cn_box2/3      softmax CenterNet head (where_lm8_smcn.pt): 2 / 3 x its regressed box at its top
#                  cell (centre = cell + offset), native floor; density = the main where-head
#   cn_box2_dens   cn_box2 with the CenterNet head's softmax as the density too (one head for
#                  everything; the density head was trained on the main where-head's maps)
# CenterNet "ties" if cn_box* is within ~1-2 points of cn_nat, the fair baseline.
#   SMOKE=1 bash scripts/ablation/cn_downstream.sh    8 V* questions per row, /tmp only
#   EVAL_NPROC=4 bash scripts/ablation/cn_downstream.sh    4 GPUs per run (when only 4 are idle)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# V* comes from ~/data/vstar_bench (the training copy), not the Hub.
python scripts/ablation/vstar_from_local.py
WC=$A/heads/where_lm8_smcn.pt
need "$WC"
TASKS3="vstar_bench hrbench4k hrbench8k"
ROWS=(comp_qlas cn_nat cn_box2 cn_box3 cn_box2_dens)
declare -A OVR=(
    [comp_qlas]=""
    [cn_nat]="NAT_FLOOR=1"
    [cn_box2]="BOX_PT=$WC BOX_C=2 NAT_FLOOR=1"
    [cn_box3]="BOX_PT=$WC BOX_C=3 NAT_FLOOR=1"
    [cn_box2_dens]="BOX_PT=$WC BOX_C=2 NAT_FLOOR=1 BOX_DENSITY=1"
)

if [[ "${SMOKE:-0}" == 1 ]]; then
    for row in "${ROWS[@]}"; do
        out=/tmp/abl_smoke_cn/$row
        rm -rf "$out"
        say "smoke $row"
        # shellcheck disable=SC2086
        env MODEL_PATH="$M2" WHERE_PT="$W2" LDAT_PT="$H2" CROP_TOK=400 N_WIN=1 GRID=0 TOKS=640 \
            DAT_ALPHA=0.8 DAT_K=0.6 DAT_RATIO=0 WIN_FULL=0 WHERE_LAYER=8 FAST_PREFIX=1 PREFIX_CACHE=0 \
            SAMPLE_FEAT=0 TASKS=vstar_bench LIMIT=8 PORT="$PORT" NPROC="$EVAL_NPROC" ${OVR[$row]} OUT="$out" \
            bash scripts/eval_ldat_pareto.sh > "$L/smoke_cn_$row.log" 2>&1
        PORT=$((PORT + 10))
        [ -n "$(find "$out" -name '*results.json' -print -quit 2>/dev/null)" ] \
            || { say "smoke $row FAILED, see $L/smoke_cn_$row.log"; exit 1; }
        grep -a "\[ldat\] windows" "$L/smoke_cn_$row.log" | head -n 1 | while IFS= read -r line; do say "  $line"; done
    done
    rm -rf /tmp/abl_smoke_cn
    say "smoke passed"
    exit 0
fi

for row in "${ROWS[@]}"; do
    # shellcheck disable=SC2086
    ev "$row" TASKS="$TASKS3" ${OVR[$row]}
done

python - "$A" "${ROWS[@]}" <<'PY' | while IFS= read -r line; do say "$line"; done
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
                if k.endswith(",none") and isinstance(v, (int, float)):
                    print(f"SCORE {row} {key} {k[:-5]} {v * 100 if v <= 1 else v:.2f}")
PY
say "done"
