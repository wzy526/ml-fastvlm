#!/usr/bin/env bash
# Region stage 3b: CenterNet window = union of the regressed boxes at several heatmap peaks.
# cn_box2_dens (one softmax CenterNet head for window and density) tied the current rule on V*
# and HR4K but lost 2.75 on HR8K cross-region questions: one box covers one object. Here the
# window is the union of 2 x the boxes at up to 4 peaks (>= 2 cells apart, softmax >= tau x the
# top peak), native floor; everything else as cn_box2_dens.
#   cn_union50 / cn_union25   tau 0.5 / 0.25
# The summary also prints comp_qlas and cn_box2_dens (cn_downstream.sh) for comparison.
#   SMOKE=1 bash scripts/ablation/cn_union.sh    8 V* questions per row, /tmp only
#   EVAL_NPROC=4 bash scripts/ablation/cn_union.sh    4 GPUs per run
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
python scripts/ablation/vstar_from_local.py
WC=$A/heads/where_lm8_smcn.pt
need "$WC"
TASKS3="vstar_bench hrbench4k hrbench8k"
ROWS=(cn_union50 cn_union25)
BASE="BOX_PT=$WC BOX_C=2 NAT_FLOOR=1 BOX_DENSITY=1 BOX_UNION_K=4"
declare -A OVR=(
    [cn_union50]="$BASE BOX_UNION_TAU=0.5"
    [cn_union25]="$BASE BOX_UNION_TAU=0.25"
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
    grep -a "union peaks per sample" "$L/$row.log" | tail -n 3 | while IFS= read -r line; do say "  $row $line"; done
done

python - "$A" comp_qlas cn_box2_dens "${ROWS[@]}" <<'PY' | while IFS= read -r line; do say "$line"; done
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
