#!/usr/bin/env bash
# No density head: the window is the CenterNet boxes, resized uniformly to the tokens.
# DAT_ALPHA=0 makes the sampling density uniform (the trained density head still runs but has
# no effect), so the window tokens are a plain resize of the crop. Same window as cn_hd_union25
# (where_lm8_smcn_hd.pt, union of the boxes at <= 4 peaks, tau 0.25); 2 x 2 with the rows of
# sa1b_hd.sh / hd_recall.sh:
#                     density head        plain resize
#   640 native floor  cn_hd_union25       cn_hd_box_nat   (resize down to <= 400 tokens)
#   no floor, 20x20   cn_hd_union25_g20   cn_hd_box_g20   (every window resized to 20 x 20)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WH=$A/heads/where_lm8_smcn_hd.pt
need "$WH"
python scripts/ablation/vstar_from_local.py
BASE="BOX_PT=$WH BOX_C=1 BOX_DENSITY=1 BOX_UNION_K=4 BOX_UNION_TAU=0.25 DAT_ALPHA=0"
declare -A OVR=(
    [cn_hd_box_g20]="$BASE NAT_FLOOR=0 GRID=20"
    [cn_hd_box_nat]="$BASE NAT_FLOOR=1"
)
for row in cn_hd_box_g20 cn_hd_box_nat; do
    # shellcheck disable=SC2086
    ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" ${OVR[$row]}
done
python - "$A" comp_qlas cn_union25 cn_hd_union25 cn_hd_union25_g20 cn_hd_box_nat cn_hd_box_g20 <<'PY' \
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
