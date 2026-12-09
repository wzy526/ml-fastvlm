#!/usr/bin/env bash
# SA-1B high-res multi-target data -> softmax CenterNet retrained on it -> localisation and downstream.
# The old SA-1B QA gave a two-object question one union box, so the head never learned "two things
# here". Here every row lists one box per target (<= 10) and adds multi-target questions:
#   color 1 target, relpos 2, pick 3-4 ("Which one is red: the a, the b, or the c?"),
#   count 2-10 ("How many bottles ...", every instance a target)
# 1. data      build_sa1b_small_qa.py --tasks color,relpos,count,pick on N_IMAGES SA-1B images
#              (Grounding DINO + SA-1B masks), 8 shards; 1000 images split off as the eval json
# 2. head      where_sm_centernet.sh's recipe (same loss / steps / lr), its three jsons + this one
#              (<= 20000 rows, as many as VisCoT)
#              -> $A/heads/where_lm8_smcn_hd.pt; its size output is 2 x the box, i.e. the window
# 3. centre    old and new CenterNet head on 90% of the eval json's rows, per target, by target count
# 4. downstream cn_union25 with the new head (V*, HR-Bench 4K / 8K), next to comp_qlas / cn_union25
#   SMOKE=1 bash scripts/ablation/sa1b_hd.sh    100 images, one training step, /tmp only
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CAP=${CAP:-$OSS_DATA/sft_data/llava_sa1b_caption_pretrain.json}
# The head sees 2100 x 4 x 8 = 67k samples over all four jsons; 30k images give ~1-2 x 10^4 rows,
# more than its share.
N_IMAGES=${N_IMAGES:-30000}
WC=$A/heads/where_lm8_smcn.pt
DATA=("$OSS_DATA/extra_0916/viscot_bbox.train.json" "$OSS_DATA/extra_1018/refcoco_bbox.json"
      "$OSS_DATA/extra_1018/coco_small_bbox.json")
need "$CAP" "$WC" "${DATA[@]}" "$HOME/sft_data/train_split" "$HOME/data/vstar_bench"
SM=(--loss sm_centernet --kappa 0.1667 --sigma_min 0.5 --size_w 0.1 --off_w 1 --lr 3e-4 --accum 4)
# The new head regresses 2 x the box, so its output is the window (BOX_C=1 downstream); on the
# L1 of log size this is only a constant shift of the target.
SIZE=(--size_scale 2)
TASKS_HD=color,relpos,count,pick
# Grounding DINO from the local cache when it is there, else one download through the mirror.
GD_OFFLINE=1
[ -d "$HOME/.cache/huggingface/hub/models--IDEA-Research--grounding-dino-base" ] || GD_OFFLINE=0

if [[ "${SMOKE:-0}" == 1 ]]; then
    S=/tmp/abl_smoke_hd
    rm -rf "$S"
    say "smoke: data on 100 images"
    HF_HUB_OFFLINE=$GD_OFFLINE CUDA_VISIBLE_DEVICES=0 python scripts/build_sa1b_small_qa.py --caption_json "$CAP" \
        --n_images 100 --tasks "$TASKS_HD" --out_dir "$S" > "$L/smoke_hd_data.log" 2>&1
    python scripts/build_sa1b_small_qa.py --merge --out_dir "$S" --out "$S/qa.json" \
        --eval_out "$S/qa_eval.json" --eval_images 10 >> "$L/smoke_hd_data.log" 2>&1
    [ -s "$S/qa.json" ] || { say "smoke data FAILED, see $L/smoke_hd_data.log"; exit 1; }
    tail -n 2 "$L/smoke_hd_data.log" | while IFS= read -r line; do say "  $line"; done
    say "smoke: CenterNet one step on it"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" "$S/qa.json" --max_per_json 16 --head xattn --d 384 --eval_query question \
        --feat lm:8 "${SM[@]}" "${SIZE[@]}" --heldout 2 --vstar_n 2 --steps 1 --eval_every 1 --save "$S/h.pt" \
        > "$L/smoke_hd_where.log" 2>&1
    PORT=$((PORT + 10))
    [ -s "$S/h.pt" ] || { say "smoke CenterNet FAILED, see $L/smoke_hd_where.log"; exit 1; }
    grep -a "qa.json" "$L/smoke_hd_where.log" | head -n 1 | while IFS= read -r line; do say "  $line"; done
    say "smoke: centre error on the eval json"
    n=$(python -c "import json; print(len(json.load(open('$S/qa_eval.json'))))")
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
        --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$S/h.pt" --n_win 1 --crop_tok 400 --pe global \
        --dat_alpha 0.8 --dat_ratio 0 --train_json "$S/qa_eval.json" --image_root "$HOME/sft_data/train_split" \
        --max_train 1 --held_from_train $((n * 9 / 10)) --steps 0 --cfgs crop --train_cfg crop \
        > "$L/smoke_hd_centre.log" 2>&1
    grep -q "\[oft\] centre error all" "$L/smoke_hd_centre.log" \
        || { say "smoke centre error FAILED, see $L/smoke_hd_centre.log"; exit 1; }
    rm -rf "$S"
    say "smoke passed"
    exit 0
fi

# 1. data
QH=$X/data/sa1b_hd_qa.json
QE=$X/data/sa1b_hd_qa_eval.json
if [ ! -f "$QH" ]; then
    say "data: $N_IMAGES images, tasks $TASKS_HD"
    for i in 0 1 2 3 4 5 6 7; do
        HF_HUB_OFFLINE=$GD_OFFLINE CUDA_VISIBLE_DEVICES=$i python scripts/build_sa1b_small_qa.py \
            --caption_json "$CAP" --n_images "$N_IMAGES" --tasks "$TASKS_HD" --shard $i --shards 8 \
            --out_dir "$X/data/shards_hd" > "$L/hd_data_$i.log" 2>&1 &
    done
    wait
    python scripts/build_sa1b_small_qa.py --merge --out_dir "$X/data/shards_hd" --out "$QH" \
        --eval_out "$QE" --eval_images 1000 > "$L/hd_data_merge.log" 2>&1
    [ -s "$QH" ] || { say "data FAILED, see $L/hd_data_*.log"; exit 1; }
fi
cat "$L/hd_data_merge.log" 2>/dev/null | while IFS= read -r line; do say "  $line"; done

# 2. CenterNet retrained with the multi-target rows
WH=$A/heads/where_lm8_smcn_hd.pt
if [ ! -f "$WH" ]; then
    say "train the softmax CenterNet with sa1b_hd"
    torchrun --nproc_per_node 8 --master_port "$PORT" scripts/where_head.py --model_path "$M2" \
        --train_json "${DATA[@]}" "$QH" --max_per_json 20000 40000 60000 20000 --head xattn --d 384 \
        --eval_query question --feat lm:8 "${SM[@]}" "${SIZE[@]}" --steps 2100 --eval_every 700 --save "$WH" \
        > "$L/where_smcn_hd.log" 2>&1
    PORT=$((PORT + 10))
    [ -f "$WH" ] || { say "CenterNet FAILED, see $L/where_smcn_hd.log"; exit 1; }
fi
awk '/\] held-out [0-9]+ \(/ {buf = ""} {buf = buf $0 "\n"} END {printf "%s", buf}' "$L/where_smcn_hd.log" \
    | grep -aE "held-out|V\* " | while IFS= read -r line; do say "  $line"; done

# 3. old vs new head on the eval json, per target
n=$(python -c "import json; print(len(json.load(open('$QE'))))")
for head in smcn smcn_hd; do
    log=$L/hd_centre_$head.log
    if ! grep -q "\[oft\] centre error all" "$log" 2>/dev/null; then
        torchrun --nproc_per_node 8 --master_port "$PORT" scripts/offset_feat_train.py \
            --model_path "$M2" --where_head_pt "$W2" --box_head_pt "$A/heads/where_lm8_$head.pt" --n_win 1 \
            --crop_tok 400 --pe global --dat_alpha 0.8 --dat_ratio 0 --train_json "$QE" \
            --image_root "$HOME/sft_data/train_split" --max_train 1 --held_from_train $((n * 9 / 10)) \
            --steps 0 --cfgs crop --train_cfg crop > "$log" 2>&1
        PORT=$((PORT + 10))
    fi
    grep -aE "\[oft\] centre error" "$log" | while IFS= read -r line; do say "  $head $line"; done
done

# 4. downstream: cn_union25 with the new head
python scripts/ablation/vstar_from_local.py
row=cn_hd_union25
ev "$row" TASKS="vstar_bench hrbench4k hrbench8k" BOX_PT="$WH" BOX_C=1 NAT_FLOOR=1 BOX_DENSITY=1 \
    BOX_UNION_K=4 BOX_UNION_TAU=0.25
python - "$A" comp_qlas cn_union25 "$row" <<'PY' | while IFS= read -r line; do say "$line"; done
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
