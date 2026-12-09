#!/usr/bin/env bash
# Pareto of the finalized learnable sampler (hinge_noratio, no window head).
#
# LR tokens: 640 1280 2560 6400. The window stays at 400 tokens.
# N_WIN=1 (default) is one aspect-preserving window of CROP_TOK.
# N_WIN>1 keeps each window at GRID x GRID (default 20) and writes a separate OUT.
# One lmms-eval launch per task per budget, 8 GPUs. A finished point
# (a *_results.json under the output dir) is skipped, so the script resumes.
#
#   bash scripts/eval_ldat_pareto.sh
#   LIMIT=8 TASKS=vstar_bench TOKS=640 bash scripts/eval_ldat_pareto.sh
#
# Scores land in $OUT/<task>_lr<N>/.

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
FASTVLM_DIR="$(pwd)"
# shellcheck disable=SC1091
source "${CONDA_SH:-$HOME/miniconda3/bin/activate}" "${CONDA_ENV:-$HOME/.conda/envs/fastvlm}"

E="${E:-$HOME/vldat_experiments/0924_miniE1_2k}"
X="${X:-/data/oss_bucket_0/wangziyi/vldat_experiments/sa1b_ldat}"
LMMS_EVAL_DIR="${LMMS_EVAL_DIR:-$HOME/lmms-eval}"
CROP_TOK="${CROP_TOK:-400}"
N_WIN="${N_WIN:-1}"
GRID="${GRID:-0}"
if [[ "$N_WIN" != 1 && "$GRID" == 0 ]]; then
    GRID=20
fi
if [[ -z "${OUT+x}" ]]; then
    if [[ "$N_WIN" == 1 && "$GRID" == 0 ]]; then
        OUT="$X/pareto_ldat_lr"
    else
        OUT="$X/pareto_ldat_lr_w${N_WIN}g${GRID}"
    fi
fi
MODEL_PATH="${MODEL_PATH:-$E/checkpoint-1000}"
WHERE_PT="${WHERE_PT:-$E/loc/where_lm8_ce20.pt}"
LDAT_PT="${LDAT_PT:-$X/hinge_noratio_ldat.pt}"
DAT_ALPHA="${DAT_ALPHA:-0.8}"
DAT_K="${DAT_K:-0.6}"
DAT_RATIO="${DAT_RATIO:-0}"
WHERE_LAYER="${WHERE_LAYER:-8}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29720}"
LIMIT="${LIMIT:-}"

TASKS="${TASKS:-chartqa docvqa_val textvqa_val vstar_bench hrbench4k hrbench8k refcoco_bbox_rec_val gqa scienceqa_img vizwiz_vqa_val pope mmbench_en_dev seedbench mme}"
TOKS="${TOKS:-640 1280 2560 6400}"

export LMMS_EVAL_PLUGINS=ldat_eval
export LMMS_FASTVLM_PATH="$FASTVLM_DIR"
export PYTHONPATH="${LMMS_EVAL_DIR}:${FASTVLM_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT=1200
export NUMEXPR_MAX_THREADS=64
export NCCL_DEBUG="${NCCL_DEBUG_LEVEL:-WARN}"
export MMBENCH_SKIP_GPT_EVAL=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER:-$(id -un)}_triton_cache}"
mkdir -p "$TRITON_CACHE_DIR" "$OUT"

if [[ ! -d "$LMMS_EVAL_DIR" ]]; then
    echo "[ERROR] LMMS_EVAL_DIR not found: $LMMS_EVAL_DIR" >&2
    exit 1
fi
cd "$LMMS_EVAL_DIR"

echo "[pareto] tasks: $TASKS"
echo "[pareto] lr tokens: $TOKS   window=$CROP_TOK   n_win=$N_WIN grid=$GRID   out=$OUT"
pc_arg=""
if [[ "${PREFIX_CACHE:-0}" == "1" ]]; then
    pc_arg=",prefix_cache=True"
fi
if [[ "${FAST_PREFIX:-0}" == "1" ]]; then
    pc_arg="${pc_arg},fast_prefix=True"
fi
if [[ "${SAMPLE_FEAT:-0}" == "1" ]]; then
    pc_arg="${pc_arg},sample_feat=True"
fi
if [[ "${WIN_FULL:-0}" == "1" ]]; then
    pc_arg="${pc_arg},win_full=True"
fi
if [[ "${EDGE_FIX:-0}" == "1" ]]; then
    pc_arg="${pc_arg},edge_fix=True"
fi
# BOX_PT: CenterNet where-head; the window is BOX_C x its regressed box (BOX_DENSITY=1: its
# softmax is the density too). NAT_FLOOR=1: windows grown to CROP_TOK native tokens.
if [[ -n "${BOX_PT:-}" ]]; then
    pc_arg="${pc_arg},box_head_pt=${BOX_PT},box_c=${BOX_C:-2}"
    if [[ "${BOX_DENSITY:-0}" == "1" ]]; then
        pc_arg="${pc_arg},box_density=True"
    fi
    # BOX_UNION_TAU > 0: union of the boxes at up to BOX_UNION_K peaks >= tau x the top one.
    if [[ -n "${BOX_UNION_TAU:-}" ]]; then
        pc_arg="${pc_arg},box_union_tau=${BOX_UNION_TAU},box_union_k=${BOX_UNION_K:-4}"
    fi
fi
if [[ "${NAT_FLOOR:-0}" == "1" ]]; then
    pc_arg="${pc_arg},nat_floor=True"
fi
echo "[pareto] head=$LDAT_PT  prefix_cache=${PREFIX_CACHE:-0}  fast_prefix=${FAST_PREFIX:-0}  sample_feat=${SAMPLE_FEAT:-0}  edge_fix=${EDGE_FIX:-0}"
echo "[pareto] alpha=$DAT_ALPHA  ratio=$DAT_RATIO  k=$DAT_K  win_full=${WIN_FULL:-0}  where_layer=$WHERE_LAYER  where=$WHERE_PT"
echo "[pareto] box=${BOX_PT:-none}  box_c=${BOX_C:-2}  box_density=${BOX_DENSITY:-0}  nat_floor=${NAT_FLOOR:-0}  union_tau=${BOX_UNION_TAU:-0}"

for tok in $TOKS; do
    for task in $TASKS; do
        out="$OUT/${task}_lr${tok}"
        if [[ -n "$(find "$out" -name '*results.json' -print -quit 2>/dev/null)" ]]; then
            echo "[skip] $task lr=$tok"
            continue
        fi
        mkdir -p "$out"
        extra=()
        if [[ -n "$LIMIT" ]]; then
            extra=(--limit "$LIMIT")
        fi
        echo "------------------------------------------------------------------"
        echo "[$(date '+%F %T')] $task  lr_tok=$tok  window=$CROP_TOK  n_win=$N_WIN grid=$GRID"
        echo "------------------------------------------------------------------"
        if accelerate launch --num_processes "$NPROC" --main_process_port "$PORT" -m lmms_eval \
            --model qwen3_5_ldat \
            --model_args "pretrained=${MODEL_PATH},where_head_pt=${WHERE_PT},ldat_pt=${LDAT_PT},crop_tok=${CROP_TOK},lr_tok=${tok},n_win=${N_WIN},grid=${GRID},dat_alpha=${DAT_ALPHA},dat_k=${DAT_K},where_layer=${WHERE_LAYER},dat_ratio=${DAT_RATIO},src_scale=4,ldat_d=256,attn_implementation=sdpa${pc_arg}" \
            --tasks "$task" \
            --batch_size 1 \
            --log_samples \
            --output_path "$out" \
            ${extra[@]+"${extra[@]}"}; then
            echo "[done] $task lr=$tok"
        else
            echo "[FAIL] $task lr=$tok" >&2
        fi
        PORT=$((PORT + 1))
    done
done

echo "[pareto] finished $(date '+%F %T')"
