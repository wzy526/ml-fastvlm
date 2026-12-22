#!/usr/bin/env bash
# E9A. With no SMOKE flag, validate a smoke run before the full experiment.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CONDA_ENV=${CONDA_ENV:-fastvlm}
[[ "$CONDA_ENV" == */* && ! -d "$CONDA_ENV" ]] && CONDA_ENV=fastvlm
source "${CONDA_SH:-$HOME/miniconda3/bin/activate}" "$CONDA_ENV"
set -u
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
unset DAT_LR_DROP_FORCE
EVAL_NPROC=${EVAL_NPROC:-4}
[[ "$EVAL_NPROC" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid EVAL_NPROC" >&2; exit 1; }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    if (( EVAL_NPROC > ${#devices[@]} )); then
        echo "EVAL_NPROC exceeds the visible GPU allocation" >&2
        exit 1
    fi
fi
E=${E:-$HOME/vldat_experiments/0924_miniE1_2k}
model=${MODEL_PATH:-$E/checkpoint-1000}
data=${VISCOT_DIR:-${OSS_DATA:-/data/oss_bucket_0/wangziyi/models_data}/extra_0916}
images=${IMAGE_ROOT:-$HOME/sft_data/train_split}
L=${L:-/tmp/ablation}
archive=${A:-$E/ablation}/resolution9a_v1
for p in "$model/config.json" "$images" "$data"/viscot_bbox.{train,heldout}.json; do
    [[ -e "$p" ]] || { echo "Missing $p" >&2; exit 1; }
done
mkdir -p "$L/resolution9a_v1"
exec 9>"$L/lock"
flock 9
launcher=(torchrun --standalone --nproc_per_node "$EVAL_NPROC")
if [[ "$EVAL_NPROC" == 1 ]]; then
    launcher=(env WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 python -u)
fi

run_probe() {
    local mode=$1 run dir pointer
    run=${mode}_${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}
    dir=$L/resolution9a_v1/$run
    pointer=$L/resolution9a.last
    [[ "$mode" == smoke ]] && pointer=$L/resolution9a.smoke.last
    mkdir "$dir"
    echo "$mode" > "$dir/mode"
    echo "$EVAL_NPROC" > "$dir/world"
    git rev-parse HEAD > "$dir/revision"
    echo "E9A $mode, $EVAL_NPROC extraction workers. Log $dir/worker.log"
    if ! "${launcher[@]}" -m scripts.resolution9a --mode "$mode" --out "$dir" --model "$model" \
        --train "$data/viscot_bbox.train.json" --held "$data/viscot_bbox.heldout.json" \
        --image_root "$images" > "$dir/worker.log" 2>&1; then
        grep -am 2 -E 'Invalid CUDA_VISIBLE_DEVICES|more than allocated GPU number|Error:|Exception:' \
            "$dir/worker.log" || true
        tail -n 40 "$dir/worker.log"
        exit 1
    fi
    echo "E9A fitting on cuda:0 after extraction"
    python -m scripts.fit_resolution9a "$dir" 2>&1 | tee "$dir/fit.log"
    python scripts/ablation/check_resolution9a.py "$dir" --expect "$mode" | tee "$dir/summary.txt"
    if [[ "$mode" == full ]]; then
        mkdir -p "$archive"
        mkdir "$archive/$run"
        cp "$dir"/{mode,world,revision,results.json,summary.txt,fit.log} "$archive/$run/"
        echo "Archived $archive/$run"
    fi
    echo "$dir" > "$pointer.$$"
    mv "$pointer.$$" "$pointer"
    # Retain features on failure for offline fitting retries. Successful runs only need predictions.
    if [[ "${KEEP_FEATURES:-0}" == 0 ]]; then
        rm "$dir"/rank-*.pt
    fi
    echo "Done $dir"
}
case "${SMOKE:-both}" in
    1) run_probe smoke ;;
    0) run_probe full ;;
    both) run_probe smoke; run_probe full ;;
    *) echo "Use SMOKE=1, SMOKE=0 or unset SMOKE" >&2; exit 1 ;;
esac
