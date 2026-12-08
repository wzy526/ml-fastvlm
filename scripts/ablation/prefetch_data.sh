#!/usr/bin/env bash
# Download the HF datasets of the ablation tasks (V*, HR-Bench) into HF_HOME (~/cache/hf) once,
# from one process, so the offline evals of common.sh find them.
#   bash scripts/ablation/prefetch_data.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# shellcheck disable=SC1090
source "${CONDA_SH:-$HOME/miniconda3/bin/activate}" "${CONDA_ENV:-fastvlm}"
export HF_HOME=${HF_HOME:-$HOME/cache/hf} HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_HUB_DOWNLOAD_TIMEOUT=1200
LMMS=${LMMS_EVAL_DIR:-$HOME/lmms-eval-oldvstar}
mkdir -p "$HF_HOME"
python - "$LMMS" <<'PY'
import glob, os, re, sys
from datasets import load_dataset
root = sys.argv[1]
seen = set()
for d in sorted(glob.glob(f"{root}/lmms_eval/tasks/*vstar*") + glob.glob(f"{root}/lmms_eval/tasks/*hrbench*")):
    for f in sorted(glob.glob(f"{d}/*yaml*")):
        txt = open(f).read()
        path = re.search(r"^dataset_path:\s*(\S+)", txt, re.M)
        if not path:
            continue
        name = re.search(r"^dataset_name:\s*(\S+)", txt, re.M)
        key = (path[1], name[1] if name else None)
        if key in seen:
            continue
        seen.add(key)
        print(f"[prefetch] {key[0]} {key[1] or ''}  ({os.path.relpath(f, root)})", flush=True)
        ds = load_dataset(key[0], key[1]) if key[1] else load_dataset(key[0])
        print(f"[prefetch]   {ds}", flush=True)
print(f"[prefetch] done, cache {os.environ['HF_HOME']}")
PY
