#!/usr/bin/env bash
# Check which ablation datasets are already in ~/.cache/huggingface. A repo with
# no local snapshot is reported and skipped: this script does not contact the mirror
# (a 429 there blocks the whole 5-minute window). V* is loaded from ~/data/vstar_bench
# by vstar_from_local.py instead.
#   bash scripts/ablation/prefetch_data.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# shellcheck disable=SC1090
source "${CONDA_SH:-$HOME/miniconda3/bin/activate}" "${CONDA_ENV:-fastvlm}"
unset HF_HOME
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} HF_HUB_DOWNLOAD_TIMEOUT=1200
LMMS=${LMMS_EVAL_DIR:-$HOME/lmms-eval-oldvstar}
python - "$LMMS" <<'PY'
import glob, os, re, sys
import datasets.config
import huggingface_hub.constants as hc
from datasets import load_dataset
root = sys.argv[1]

def offline(flag):
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1" if flag else "0"
    hc.HF_HUB_OFFLINE = datasets.config.HF_DATASETS_OFFLINE = flag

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
        hub = os.path.expanduser("~/.cache/huggingface/hub")
        slug = "datasets--" + key[0].replace("/", "--")
        print(f"[prefetch] {key[0]} {key[1] or ''}", flush=True)
        if not os.path.isdir(os.path.join(hub, slug)):
            print(f"[prefetch]   no local snapshot {slug}; not contacting the mirror", flush=True)
            continue
        offline(True)
        ds = load_dataset(*filter(None, key))
        print(f"[prefetch]   cached  {ds}", flush=True)
print("[prefetch] done, cache ~/.cache/huggingface")
PY
