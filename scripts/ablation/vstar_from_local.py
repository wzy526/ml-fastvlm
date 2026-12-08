#!/usr/bin/env python
"""Point lmms-eval's V* task at ~/data/vstar_bench, the copy training already uses.

lmms-eval asks the Hub for `lmms-lab/vstar-bench`. That snapshot is not in the
local HF cache (the training copy is a plain directory: test_questions.jsonl
plus images), and the mirror answers 429 once its request window is spent.
This writes one parquet and tells the task yaml to load it
(dataset_kwargs.local_parquet_glob), which never contacts the Hub.
"""
import json
import os
import sys
from pathlib import Path

root = Path(os.path.expanduser(os.environ.get("VSTAR_ROOT", "~/data/vstar_bench")))
qfile = root / "test_questions.jsonl"
if not qfile.is_file():
    sys.exit(f"[vstar] {qfile} not found")

rows = []
for i, line in enumerate(qfile.read_text().splitlines()):
    if not line.strip():
        continue
    doc = json.loads(line)
    img = root / doc["image"]
    if not img.is_file():
        sys.exit(f"[vstar] missing image {img}")
    rows.append({
        "question_id": doc.get("question_id", doc.get("id", i)),
        "image": str(img),
        "text": doc["text"],
        "label": str(doc["label"]).strip(),
        "category": str(doc.get("category") or img.parent.name),
    })

from datasets import Dataset, Image

out = root / "lmms_vstar.parquet"
Dataset.from_list(rows).cast_column("image", Image()).to_parquet(out)
print(f"[vstar] {len(rows)} rows -> {out}")

lmms = Path(os.path.expanduser(os.environ.get("LMMS_EVAL_DIR", "~/lmms-eval-oldvstar")))
task_py = lmms / "lmms_eval/api/task.py"
if "local_parquet_glob" not in task_py.read_text():
    sys.exit(f"[vstar] {task_py} has no local_parquet_glob; this lmms-eval cannot load a local parquet")
yaml = lmms / "lmms_eval/tasks/vstar_bench/_default_template_yaml"
text = yaml.read_text()
block = f"dataset_kwargs:\n  local_parquet_glob: {out}\n"
if "local_parquet_glob" in text:
    print(f"[vstar] {yaml.name} already loads a local parquet")
else:
    old = "dataset_path: lmms-lab/vstar-bench\n"
    if old not in text:
        sys.exit(f"[vstar] {yaml} has no {old.strip()}")
    yaml.write_text(text.replace(old, old + block, 1))
    print(f"[vstar] {yaml} now loads {out}")
