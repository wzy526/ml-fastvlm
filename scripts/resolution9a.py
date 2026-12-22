"""E9A. Frozen, prompt-only LR and text-only features from Visual-CoT."""

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from scripts.resolution5 import preview_size

SEED = 9
ALPHAS = (0.01, 0.1, 1.0, 10.0)
CAP = 640
DENSE_LAYER = 8
# Extraction targets by path, before resolving identical file contents at fit time.
SIZES = {"smoke": (16, 8, 8, 2), "full": (3000, 500, None, 128)}
VECTORS = ("A1", "A2", "A3", "C2", "C1q", "C1a", "C1m")
NAMES = {
    "A1": "question-last",
    "A2": "assistant-last",
    "A3": "question-mean",
    "C1q": "text-only-last",
    "C1a": "text-only-asst",
    "C1m": "text-only-mean",
    "C2": "image-mean",
    "C3": "train-mean",
    "C0": "frame-centre",
    "D1": "grid+question",
}


def separated(a, b):
    l, t, r, d = a["box"]
    x, y, u, v = b["box"]
    return (
        a["q"] != b["q"]
        and (r <= x or u <= l or d <= y or v <= t)
        and math.hypot(l + r - x - u, t + d - y - v) >= 0.4
    )


def split_rows(train, held, root, mode):
    """One question per fitting image. Exclude the entire held-out file even for smoke."""

    def parse(sample):
        image = sample["image"]
        if isinstance(image, list) and len(image) == 1:
            image = image[0]
        source = sample["source"]
        q = sample["conversations"][0]["value"].replace("<image>", "").strip()
        l, t, r, b = sample["bbox"]
        if not (
            source in ("viscot_docvqa", "viscot_infographicsvqa", "viscot_textvqa")
            and q
            and 0 <= l < r <= 1
            and 0 <= t < b <= 1
        ):
            raise ValueError(f"Invalid VisCoT question or box for {image}")
        return {
            "image": os.path.relpath(root / image, root),
            "source": source,
            "q": q,
            "box": [l, t, r, b],
        }

    n, v, limit, max_pairs = SIZES[mode]
    test = [parse(s) for s in held]
    blocked = {r["image"] for r in test}
    groups = {}
    for sample in train:
        row = parse(sample)
        if row["image"] not in blocked:
            groups.setdefault(row["image"], []).append(row)
    if len(groups) < n + v or len(test) < (limit or 2):
        raise ValueError("Insufficient disjoint VisCoT train, validation or held-out rows")
    rng = random.Random(SEED)
    images = sorted(groups)
    rng.shuffle(images)
    rows = [
        dict(rng.choice(groups[name]), split="train" if i < n else "val")
        for i, name in enumerate(images[: n + v])
    ]
    rows.extend(dict(r, split="test") for r in test[:limit])
    pairs = 0
    for name in images[n + v :]:
        for a, b in itertools.combinations(groups[name], 2):
            if separated(a, b):
                rows.extend([dict(a, split="pair"), dict(b, split="pair")])
                pairs += 1
                break
        if pairs == max_pairs:
            break
    return rows


def validate_layout(rows, mode, total):
    """Check the original extraction order, including any rows excluded from fitting."""
    if [r["index"] for r in rows] != list(range(total)):
        raise ValueError("Missing or repeated rows")
    n, v, limit, max_pairs = SIZES[mode]
    t = sum(r["split"] == "test" for r in rows)
    extra = len(rows) - n - v - t
    if (
        t < 2
        or (limit is not None and t != limit)
        or not 0 <= extra <= 2 * max_pairs
        or extra % 2
        or [r["split"] for r in rows] != ["train"] * n + ["val"] * v + ["test"] * t + ["pair"] * extra
    ):
        raise ValueError("Unexpected E9A split sizes or order")
    if any(not r["digest"] for r in rows):
        raise ValueError("Missing image digest")
    pairs = rows[n + v + t :]
    if any(a["digest"] != b["digest"] for a, b in zip(pairs[::2], pairs[1::2])):
        raise ValueError("Unmatched natural question pair")


def resolve_aliases(rows):
    """Given a validated layout, keep all test questions and one fitting row per file digest."""
    owners, excluded = {}, []
    for split in ("test", "val", "train", "pair"):
        group = [r for r in rows if r["split"] == split]
        width = 2 if split == "pair" else 1
        for start in range(0, len(group), width):
            first = group[start]
            owner = owners.setdefault(first["digest"], first["index"])
            if split == "test" or owner == first["index"]:
                continue
            for r in group[start : start + width]:
                excluded.append(
                    {"index": r["index"], "split": split, "digest": r["digest"], "kept_index": owner}
                )
    dropped = {r["index"] for r in excluded}
    kept = [r for r in rows if r["index"] not in dropped]
    counts = Counter(r["split"] for r in kept)
    if counts["train"] < 2 or not counts["val"]:
        raise ValueError(f"Insufficient fitting rows after image deduplication: {dict(counts)}")
    return kept, excluded


def check_isolation(rows):
    seen = {}
    for r in rows:
        if seen.setdefault(r["digest"], r["split"]) != r["split"]:
            raise ValueError(f"Split leakage at row {r['index']}")


def split_summary(meta, rows):
    owners = {r["index"]: r["split"] for r in rows}
    excluded = meta.get("excluded", [])
    conflicts = Counter((r["split"], owners[r["kept_index"]]) for r in excluded)
    details = ", ".join(f"{a} excluded for {b}={n}" for (a, b), n in conflicts.items())
    counts = dict(Counter(owners.values()))
    return f"Rows {counts} kept={len(rows)}/{meta['n']} excluded={len(excluded)} {details}".rstrip()


def question_span(tokenizer, text, question, ids):
    """Use the rendered template's offsets, then verify the suffix after image expansion."""
    end_user = text.rfind("<|im_end|>")
    pos = text.rfind(question, 0, end_user if end_user >= 0 else len(text))
    if pos < 0:
        raise ValueError("Original question missing from chat template")
    raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    indices = [
        i
        for i, (a, b) in enumerate(raw["offset_mapping"])
        if b > pos and a < pos + len(question) and b > a
    ]
    if not indices:
        raise ValueError("No question tokens")
    shift = len(ids) - len(raw["input_ids"])
    start, end = indices[0] + shift, indices[-1] + 1 + shift
    if not (0 <= start < end < len(ids) and ids[start:] == raw["input_ids"][indices[0] :]):
        raise ValueError("Cannot align original question with processor tokens")
    return start, end


def prefill(backbone, processor, question, lr):
    """No answer, target geometry, crop prompt or other views enter the forward."""
    import torch

    content = [] if lr is None else [{"type": "image", "image": lr}]
    content.append({"type": "text", "text": question})
    text = processor.apply_chat_template(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tok = processor.tokenizer
    enc = (
        tok([text], return_tensors="pt")
        if lr is None
        else processor(text=[text], images=[lr], return_tensors="pt")
    )
    ids = enc["input_ids"]
    start, end = question_span(tok, text, question, ids[0].tolist())
    device = backbone.model.device
    visual = ids[0] == backbone.model.config.image_token_id
    slots = visual.nonzero().flatten()
    kwargs = {}
    if lr is not None:
        h, w = lr.height // backbone.factor, lr.width // backbone.factor
        merge = backbone.merge_size
        if (
            enc["image_grid_thw"].tolist() != [[1, h * merge, w * merge]]
            or not 0 < len(slots) == h * w <= CAP
            or int(slots[-1]) >= start
        ):
            raise ValueError("Unexpected LR grid or prompt order")
        kwargs.update(
            pixel_values=enc["pixel_values"].to(device=device, dtype=backbone.visual.dtype),
            image_grid_thw=enc["image_grid_thw"].to(device),
        )
    elif len(slots):
        raise ValueError("Visual tokens in text-only control")
    out = backbone.forward(
        input_ids=ids.to(device),
        mm_token_type_ids=visual[None].long().to(device),
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
        return_dict=True,
        **kwargs,
    )
    states = out.hidden_states
    if len(states) != len(backbone.language_model.layers) + 1:
        raise ValueError("Expected decoder hidden states including input embedding")
    # Decoder state indices 1..L. State 0 is the input embedding, L includes final norm.
    slots = slots.to(device)
    layers = []
    for s in states[1:]:
        vectors = [s[0, end - 1], s[0, -1], s[0, start:end].mean(0)]
        if lr is not None:
            vectors.append(s[0, slots].mean(0))
        layers.append(torch.stack(vectors))
    pooled = torch.stack(layers, 1).to(device="cpu", dtype=torch.bfloat16)
    if lr is None:
        return pooled
    s = states[DENSE_LAYER][0]
    # Clone the slice so torch.save never serializes the rest of the sequence.
    return (
        pooled,
        s[slots].reshape(h, w, -1).cpu(),
        s[start:end].cpu().clone(),
        int(ids[0, end - 1]),
        int(ids[0, -1]),
    )


def extract(backbone, processor, path, question):
    import torch

    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        lr = image.convert("RGB").resize(preview_size(image.size, backbone.factor, CAP), Image.BICUBIC)
    with torch.inference_mode():
        mm, grid, words, qid, aid = prefill(backbone, processor, question, lr)
        text = prefill(backbone, processor, question, None)
    return {
        "features": torch.cat((mm, text)),
        "grid": grid,
        "words": words,
        "digest": hashlib.sha256(raw).hexdigest(),
        "question_last_id": qid,
        "assistant_last_id": aid,
    }


def main():
    import torch
    from transformers import AutoProcessor

    from ldat_eval.backbone import load_backbone

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "held", "model", "image_root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=SIZES, required=True)
    args = parser.parse_args()
    rank, world, local = (
        int(os.environ.get(k, d)) for k, d in [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)]
    )
    rows = split_rows(
        json.loads(args.train.read_text()), json.loads(args.held.read_text()), args.image_root, args.mode
    )
    meta = {
        "model": str(args.model),
        "mode": args.mode,
        "world": world,
        "cap": CAP,
        "n": len(rows),
        "seed": SEED,
        "manifest": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    torch.cuda.set_device(local)
    torch.manual_seed(SEED)
    backbone = load_backbone(str(args.model), "qwen3_5", device=f"cuda:{local}")
    backbone.model.requires_grad_(False)
    area = backbone.factor**2
    proc = AutoProcessor.from_pretrained(str(args.model), min_pixels=area, max_pixels=CAP * area)
    data = []
    for i in range(rank, len(rows), world):
        row = rows[i]
        path = args.image_root / row["image"]
        try:
            obs = extract(backbone, proc, path, row["q"])
        except Exception as err:
            raise RuntimeError(f"rank={rank} row={i} image={path}") from err
        data.append(dict(row, index=i, **obs))
        if len(data) == 1 or len(data) % 100 == 0:
            print(f"rank={rank} extracted {len(data)} / {len(rows[rank::world])}", flush=True)
    torch.save({"meta": meta, "rank": rank, "rows": data}, args.out / f"rank-{rank}.pt")


if __name__ == "__main__":
    main()
