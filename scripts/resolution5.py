"""E5. Sweep global LR budgets, real independent crops and position text.

The checker imports the protocol without torch. The worker is resolution_probe.py
--lr-sweep. Scoring may share localization, timed requests never share it.
"""

import hashlib
import math
import os
import random
import time

from PIL import Image

from scripts.resolution_views import GRID, render, windows

BUDGETS = (320, 640, 1280, 2560)
ARMS = (
    "single",
    "global",
    "gt-lr",
    "gt-hr",
    "cn-lr",
    "cn-hr",
    "cn-xy",
    "multi-lr",
    "multi",
    "multi-xy-lr",
    "multi-xy",
    "multi-swap",
)
# No-coordinate and coordinate arms use identical crop rasters. The swap is
# an accuracy control with the same cost as the true-coordinate arm.
TIMED = ("single", "global", "gt-lr", "gt-hr", "cn-hr", "cn-xy", "multi", "multi-xy")
TIMING = {"smoke": (8, 1), "full": (64, 3)}


def protocol(mode):
    count, repeats = TIMING[mode]
    return {
        "budgets": list(BUDGETS),
        "timed": list(TIMED),
        "timed_rows": count,
        "repeats": repeats,
        "timing": "decoded-rgb-to-first-token-v1",
        "coordinates": "global-xyxy-1000",
    }


def preview_size(size, factor, budget):
    """Qwen smart resize for an area cap B * factor**2 and one-token minimum."""
    w, h = size
    x, y = round(w / factor), round(h / factor)
    if x * y > budget:
        scale = math.sqrt(w * h / (budget * factor**2))
        x, y = (max(1, math.floor(v / scale / factor)) for v in (w, h))
    if not 0 < x * y <= budget:
        raise ValueError(f"Unsupported LR aspect ratio {size} at budget {budget}")
    return x * factor, y * factor


def crop_grid(k):
    """Width, height in LM cells. Totals are 400, 392, 396 or 400."""
    return {1: (20, 20), 2: (14, 14), 3: (12, 11), 4: (10, 10)}[k]


def crop_spec(arm, target, boxes):
    """Physical image order and optional global location labels, kept separate."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    if arm in ("global", "single"):
        return [], None
    if arm.startswith("gt-"):
        return [target], None
    if arm.startswith("cn-"):
        left, top, right, bottom = zip(*boxes)
        boxes = [(min(left), min(top), max(right), max(bottom))]
    if arm == "multi-swap":
        return boxes, boxes[1:] + boxes[:1]
    return boxes, boxes if "-xy" in arm else None


def xy_text(box):
    return "[" + ",".join(f"{round(v * 1000):04d}" for v in box) + "]"


def coordinate_cue(coords):
    if coords is None:
        return {"lead": "", "tags": []}
    return {
        "lead": " Each crop is preceded by [left,top,right,bottom] in the original image, "
        "from 0 to 1000, origin at top left. ",
        "tags": [xy_text(box) + " " for box in coords],
    }


def make_inputs(processor, factor, question, lr, crops, cue):
    from llava.model.where_dat import WHERE_HINT

    q = {"type": "text", "text": question}
    content = [{"type": "image", "image": lr}, q]
    if crops:
        content.append({"type": "text", "text": WHERE_HINT})
        if cue["lead"]:
            content.append({"type": "text", "text": cue["lead"]})
        if cue["tags"] and len(cue["tags"]) != len(crops):
            raise ValueError("Expected a tag for every crop")
        for i, crop in enumerate(crops):
            if cue["tags"]:
                content.append({"type": "text", "text": cue["tags"][i]})
            content.append({"type": "image", "image": crop})
        content.append(q)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    images = [lr, *crops]
    enc = processor(text=[text], images=images, return_tensors="pt")
    merge = processor.image_processor.merge_size
    expected = [[1, image.height // factor * merge, image.width // factor * merge] for image in images]
    if enc["image_grid_thw"].tolist() != expected:
        raise ValueError(f"Processor changed image grids: {enc['image_grid_thw']} vs {expected}")
    return enc


def run_view(
    backbone,
    processor,
    locator,
    original,
    question,
    target,
    budget,
    arm,
    *,
    preview=None,
    boxes=None,
    labels=None,
    choices=None,
):
    """Without labels, execute one independent greedy first-token request."""
    factor = backbone.factor
    if preview is None:
        cap = budget + (GRID**2 if arm == "global" else 0)
        preview = original.resize(preview_size(original.size, factor, cap), Image.BICUBIC)
    if boxes is None and arm.startswith(("cn-", "multi")):
        boxes = locator.boxes(preview, question)
    regions, coords = crop_spec(arm, target, boxes)
    crops = []
    if regions:
        size = tuple(v * factor for v in crop_grid(len(regions)))
        source = preview if arm.endswith("-lr") else original
        crops = [render(source, region, size) for region in regions]
    score = score_crops(backbone, processor, question, preview, crops, coordinate_cue(coords), labels, choices)
    if coords is not None and labels is not None:
        score["xy"] = [xy_text(box) for box in coords]
    return score


def score_crops(backbone, processor, question, preview, crops, cue, labels, choices):
    """Shared answer path. E6 reuses the same ordered crop images for every cue."""
    import torch

    from scripts.resolution_probe import answer_score

    factor, device = backbone.factor, backbone.model.device
    enc = make_inputs(processor, factor, question, preview, crops, cue)
    ids = enc["input_ids"].to(device)
    prompt_tokens = ids.shape[1]
    visual = ids == backbone.model.config.image_token_id
    tokens = sum(im.width * im.height // factor**2 for im in (preview, *crops))
    if labels is not None:
        if int(visual.sum()) != tokens:
            raise ValueError("Visual token mismatch")
        ids = torch.cat((ids, labels[None, :-1]), 1)
    out = backbone.forward(
        input_ids=ids,
        mm_token_type_ids=(ids == backbone.model.config.image_token_id).long(),
        pixel_values=enc["pixel_values"].to(device=device, dtype=backbone.visual.dtype),
        image_grid_thw=enc["image_grid_thw"].to(device),
        use_cache=labels is None,
        return_dict=True,
        logits_to_keep=1 if labels is None else labels.numel(),
    )
    if labels is None:
        return int(out.logits[0, -1].argmax().item())
    score = answer_score(out.logits[0], labels, choices)
    return dict(score, prompt_tokens=prompt_tokens, visual_tokens=tokens)


def evaluate_level(backbone, processor, locator, original, question, target, budget, labels, choices):
    size = preview_size(original.size, backbone.factor, budget)
    preview = original.resize(size, Image.BICUBIC)
    boxes = locator.boxes(preview, question)
    scores = {}
    for arm in ARMS:
        # Only the accuracy pass reuses exactly identical one-window inputs.
        if len(boxes) == 1:
            alias = {"multi": "cn-hr", "multi-lr": "cn-lr", "multi-xy": "cn-xy", "multi-swap": "cn-xy"}
            if arm in alias:
                scores[arm] = scores[alias[arm]]
                continue
        scores[arm] = run_view(
            backbone,
            processor,
            locator,
            original,
            question,
            target,
            budget,
            arm,
            preview=None if arm == "global" else preview,
            boxes=boxes,
            labels=labels,
            choices=choices,
        )
    return {
        "lr_size": size,
        "lr_tokens": size[0] * size[1] // backbone.factor**2,
        "boxes": boxes,
        "scores": scores,
    }


def benchmark(run, budgets, methods, *, repeats, warmup, seed, sync):
    """Synchronize around whole requests, including CPU work and transfers."""
    rng = random.Random(seed)
    order = [(b, m) for b in budgets for m in methods]
    samples = {str(b): {m: [] for m in methods} for b in budgets}
    if warmup:
        for b, m in order:
            run(b, m)
    for _ in range(repeats):
        rng.shuffle(order)
        for b, m in order:
            sync()
            start = time.perf_counter_ns()
            run(b, m)
            sync()
            samples[str(b)][m].append((time.perf_counter_ns() - start) / 1e6)
    return samples


def evaluate(backbone, processor, locator, row, split, mode, index, warmup):
    import torch

    from scripts.resolution_probe import option_ids

    with Image.open(row["path"]) as source:
        original = source.convert("RGB")
    target, _ = windows(row["boxes"])
    tok, question = processor.tokenizer, row["q"]
    labels = torch.tensor(
        tok.encode(row["a"], add_special_tokens=False),
        dtype=torch.long,
        device=backbone.model.device,
    )
    if not labels.numel() or tok.eos_token_id in labels.tolist():
        raise ValueError("Expected answer without EOS")
    choices = option_ids(tok, question, row["a"]) if split == "sa1b_hd" else None
    n, repeats = TIMING[mode]
    with torch.inference_mode():
        levels = {
            str(b): evaluate_level(
                backbone,
                processor,
                locator,
                original,
                question,
                target,
                b,
                labels,
                choices,
            )
            for b in BUDGETS
        }
        times = {}
        if index < n:

            def request(budget, arm):
                return run_view(
                    backbone,
                    processor,
                    locator,
                    original,
                    question,
                    target,
                    budget,
                    arm,
                )

            times = benchmark(
                request,
                BUDGETS,
                TIMED,
                repeats=repeats,
                warmup=warmup,
                seed=index,
                sync=torch.cuda.synchronize,
            )
    return {
        "image": hashlib.sha256(os.path.normpath(row["path"]).encode()).hexdigest(),
        "qtype": row.get("qtype") or "other",
        "boxes": row["boxes"],
        "target": target,
        "original_size": original.size,
        "answer_tokens": labels.numel(),
        "levels": levels,
        "ms": times,
    }
