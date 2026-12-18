"""E6A. Score fixed multi-crop pixels under different spatial prompts."""

import hashlib
import os
import random

from PIL import Image

from scripts.resolution5 import (
    coordinate_cue,
    crop_grid,
    preview_size,
    score_crops,
    xy_text,
)
from scripts.resolution_views import SAMPLES, UNION_K, render, windows

BUDGET = 1280
# Pin the E1 SA-1B HD cohort, including the first 400 E5 rows in the same order.
COUNTS = {
    "smoke": {"sa1b_hd": SAMPLES["smoke"], "viscot": SAMPLES["smoke"]},
    "full": {"sa1b_hd": 1212, "viscot": SAMPLES["full"]},
}
CN_ARMS = ("multi", "multi-id", "multi-xy", "multi-swap", "multi-random", "multi-list")
GT_ARMS = ("gt-multi", "gt-multi-xy", "gt-multi-swap")
PROTOCOL = "spatial-cues-v1"


def gt_windows(boxes, image):
    """Never let annotation order identify the two nouns. Never truncate a target set."""
    if not boxes:
        raise ValueError("Missing target boxes")
    visible = sorted(list(windows([b])[0]) for b in boxes)
    if len(visible) > UNION_K:
        return []
    random.Random("gt:" + image).shuffle(visible)
    return visible


def swappable(boxes):
    # Clipped or very close boxes can have identical text after quantization.
    return len(boxes) >= 2 and len({xy_text(b) for b in boxes}) == len(boxes)


def cue(arm, boxes, image):
    """Return exactly the text passed to the chat template, independently of the crops."""
    if arm in ("single", "multi", "gt-multi"):
        return coordinate_cue(None)
    if arm == "multi-id":
        return {"lead": "", "tags": [f" Region {i + 1} " for i in range(len(boxes))]}
    if arm == "multi-list":
        return {
            "lead": " Unordered crop boxes [left,top,right,bottom] in the original image, "
            "from 0 to 1000, origin at top left. The list does not specify which crop is which. "
            + " ".join(sorted(xy_text(b) for b in boxes))
            + " ",
            "tags": [],
        }
    if arm == "multi-random":
        rng = random.Random("random:" + image)
        seen = {xy_text(b) for b in boxes}
        fake = []
        while len(fake) < len(boxes):
            l, r = sorted(rng.sample(range(1001), 2))
            t, b = sorted(rng.sample(range(1001), 2))
            box = [v / 1000 for v in (l, t, r, b)]
            if xy_text(box) not in seen:
                seen.add(xy_text(box))
                fake.append(box)
        return coordinate_cue(fake)
    if arm in ("multi-swap", "gt-multi-swap"):
        return coordinate_cue(boxes[1:] + boxes[:1])
    if arm in ("multi-xy", "gt-multi-xy"):
        return coordinate_cue(boxes)
    raise ValueError(f"Unknown spatial cue {arm}")


def evaluate(backbone, processor, locator, row, split):
    import torch

    from scripts.resolution_probe import option_ids

    image = hashlib.sha256(os.path.normpath(row["path"]).encode()).hexdigest()
    with Image.open(row["path"]) as source:
        original = source.convert("RGB")
    factor = backbone.factor
    lr = original.resize(preview_size(original.size, factor, BUDGET), Image.BICUBIC)
    q, tok = row["q"], processor.tokenizer
    labels = torch.tensor(
        tok.encode(row["a"], add_special_tokens=False),
        device=backbone.model.device,
        dtype=torch.long,
    )
    if not labels.numel() or tok.eos_token_id in labels.tolist():
        raise ValueError("Expected answer without EOS")
    choices = option_ids(tok, q, row["a"]) if split == "sa1b_hd" else None
    scores = {}

    def score_family(boxes, arms):
        crops = []
        if boxes:
            size = tuple(v * factor for v in crop_grid(len(boxes)))
            crops = [render(original, b, size) for b in boxes]
        for arm in arms:
            text = cue(arm, boxes, image)
            if (
                arm.endswith("-swap")
                and text == scores[arm.removesuffix("-swap") + "-xy"]["cue"]
            ):
                scores[arm] = scores[arm.removesuffix("-swap") + "-xy"]
                continue
            score = score_crops(
                backbone, processor, q, lr, crops, text, labels, choices
            )
            scores[arm] = dict(score, cue=text)

    with torch.inference_mode():
        cn = locator.boxes(lr, q)
        if not 1 <= len(cn) <= UNION_K:
            raise ValueError("Invalid CenterNet window count")
        score_family([], ("single",))
        score_family(cn, CN_ARMS)
        gt = gt_windows(row["boxes"], image)
        if gt:
            score_family(gt, GT_ARMS)
    return {
        "image": image,
        "qtype": row.get("qtype") or "other",
        "original_size": original.size,
        "lr_size": lr.size,
        "lr_tokens": lr.width * lr.height // factor**2,
        "answer_tokens": labels.numel(),
        "boxes": row["boxes"],
        "cn": cn,
        "gt": gt,
        "scores": scores,
    }
