"""E8. Same global preview, four local grids, one detector pass, quality only."""

import hashlib
import os
import random
import re

from PIL import Image

from scripts.ablation.check_resolution6b import BASE
from scripts.build_sa1b_small_qa import mc
from scripts.resolution5 import coordinate_cue, crop_grid, preview_size
from scripts.resolution6 import BUDGET, COUNTS
from scripts.resolution7 import cohort, score_view
from scripts.resolution_views import render

PROTOCOL = "fixed-four-detail-v1"
GLOBAL, LOW, HIGH, BLANK = "global-2x2", "fixed4-lr", "fixed4-xy", "fixed4-blank"
ARMS = (BASE, GLOBAL, LOW, HIGH, BLANK)
QUADS = [[x, y, x + 0.5, y + 0.5] for y in (0, 0.5) for x in (0, 0.5)]


def image_id(path):
    return hashlib.sha256(os.path.normpath(path).encode()).hexdigest()


def count_options(row):
    matches = re.findall(r"^\(([A-Z])\)[ \t]+(\d+)[ \t]*$", row["q"], re.MULTILINE)
    values = [int(v) for _, v in matches]
    if (
        [k for k, _ in matches] != list("ABCD")
        or len(set(values)) != 4
        or min(values) < 1
        or row["a"] not in list("ABCD")
        or values[ord(row["a"]) - 65] != len(row["boxes"])
    ):
        raise ValueError("Count options, target boxes and answer must agree")
    return values


def reserve(all_rows, main):
    """Use E7 source indices throughout, after skipping the first shuffled row."""
    seen = {image_id(r["path"]) for r in main}
    seen.add(image_id(all_rows[0]["path"]))
    extra = []
    for i, row in enumerate(all_rows[1:]):
        key = image_id(row["path"])
        if key in seen or row["qtype"] != "count" or not 2 <= len(row["boxes"]) <= 5:
            continue
        count_options(row)
        # Candidate order is independent of the label, even for a repeated question.
        q, a = mc(
            row["q"].splitlines()[0],
            list("2345"),
            str(len(row["boxes"])),
            random.Random("e8:" + key),
        )
        extra.append((i, dict(row, q=q, a=a)))
        seen.add(key)
    return extra


def prepare(data, split, mode, path, image_root):
    if len(data) != COUNTS["full"][split]:
        raise ValueError(f"Incomplete E7 cohort for {split}")
    main = cohort(data, split, mode)
    extra = []
    if mode == "full" and split == "sa1b_hd":
        from scripts.offset_conv_train import load_rows

        extra = reserve(load_rows(path, image_root, cap=float("inf"), seed=0), data)
    manifest = [[i, image_id(r["path"])] for i, r in extra]
    return main + extra, manifest


def views(lr, native, boxes, factor):
    if len(boxes) != 4:
        raise ValueError("E8 needs four CenterNet peaks, without padding")
    size = tuple(n * factor for n in crop_grid(4))

    def raster(source, windows):
        return [render(source, box, size) for box in windows]

    xy = coordinate_cue(boxes)
    return {
        BASE: ([], coordinate_cue(None)),
        GLOBAL: (raster(lr, QUADS), coordinate_cue(QUADS)),
        LOW: (raster(lr, boxes), xy),
        HIGH: (raster(native, boxes), xy),
        BLANK: ([Image.new("RGB", size, (128, 128, 128)) for _ in boxes], xy),
    }


def evaluate(backbone, processor, locator, row, split):
    import torch

    from scripts.resolution_probe import option_ids

    with Image.open(row["path"]) as src:
        native = src.convert("RGB")
    factor = backbone.factor
    lr = native.resize(preview_size(native.size, factor, BUDGET), Image.BICUBIC)
    tok = processor.tokenizer
    q, answer = row["q"], row["a"]
    labels = torch.tensor(
        tok.encode(answer, add_special_tokens=False),
        dtype=torch.long,
        device=backbone.model.device,
    )
    if not labels.numel() or tok.eos_token_id in labels.tolist():
        raise ValueError("Expected answer without EOS")
    choices = option_ids(tok, q, answer) if split == "sa1b_hd" else None
    kind = row.get("qtype") or "other"
    scores = {}
    result = {
        "image": image_id(row["path"]),
        "qtype": kind,
        "original_size": native.size,
        "lr_size": lr.size,
        "answer_tokens": len(labels),
        "scores": scores,
    }
    with torch.inference_mode():
        four, peaks, _ = locator.peaks(lr, q)
        result.update(four=four, peaks=peaks)
        for name, (crops, cue) in views(lr, native, four, factor).items():
            score, obs, _ = score_view(
                backbone,
                processor,
                q,
                lr,
                crops,
                cue,
                labels,
                choices,
                observe=choices is not None,
            )
            if obs is not None:
                score["top"] = obs["top"]
            scores[name] = dict(score, cue=cue)
    if choices is not None:
        result.update(n_options=len(choices), answer_index=choices.index(labels.item()))
        if kind == "count":
            result.update(options=count_options(row), number=len(row["boxes"]))
    return result
