"""E7 quality-only interventions. Prompt-only routing features are separate from labels."""

import hashlib
import math
import os
import random
import re

from PIL import Image, ImageDraw, ImageFont

from scripts.ablation.check_resolution6b import BASE, CANDIDATES, HIGH, LOW, UNION
from scripts.resolution5 import (
    coordinate_cue,
    crop_grid,
    crop_spec,
    make_inputs,
    preview_size,
    xy_text,
)
from scripts.resolution6 import BUDGET, COUNTS, cue, gt_windows
from scripts.resolution_views import render

PROTOCOL = "count-routing-spatial-v1"
SPATIAL = ("xy", "number", "color", "grid", "global", "hybrid")
COLORS = ("#FF3030", "#169FFF", "#00E678", "#FFC400")
COUNT = (
    "k-only",
    "boxes-only",
    "real",
    "real-id",
    "blank-id",
    "blank-xy",
    "fixed4-xy",
    "fixed4-blank",
)


def cohort(rows, split, mode):
    # Even if the E6 prefix lacks a given type, smoke must exercise both interventions.
    if mode == "smoke" and split == "sa1b_hd":
        indices = sorted(
            i
            for kind in ("count", "relpos")
            for i in [j for j, r in enumerate(rows) if r["qtype"] == kind][:4]
        )
        if len(indices) != 8:
            raise ValueError("Need four count and four relpos questions for smoke")
        return [(i, rows[i]) for i in indices]
    return list(enumerate(rows[: COUNTS[mode][split]]))


def background(boxes, targets, image):
    """Sample same-size windows disjoint from all labelled boxes, or abstain."""
    rng = random.Random("bg:" + image)
    result = []
    for l, t, r, b in boxes:
        w, h = r - l, b - t

        def candidates(w, h):
            for _ in range(96):
                yield rng.random() * (1 - w), rng.random() * (1 - h)
            # A feasible axis-aligned placement can slide left and up to a boundary.
            for x in [0.0, *(q[2] for q in targets)]:
                for y in [0.0, *(q[3] for q in targets)]:
                    yield x, y

        for x, y in candidates(w, h):
            if (
                0 <= x <= 1 - w
                and 0 <= y <= 1 - h
                and all(
                    x >= c or y >= d or x + w <= a or y + h <= v
                    for a, v, c, d in targets
                )
            ):
                result.append([x, y, x + w, y + h])
                break
        else:
            return None
    return result


def grid_tag(box):
    """Quantize the crop centre to one of 16 by 16 cells."""
    l, t, r, b = box
    return f" [column {min(15, int((l + r) * 8)):02d}, row {min(15, int((t + b) * 8)):02d}] "


def remap(pos, slots, lr_grid, local_grid, boxes, mode):
    """Change only H/W of cropped LM cells. Preserve temporal/text indices and ordering."""
    import torch

    w, h = lr_grid
    cw, ch = local_grid
    if (
        mode not in ("global", "hybrid")
        or pos.shape[:2] != (3, 1)
        or len(slots) != w * h + cw * ch * len(boxes)
    ):
        raise ValueError("Invalid E7 M-RoPE grids")
    result = pos.float().clone()
    origin = result[1:, 0, slots[0]]
    ys, xs = torch.meshgrid(
        torch.arange(ch, device=pos.device),
        torch.arange(cw, device=pos.device),
        indexing="ij",
    )
    u, v = (xs.flatten() + 0.5) / cw, (ys.flatten() + 0.5) / ch
    for i, (l, t, r, b) in enumerate(boxes):
        start = w * h + i * cw * ch
        block = slots[start : start + cw * ch]
        mapped = origin[:, None] + torch.stack(
            (
                ((t + v * (b - t)) * h - 0.5).clamp(0, h - 1),
                ((l + u * (r - l)) * w - 0.5).clamp(0, w - 1),
            )
        )
        if mode == "hybrid":
            mapped = (mapped + result[1:, 0, block]) / 2
        result[1:, 0, block] = mapped
    return result


def mark(image, box, index, style):
    """Draw on copies. A permutation changes only the local badges/borders."""
    draw = ImageDraw.Draw(image)
    w, h = image.size
    l, t, r, b = box
    x, y = int(l * w), int(t * h)
    stroke = max(2, min(w, h) // 140)
    color = COLORS[index] if style == "color" else "#FFFF00"
    draw.rectangle(
        (x, y, max(x, math.ceil(r * w) - 1), max(y, math.ceil(b * h) - 1)),
        outline=color,
        width=stroke,
    )
    if style == "number":
        side = max(14, min(w, h) // 24)
        x, y = min(x, w - side), min(y, h - side)
        tile = Image.new("RGB", (14, 14), color)
        ImageDraw.Draw(tile).text(
            (4, 1), str(index + 1), fill="black", font=ImageFont.load_default()
        )
        image.paste(tile.resize((side, side), Image.Resampling.NEAREST), (x, y))


def spatial_input(lr, crops, boxes, style, mapping):
    """mapping[i] identifies the global region supplied for local image i."""
    text = coordinate_cue(None)
    mapped = [boxes[j] for j in mapping]
    rope = None
    if style == "xy":
        text = coordinate_cue(mapped)
    elif style == "grid":
        text = {
            "lead": " Crop centres on a 16 by 16 grid, indexed from 00 at the top left. ",
            "tags": [grid_tag(b) for b in mapped],
        }
    elif style in ("number", "color"):
        lr = lr.copy()
        crops = [c.copy() for c in crops]
        for i, box in enumerate(boxes):
            mark(lr, box, i, style)
            mark(crops[i], (0, 0, 1, 1), mapping[i], style)
        label = "number" if style == "number" else "border color"
        text["lead"] = (
            f" Match each crop to the box with the same {label} in the full image. "
        )
    elif style in ("global", "hybrid"):
        rope = (style, mapped)
    else:
        raise ValueError(style)
    return lr, crops, text, rope


def observation(logits, choices):
    """Read only the next-token distribution, before any answer tokens."""
    raw = (logits if choices is None else logits[choices]).float()
    p = raw.softmax(-1)
    best = raw.topk(2).values
    # Match the option scorer's first-index tie break.
    return {
        "top": int(raw.argmax()),
        "confidence": float(p.max()),
        "gap": float(best[0] - best[1]),
        "entropy": float(-(p * p.clamp_min(1e-30).log()).sum()),
    }


def score_view(
    backbone,
    processor,
    question,
    lr,
    crops,
    text,
    labels,
    choices,
    *,
    rope=None,
    observe=False,
    hidden=False,
):
    import torch

    from scripts.resolution_probe import answer_score

    factor, device = backbone.factor, backbone.model.device
    enc = make_inputs(processor, factor, question, lr, crops, text)
    ids = enc["input_ids"].to(device)
    mm = (ids == backbone.model.config.image_token_id).long()
    slots = mm[0].nonzero().flatten()
    grid = enc["image_grid_thw"].to(device)
    if len(slots) != sum(im.width * im.height // factor**2 for im in [lr, *crops]):
        raise ValueError("Wrong visual token count")
    kwargs = {
        "pixel_values": enc["pixel_values"].to(
            device=device, dtype=backbone.visual.dtype
        ),
        "image_grid_thw": grid,
        "use_cache": False,
        "return_dict": True,
    }
    if rope:
        pos, _ = backbone.rope_index(ids, mm, grid)
        kwargs["position_ids"] = remap(
            pos,
            slots,
            (lr.width // factor, lr.height // factor),
            crop_grid(len(crops)),
            rope[1],
            rope[0],
        )
    # No reference enters this pass, even for teacher-forced open-answer evaluation.
    out = backbone.forward(
        input_ids=ids,
        mm_token_type_ids=mm,
        logits_to_keep=1,
        output_hidden_states=hidden,
        **kwargs,
    )
    logits = out.logits[0]
    obs = observation(logits[0], choices) if observe else None
    vector = None
    if hidden:
        states = out.hidden_states[-1][0].float()
        pair = torch.stack((states[slots].mean(0), states[-1]))
        vector = torch.nn.functional.adaptive_avg_pool1d(pair, 32).flatten().tolist()
    if labels.numel() > 1:
        if choices is not None or rope:
            raise ValueError("Expected a single answer letter")
        full = torch.cat((ids, labels[None, :-1]), dim=1)
        types = torch.cat((mm, torch.zeros_like(labels[None, :-1])), dim=1)
        logits = backbone.forward(
            input_ids=full,
            mm_token_type_ids=types,
            logits_to_keep=labels.numel(),
            **kwargs,
        ).logits[0]
    score = answer_score(logits, labels, choices)
    score.update(prompt_tokens=ids.shape[1], visual_tokens=len(slots))
    return score, obs, vector


def count_text(name, boxes):
    if name == "k-only":
        return f" The detector proposed {len(boxes)} regions. "
    if name == "boxes-only":
        return (
            " Predicted boxes [left,top,right,bottom] on the full image from 0 to 1000: "
            + " ".join(map(xy_text, boxes))
            + " "
        )
    raise ValueError(name)


def evaluate(backbone, processor, locator, row, split):
    import torch

    from scripts.resolution_probe import option_ids

    image = hashlib.sha256(os.path.normpath(row["path"]).encode()).hexdigest()
    with Image.open(row["path"]) as src:
        original = src.convert("RGB")
    q, answer, kind = row["q"], row["a"], row.get("qtype") or "other"
    tok = processor.tokenizer
    labels = torch.tensor(
        tok.encode(answer, add_special_tokens=False),
        device=backbone.model.device,
        dtype=torch.long,
    )
    if not labels.numel() or tok.eos_token_id in labels.tolist():
        raise ValueError("Expected answer without EOS")
    mc = split == "sa1b_hd"
    choices = option_ids(tok, q, answer) if mc else None
    factor = backbone.factor

    def preview(budget):
        return original.resize(
            preview_size(original.size, factor, budget), Image.BICUBIC
        )

    lr = preview(BUDGET)
    scores, observations = {}, {}
    result = {
        "image": image,
        "qtype": kind,
        "original_size": original.size,
        "lr_size": lr.size,
        "answer_tokens": len(labels),
        "scores": scores,
        "observations": observations,
    }

    def score(
        name, full=lr, crops=(), text=None, rope=None, *, question=q, mapping=None
    ):
        s, obs, vec = score_view(
            backbone,
            processor,
            question,
            full,
            crops,
            text or coordinate_cue(None),
            labels,
            choices,
            rope=rope,
            observe=name in CANDIDATES,
            hidden=name == BASE,
        )
        if mapping is not None:
            s["mapping"] = mapping
        scores[name] = s
        if obs is not None:
            observations[name] = obs
        if vec is not None:
            result["hidden"] = vec

    def raster(boxes, source=original):
        size = tuple(v * factor for v in crop_grid(len(boxes)))
        return [render(source, b, size) for b in boxes]

    with torch.inference_mode():
        four, peaks, k = locator.peaks(lr, q)
        cn = four[:k]
        result.update(cn=cn, four=four, peaks=peaks)
        crops = raster(cn)
        for budget in (640, 1280, 2560):
            score(f"{budget}/single", lr if budget == 1280 else preview(budget))
        union, _ = crop_spec("cn-hr", None, cn)
        score(UNION, crops=raster(union))
        score(LOW, crops=raster(cn, lr), text=coordinate_cue(cn))
        score(HIGH, crops=crops, text=coordinate_cue(cn))

        if mc and kind == "count":
            options = dict(re.findall(r"^\(([A-Z])\)\s+(\d+)\s*$", q, re.MULTILINE))
            result.update(number=int(options[answer]), targets=row["boxes"])
            for name in ("k-only", "boxes-only"):
                score(name, question=count_text(name, cn) + q)
            ids = cue("multi-id", cn, image)
            score("real", crops=crops)
            score("real-id", crops=crops, text=ids)
            blanks = [Image.new("RGB", c.size, (128, 128, 128)) for c in crops]
            score("blank-id", crops=blanks, text=ids)
            score("blank-xy", crops=blanks, text=coordinate_cue(cn))
            bg = background(cn, row["boxes"], image)
            result["background"] = bg
            if bg:
                score("background-id", crops=raster(bg), text=ids)
            if len(four) != 4:
                raise ValueError("Cannot produce four distinct NMS peaks")
            if k == 4:
                scores["fixed4-xy"] = scores[HIGH]
                scores["fixed4-blank"] = scores["blank-xy"]
            else:
                fixed = raster(four)
                score("fixed4-xy", crops=fixed, text=coordinate_cue(four))
                score(
                    "fixed4-blank",
                    crops=[Image.new("RGB", c.size, (128, 128, 128)) for c in fixed],
                    text=coordinate_cue(four),
                )

        if mc and kind == "relpos":
            result.update(targets=row["boxes"], gt=gt_windows(row["boxes"], image))
            for source, boxes in (("cn", cn), ("gt", result["gt"])):
                local = crops if source == "cn" else raster(boxes)
                score(source + "-none", crops=local)
                order = list(range(len(boxes)))
                for style in SPATIAL:
                    key = f"{source}-{style}"
                    for name, mapping in (
                        (key, order),
                        (key + "-swap", order[1:] + order[:1]),
                    ):
                        if name != key and len(order) == 1:
                            scores[name] = scores[key]
                        elif name == "cn-xy":
                            scores[name] = dict(scores[HIGH], mapping=order)
                        else:
                            score(
                                name,
                                *spatial_input(lr, local, boxes, style, mapping),
                                mapping=mapping,
                            )
    return result
