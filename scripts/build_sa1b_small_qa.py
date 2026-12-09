#!/usr/bin/env python3
"""SA-1B small-object multiple-choice QA for the learned sampler (stage 1) and joint tuning (stage 2).

Per image: noun phrases from its InternVL caption -> Grounding DINO (whole image + tiles) -> keep phrases
detected exactly once whose box is small at the LR view (<= --max_lr_side px of the ~640-token image) ->
match the SA-1B mask with the best IoU -> questions whose answers come from the pixels, V*-style:

  color   "What is the color of the {phrase}?"  4 options, answer = dominant colour of the mask pixels
  relpos  "Is the {a} on the left or right side of the {b}?"  2 options, from the box centres
  count   "How many {phrase}s are there in the image?"  4 options; a phrase detected 2..10 times, every
          instance confident and small (--tasks count)
  pick    "Which one is {colour}: the a, the b, or the c?"  3-4 single objects of distinct colours (--tasks pick)

Rows are LLaVA json with "bboxes" (one normalised x0 y0 x1 y1 per target, <= --max_targets), "bbox" (their
union) and "mc": true
(offset_conv_train.load_rows then keeps the whole prompt with its options). V* images are excluded by dHash.

  # 8 GPUs, one shard each, then merge
  python scripts/build_sa1b_small_qa.py --shard $i --shards 8 --out_dir $D
  python scripts/build_sa1b_small_qa.py --merge --out_dir $D --out $D/sa1b_small_qa.json
"""
import argparse
import colorsys
import glob
import json
import math
import os
import random
import re

import numpy as np
from PIL import Image

LR_PIXELS = 640 * 1024
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
CONFUSE = {"red": {"orange", "pink", "brown", "purple"}, "orange": {"red", "yellow", "brown"},
           "yellow": {"orange", "green"}, "green": {"yellow", "blue"}, "blue": {"green", "purple"},
           "purple": {"blue", "pink", "red"}, "pink": {"red", "purple"}, "brown": {"orange", "red", "black"},
           "black": {"gray", "brown"}, "white": {"gray"}, "gray": {"white", "black"}}
COLOR_WORDS = set(COLORS) | {"grey", "golden", "gold", "silver", "beige", "tan", "maroon", "navy", "dark", "light",
                             "colorful", "colored", "multicolored", "bright", "pale"}
DET = r"(?:a|an|the|one|two|three|four|several|some|many|another)"
STOP = {"of", "with", "on", "in", "and", "that", "which", "is", "are", "was", "were", "to", "at", "by", "from",
        "near", "behind", "under", "above", "over", "into", "while", "who", "for", "as", "its", "their", "his",
        "her", "has", "have", "can", "be", "or", "but", "this", "these", "those", "there", "it", "they"}
ABSTRACT = {"image", "scene", "picture", "photo", "photograph", "background", "foreground", "view", "left",
            "right", "side", "top", "bottom", "center", "centre", "middle", "area", "part", "front", "back",
            "distance", "setting", "atmosphere", "overall", "sense", "variety", "number", "lot", "group", "mix",
            "array", "row", "line", "edge", "corner", "space", "surface", "shot", "frame", "composition", "day",
            "time", "light", "lighting", "sky", "ground", "floor", "wall", "road", "street", "water", "grass",
            "season", "weather", "environment", "landscape", "style", "color", "colour", "shade", "mood",
            "texture", "pattern", "design", "feel", "look", "appearance", "condition", "nature", "life"}
PROMPT_TAIL = "Answer with the option's letter from the given choices directly."
OBJECTS = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "boat", "traffic light", "fire hydrant",
           "stop sign", "bench", "bird", "cat", "dog", "horse", "backpack", "umbrella", "handbag", "suitcase",
           "kite", "ball", "bottle", "cup", "chair", "potted plant", "clock", "vase", "flag", "sign", "lamp",
           "street light", "trash can", "mailbox", "hat", "helmet", "glove", "shoe", "bag", "box", "basket",
           "bucket", "tire", "balloon", "flower", "statue", "scooter", "cone", "barrel",
           "phone", "camera", "book", "bowl", "plate", "kayak", "surfboard", "skateboard", "cart", "tent"]


def noun_phrases(caption, k):
    out, seen = [], set()
    for m in re.finditer(DET + r"\s+([a-z][a-z\-]*(?:\s+[a-z][a-z\-]*){0,3})", caption.lower()):
        words = []
        for w in m.group(1).split():
            if w in STOP:
                break
            words.append(w)
        while words and (words[-1] in ABSTRACT or words[-1].endswith(("ing", "ly"))
                         or (len(words) > 1 and len(words[-1]) >= 6 and words[-1].endswith("ed"))):
            words.pop()
        if not words or len(words) > 3 or words[-1] in ABSTRACT or len(words[-1]) < 3:
            continue
        p = " ".join(words)
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= k:
            break
    return out


def rle_counts(s):
    cnts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def rle_mask(seg):
    h, w = seg["size"]
    c = seg["counts"]
    cnts = rle_counts(c) if isinstance(c, str) else list(c)
    vals = np.zeros(len(cnts), np.uint8)
    vals[1::2] = 1
    return np.repeat(vals, cnts)[: h * w].reshape(w, h).T


def color_name(rgb):
    out = []
    for r, g, b in rgb:
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        h *= 360
        if v < 0.2:
            out.append("black")
        elif s < 0.15:
            out.append("white" if v > 0.8 else ("black" if v < 0.3 else "gray"))
        elif h < 15 or h >= 340:
            out.append("red")
        elif h < 45:
            out.append("brown" if v < 0.6 else "orange")
        elif h < 70:
            out.append("yellow")
        elif h < 165:
            out.append("green")
        elif h < 255:
            out.append("blue")
        elif h < 290:
            out.append("purple")
        else:
            out.append("pink")
    return out


def dhash(img):
    g = img.convert("L")
    g.thumbnail((256, 256))
    a = np.asarray(g.resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return int("".join("1" if v else "0" for v in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def vstar_hashes(root):
    root = os.path.expanduser(root)
    hs = []
    for line in open(os.path.join(root, "test_questions.jsonl")):
        hs.append(dhash(Image.open(os.path.join(root, json.loads(line)["image"]))))
    return hs


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def same_obj(a, b):
    """Same detection seen from the whole image and from overlapping tiles: high IoU, or one box mostly inside
    the other (a tile cuts the object)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iou(a, b) > 0.5 or ix * iy > 0.6 * max(small, 1e-9)


def tiles_of(W, H, tile, overlap):
    if tile <= 0 or (W <= tile and H <= tile):
        return [(0, 0, W, H)]
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(W - tile, 0) + 1, step))
    ys = list(range(0, max(H - tile, 0) + 1, step))
    if xs[-1] + tile < W:
        xs.append(W - tile)
    if ys[-1] + tile < H:
        ys.append(H - tile)
    return [(0, 0, W, H)] + [(x, y, min(x + tile, W), min(y + tile, H)) for y in ys for x in xs]


def label_to_phrase(label, phrases):
    label = label.strip().lower()
    hits = [p for p in phrases if p == label]
    if not hits:
        hits = [p for p in phrases if label and (label in p or p in label)]
    return hits[0] if len(hits) == 1 else None


def detect(model, processor, img, phrases, device, thr, text_thr):
    import torch
    text = " . ".join(phrases) + " ."
    inp = processor(images=img, text=text, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**inp)
    kw = dict(text_threshold=text_thr, target_sizes=[(img.height, img.width)])
    try:
        res = processor.post_process_grounded_object_detection(out, inp["input_ids"], threshold=thr, **kw)[0]
    except TypeError:
        res = processor.post_process_grounded_object_detection(out, inp["input_ids"], box_threshold=thr, **kw)[0]
    labels = res.get("text_labels", res.get("labels"))
    return [(float(s), [float(v) for v in b], str(l))
            for s, b, l in zip(res["scores"].tolist(), res["boxes"].tolist(), labels)]


def plural(phrase):
    *head, w = phrase.split()
    irregular = {"person": "people", "man": "men", "woman": "women", "child": "children", "foot": "feet",
                 "mouse": "mice", "sheep": "sheep", "fish": "fish", "glasses": "glasses"}
    if w in irregular:
        w = irregular[w]
    elif w.endswith(("s", "x", "z", "ch", "sh")):
        w += "es"
    elif w.endswith("y") and w[-2:-1] not in "aeiou":
        w = w[:-1] + "ies"
    else:
        w += "s"
    return " ".join(head + [w])


def mc(question, options, gt, rng):
    opts = list(options)
    rng.shuffle(opts)
    letters = "ABCD"[: len(opts)]
    body = "\n".join(f"({c}) {o}" for c, o in zip(letters, opts))
    return f"{question}\n{body}\n{PROMPT_TAIL}", letters[opts.index(gt)]


def build_shard(args):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    rng = random.Random(args.seed * 1000 + args.shard)
    data = json.load(open(os.path.expanduser(args.caption_json)))
    random.Random(args.seed).shuffle(data)
    data = data[: args.n_images][args.shard:: args.shards]
    vh = vstar_hashes(args.vstar_root) if args.vstar_root else []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.gdino)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino).to(device).eval()
    root = os.path.expanduser(args.image_root)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"shard_{args.shard}.jsonl")
    done = set()
    if os.path.isfile(out_path):
        for line in open(out_path):
            done.add(json.loads(line)["image"])
    fout = open(out_path, "a")
    stats = {"img": 0, "skip_vstar": 0, "no_mask": 0, "no_np": 0, "raw": 0, "mapped": 0, "multi": 0, "low": 0,
             "big": 0, "tiny": 0, "small": 0, "no_mask_match": 0, "targets": 0, "color": 0, "relpos": 0,
             "count": 0, "pick": 0, "labels": []}
    tasks = set(args.tasks.split(","))
    for n, s in enumerate(data):
        im = s.get("image")
        im = im[0] if isinstance(im, list) else im
        conv = s.get("conversations") or []
        if not im or len(conv) < 2 or im in done:
            continue
        path = os.path.join(root, im)
        side = os.path.splitext(path)[0] + ".json"
        if not (os.path.isfile(path) and os.path.isfile(side)):
            stats["no_mask"] += 1
            continue
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue
        stats["img"] += 1
        if vh:
            h = dhash(img)
            if min(bin(h ^ v).count("1") for v in vh) <= 8:
                stats["skip_vstar"] += 1
                continue
        phrases = []
        if args.vocab in ("caption", "both"):
            phrases += noun_phrases(str(conv[1].get("value", "")), args.max_phrases)
        if args.vocab in ("objects", "both"):
            phrases += [o for o in OBJECTS if o not in phrases]
        if not phrases:
            stats["no_np"] += 1
            continue
        chunks = [phrases[i:i + args.chunk] for i in range(0, len(phrases), args.chunk)]
        W, H = img.size
        dets = []
        for (x0, y0, x1, y1) in tiles_of(W, H, args.tile, 0.2):
            crop = img if (x0, y0, x1, y1) == (0, 0, W, H) else img.crop((x0, y0, x1, y1))
            for ch in chunks:
                for sc, b, lab in detect(model, processor, crop, ch, device, args.thr, args.text_thr):
                    stats["raw"] += 1
                    if len(stats["labels"]) < 12:
                        stats["labels"].append(str(lab))
                    p = label_to_phrase(lab, ch)
                    if p:
                        dets.append((sc, [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], p))
        stats["mapped"] += len(dets)
        dets.sort(key=lambda d: -d[0])
        keep = []
        for d in dets:
            if all(not (d[2] == k[2] and same_obj(d[1], k[1])) for k in keep):
                keep.append(d)
        s_lr = math.sqrt(min(1.0, LR_PIXELS / float(W * H)))
        small = lambda b: args.min_lr_side <= max(b[2] - b[0], b[3] - b[1]) * s_lr <= args.max_lr_side
        per = {}
        for d in keep:
            per.setdefault(d[2], []).append(d)
        cands, groups = [], []
        for p, ds in per.items():
            if ds[0][0] < args.min_score:
                stats["low"] += 1
                continue
            if any(d[0] >= args.unique_ratio * ds[0][0] for d in ds[1:]):
                stats["multi"] += 1
                # count: every instance confident (>= unique_ratio x the top), none in the unsure
                # band below, all small, 2..max_targets of them
                inst = [d for d in ds if d[0] >= args.unique_ratio * ds[0][0]]
                if ("count" in tasks and 2 <= len(inst) <= args.max_targets
                        and not any(args.count_gap * ds[0][0] <= d[0] < args.unique_ratio * ds[0][0] for d in ds)
                        and all(small(d[1]) for d in inst)):
                    groups.append((p, [d[1] for d in inst]))
                continue
            b = ds[0][1]
            if small(b):
                cands.append((p, b))
            else:
                side_lr = max(b[2] - b[0], b[3] - b[1]) * s_lr
                stats["big" if side_lr > args.max_lr_side else "tiny"] += 1
        if not cands and not groups:
            continue
        stats["small"] += len(cands)
        ann = json.load(open(side))
        iw, ih = ann.get("image", {}).get("width", W), ann.get("image", {}).get("height", H)
        sx, sy = iw / W, ih / H
        img_m = img if (iw, ih) == (W, H) else img.resize((iw, ih))

        def match(b):
            """Best SA-1B mask for detector box b (image px) -> (annotation, normalised xyxy), or
            (None, the detector box normalised)."""
            bb = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
            best, bi = None, 0.0
            inner, ia = None, 0.0
            barea = max((bb[2] - bb[0]) * (bb[3] - bb[1]), 1e-9)
            for a in ann.get("annotations", []):
                x, y, w, h = a["bbox"]
                mb = [x, y, x + w, y + h]
                v = iou(bb, mb)
                if v > bi:
                    best, bi = a, v
                ix = max(0.0, min(bb[2], mb[2]) - max(bb[0], mb[0]))
                iy = max(0.0, min(bb[3], mb[3]) - max(bb[1], mb[1]))
                if ix * iy >= 0.9 * max(w * h, 1e-9) and w * h >= args.min_mask_cover * barea and w * h > ia:
                    inner, ia = a, w * h
            if (best is None or bi < args.min_mask_iou) and inner is not None:
                best, bi = inner, args.min_mask_iou
            if best is None or bi < args.min_mask_iou:
                return None, [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
            x, y, w, h = best["bbox"]
            return best, [x / iw, y / ih, (x + w) / iw, (y + h) / ih]

        rows, targets = [], []                     # targets: (phrase, box, colour or None)
        for p, b in cands:
            best, tb = match(b)
            if best is None:
                stats["no_mask_match"] += 1
                targets.append((p, tb, None))
                continue
            stats["targets"] += 1
            colour = None
            if not (set(p.split()) & COLOR_WORDS):
                x, y, w, h = best["bbox"]
                m = rle_mask(best["segmentation"])
                x0, y0 = int(x), int(y)
                x1, y1 = max(int(math.ceil(x + w)), x0 + 1), max(int(math.ceil(y + h)), y0 + 1)
                sub = m[y0:y1, x0:x1].astype(bool)
                if sub.sum() >= 30:
                    pix = np.asarray(img_m.crop((x0, y0, x1, y1)), dtype=np.uint8)[sub]
                    names = color_name(pix[:: max(1, len(pix) // 2000)])
                    top = max(set(names), key=names.count)
                    if names.count(top) / len(names) >= args.color_frac:
                        colour = top
                        if "color" in tasks:
                            pool = [c for c in COLORS if c != top and c not in CONFUSE[top]]
                            q, a = mc(f"What is the color of the {p}?", [top] + rng.sample(pool, 3), top, rng)
                            rows.append({"q": q, "a": a, "boxes": [tb], "qtype": "color", "phrase": p})
            targets.append((p, tb, colour))
        rows = [r for r in rows if r["qtype"] != "color"] + rng.sample(
            [r for r in rows if r["qtype"] == "color"], min(2, sum(r["qtype"] == "color" for r in rows)))
        pairs = [(t1, t2) for i, t1 in enumerate(targets) for t2 in targets[i + 1:]
                 if abs((t1[1][0] + t1[1][2]) - (t2[1][0] + t2[1][2])) / 2 > args.relpos_sep]
        if "relpos" in tasks and pairs:
            (pa, ba, _), (pb, bb2, _) = rng.choice(pairs)
            if rng.random() < 0.5:
                (pa, ba), (pb, bb2) = (pb, bb2), (pa, ba)
            gt = "left" if (ba[0] + ba[2]) < (bb2[0] + bb2[2]) else "right"
            q, a = mc(f"Is the {pa} on the left or right side of the {pb}?", ["left", "right"], gt, rng)
            rows.append({"q": q, "a": a, "boxes": [ba, bb2], "qtype": "relpos", "phrase": f"{pa} | {pb}"})
        if groups:                                 # count: every instance is a target
            p, bs = rng.choice(groups)
            n = len(bs)
            opts = [str(n)] + [str(v) for v in rng.sample([v for v in range(max(1, n - 3), n + 4) if v != n], 3)]
            q, a = mc(f"How many {plural(p)} are there in the image?", opts, str(n), rng)
            rows.append({"q": q, "a": a, "boxes": [match(b)[1] for b in bs], "qtype": "count", "phrase": p})
        # pick: 3-4 single objects of distinct, not confusable colours; the question names them all
        chosen = []
        if "pick" in tasks:
            coloured = [t for t in targets if t[2]]
            rng.shuffle(coloured)
            for t in coloured:
                if all(t[2] != c[2] and t[2] not in CONFUSE[c[2]] for c in chosen):
                    chosen.append(t)
                if len(chosen) == 4:
                    break
        if len(chosen) >= 3:
            gt = rng.choice(chosen)
            names = [f"the {t[0]}" for t in chosen]
            listed = ", ".join(names[:-1]) + f", or {names[-1]}"
            q, a = mc(f"Which one is {gt[2]}: {listed}?", [t[0] for t in chosen], gt[0], rng)
            rows.append({"q": q, "a": a, "boxes": [t[1] for t in chosen], "qtype": "pick",
                         "phrase": " | ".join(t[0] for t in chosen)})
        for r in rows:
            stats[r["qtype"]] += 1
            bs = r["boxes"][:args.max_targets]
            u = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
            fout.write(json.dumps({"image": im, "conversations": [
                {"from": "human", "value": "<image>\n" + r["q"]}, {"from": "gpt", "value": r["a"]}],
                "bbox": [round(v, 5) for v in u], "bboxes": [[round(v, 5) for v in b] for b in bs],
                "mc": True, "qtype": r["qtype"], "phrase": r["phrase"], "src": "sa1b_small"}) + "\n")
        fout.flush()
        if n % 200 == 0:
            print(f"[sa1b_qa] shard {args.shard}: {n}/{len(data)} {stats}", flush=True)
    print(f"[sa1b_qa] shard {args.shard} done: {stats}", flush=True)


def merge(args):
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out_dir, "shard_*.jsonl"))):
        rows += [json.loads(line) for line in open(f)]
    random.Random(args.seed).shuffle(rows)
    if args.eval_out:                              # split by image: no eval image is seen in training
        ims = sorted({r["image"] for r in rows})
        random.Random(args.seed + 1).shuffle(ims)
        held = set(ims[:args.eval_images])
        ev = [r for r in rows if r["image"] in held]
        rows = [r for r in rows if r["image"] not in held]
        json.dump(ev, open(os.path.expanduser(args.eval_out), "w"))
        print(f"[sa1b_qa] eval: {len(ev)} rows from {len(held)} images -> {args.eval_out}")
    json.dump(rows, open(os.path.expanduser(args.out), "w"))
    by = {}
    for r in rows:
        by[r["qtype"]] = by.get(r["qtype"], 0) + 1
    letters = {}
    for r in rows:
        letters[r["conversations"][1]["value"]] = letters.get(r["conversations"][1]["value"], 0) + 1
    print(f"[sa1b_qa] {len(rows)} rows from {len({r['image'] for r in rows})} images -> {args.out}; "
          f"{by}; answers {dict(sorted(letters.items()))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caption_json", default="/data/oss_bucket_0/wangziyi/models_data/sft_data/llava_sa1b_caption_pretrain.json")
    ap.add_argument("--image_root", default="~/sft_data/train_split")
    ap.add_argument("--vstar_root", default="~/data/vstar_bench", help="'' to skip the V* exclusion")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--n_images", type=int, default=60000, help="images considered over all shards")
    ap.add_argument("--max_phrases", type=int, default=16)
    ap.add_argument("--vocab", choices=["objects", "caption", "both"], default="objects",
                    help="detector prompts: the built-in small-object list, the caption's noun phrases, or both")
    ap.add_argument("--chunk", type=int, default=20, help="phrases per detector prompt")
    ap.add_argument("--tile", type=int, default=1024, help="also detect on tiles of this side (0 = whole only)")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--text_thr", type=float, default=0.25)
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--min_lr_side", type=float, default=6.0)
    ap.add_argument("--max_lr_side", type=float, default=32.0, help="box side in px at the 640-token LR view")
    ap.add_argument("--unique_ratio", type=float, default=0.7,
                    help="a phrase is unambiguous when every other detection of it scores < this x the top one")
    ap.add_argument("--min_mask_iou", type=float, default=0.3)
    ap.add_argument("--min_mask_cover", type=float, default=0.3,
                    help="no IoU match: the largest mask >= 90%% inside the box covering >= this of the box")
    ap.add_argument("--color_frac", type=float, default=0.5)
    ap.add_argument("--relpos_sep", type=float, default=0.08, help="min |centre x| gap, image-width fraction")
    ap.add_argument("--tasks", default="color,relpos", help="comma list of color, relpos, count, pick")
    ap.add_argument("--max_targets", type=int, default=10, help="boxes per row (count: max instances)")
    ap.add_argument("--count_gap", type=float, default=0.5,
                    help="count: no detection of the phrase may score in [this, unique_ratio) x the top one")
    ap.add_argument("--eval_out", default=None, help="merge: also write an eval json of --eval_images images")
    ap.add_argument("--eval_images", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.merge:
        merge(args)
    else:
        build_shard(args)


if __name__ == "__main__":
    main()
