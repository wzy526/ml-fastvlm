"""Experiments 2–8. Does reading original pixels help at fixed geometry and cost?

E2–4 use one unpadded prefill per condition. All two-image inputs share a single prompt,
native M-RoPE grid and LR embedding. Only the second visual token block changes.

The second view is stretched to 20 x 20 tokens, including the full-frame controls.
HR means pixels from the original file, which may itself be low-resolution.
The single-image reference has no hint or repeated question. Its comparison
with a two-image prompt includes the effect of extra tokens and instructions.
Boxes choose the oracle view offline. E5 and E6A include explicit position arms.
--locators adds E3 predicted crops and a source-resolution sweep in place of E2 controls.
--factorial replaces the sweep with E4 paired centre and extent interventions.
--lr-sweep runs E5, including independent multi-crop and first-token benchmarks.
--spatial-cues runs E6A, quality only, with the same ordered crops across text controls.
--quality-seven runs E7A/B/C with shared frozen views and prompt-only observations.
--fixed-four runs E8B shared four-window quality controls and a count reserve.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ldat_eval.backbone import load_backbone
from scripts.offset_conv_train import load_rows
from scripts.resolution_geometry import factorial_windows, score_factorial
from scripts.resolution_views import (
    GRID,
    LR_BUDGET,
    SAMPLES,
    SPLITS,
    make_views,
    score_sweep,
    windows,
)


def held_rows(path, image_root, split, count):
    # Match intrinsic.sh's max_train=1, seed=0 and held_from_train exactly.
    n = len(json.loads(Path(path).read_text()))
    held = min(3000, n * (9 if split == "sa1b_hd" else 8) // 10)
    rows = load_rows(path, image_root, cap=held + 1, seed=0)
    if len(rows) != held + 1 or count > held:
        raise ValueError(f"{split}: cannot recover {count} questions in experiment 1 order")
    return rows[1 : 1 + count]


def option_ids(tokenizer, question, answer):
    """SA-1B uses (A), (B), ... on separate lines and a one-letter answer."""
    letters = re.findall(r"^\(([A-Z])\)\s+", question, re.MULTILINE)
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
    if (
        len(ids) < 2
        or answer not in letters
        or any(len(x) != 1 for x in ids)
        or len({x[0] for x in ids}) != len(ids)
    ):
        raise ValueError(f"Invalid SA-1B options or letter tokenization: {letters}")
    return [x[0] for x in ids]


def answer_score(logits, labels, choices):
    if logits.shape[0] != labels.numel():
        raise ValueError("Expected exactly one prediction per answer token")
    score = {"ce": F.cross_entropy(logits.float(), labels).item()}
    if choices is not None:
        options = logits[0, choices].float()
        gt = choices.index(labels[0].item())
        others = torch.cat((options[:gt], options[gt + 1 :]))
        score["correct"] = options.argmax().item() == gt
        score["option_ce"] = -options.log_softmax(-1)[gt].item()
        score["margin"] = (options[gt] - others.max()).item()
    return score


@torch.inference_mode()
def evaluate(backbone, processor, row, split, grid=GRID, locators=None, factorial=False):
    from llava.model.where_dat import WHERE_HINT

    model, tok = backbone.model, processor.tokenizer
    device = model.device
    with Image.open(row["path"]) as src:
        original = src.convert("RGB")
    ip = processor.image_processor
    thw = ip(images=[original], return_tensors="pt")["image_grid_thw"][0]
    frames, h, w = thw.tolist()
    merge = backbone.merge_size
    lr_tokens = h * w // merge**2
    if frames != 1 or h % merge or w % merge or not 0 < lr_tokens <= LR_BUDGET:
        raise ValueError(f"Unexpected LR grid {thw.tolist()} for the {LR_BUDGET}-token budget")
    lr = original.resize((w * backbone.patch_size, h * backbone.patch_size), Image.BICUBIC)
    predicted = locators(lr, row["q"]) if locators is not None else None
    target, wrong = windows(row["boxes"])
    side = grid * backbone.factor
    grid_thw = [1, grid * merge, grid * merge]
    question, answer = row["q"], row["a"]
    labels = torch.tensor(tok.encode(answer, add_special_tokens=False), device=device, dtype=torch.long)
    if not labels.numel() or tok.eos_token_id in labels.tolist():
        raise ValueError("Expected nonempty answer content without EOS")
    choices = option_ids(tok, question, answer) if split == "sa1b_hd" else None

    def prompt(second=None):
        images = [lr]
        q = {"type": "text", "text": question}
        content = [{"type": "image", "image": lr}, q]
        if second is not None:
            images.append(second)
            content.extend([{"type": "text", "text": WHERE_HINT}, {"type": "image", "image": second}, q])
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = processor(text=[text], images=images, return_tensors="pt")
        expected = [thw.tolist()] + ([] if second is None else [grid_thw])
        if enc["image_grid_thw"].tolist() != expected:
            raise ValueError(f"Processor changed image grids: {enc['image_grid_thw']} vs {expected}")
        # Teacher forcing: last prompt logit predicts answer[0]. No template or EOS labels.
        ids = torch.cat([enc["input_ids"].to(device), labels[None, :-1]], dim=1)
        mm = (ids == model.config.image_token_id).long()
        positions, delta = backbone.rope_index(ids, mm, enc["image_grid_thw"].to(device))
        slots = mm[0].nonzero().flatten()
        if slots.numel() != lr_tokens + (0 if second is None else grid**2):
            raise ValueError("Unexpected number of image tokens")
        return enc, model.get_input_embeddings()(ids), mm, positions, delta, slots

    single = prompt()
    enc = single[0]
    lr_emb = backbone.visual_tokens(enc["pixel_values"].to(device), enc["image_grid_thw"].to(device))

    def score(prepared, extra=None):
        _, emb, mm, positions, delta, slots = prepared
        emb = emb.clone()
        emb[0, slots[:lr_tokens]] = lr_emb.to(emb.dtype)
        if extra is not None:
            image = ip(images=[extra], return_tensors="pt")
            if image["image_grid_thw"].tolist() != [grid_thw]:
                raise ValueError("Second view changed resolution")
            feat = backbone.visual_tokens(
                image["pixel_values"].to(device), image["image_grid_thw"].to(device)
            )
            emb[0, slots[lr_tokens:]] = feat.to(emb.dtype)
        model.model.rope_deltas = delta
        out = backbone.forward(
            inputs_embeds=emb,
            position_ids=positions,
            mm_token_type_ids=mm,
            use_cache=False,
            return_dict=True,
            logits_to_keep=labels.numel(),
        )
        return answer_score(out.logits[0], labels, choices)

    scores = {"LR-only": score(single)}
    if locators is None:
        views = make_views(lr, original, target, wrong, side)
        paired = prompt(views["LR-Global"])
        scores.update({name: score(paired, view) for name, view in views.items()})
        geometry = {"wrong": wrong}
    else:
        # Only grid geometry is used from the placeholder. score() replaces every image slot.
        paired = prompt(Image.new("RGB", (side, side)))

        def score_view(view):
            return score(paired, view)

        if factorial:
            arms, _, _ = factorial_windows(target, predicted["cn_union"])
            scores.update(score_factorial(lr, original, side, arms, score_view))
            geometry = {"predicted": predicted, "arms": arms}
        else:
            sweep, sizes = score_sweep(lr, original, backbone.factor, side, target, predicted, score_view)
            scores.update(sweep)
            geometry = {"predicted": predicted, "sources": sizes}
    return {
        "image": hashlib.sha256(os.path.normpath(row["path"]).encode()).hexdigest(),
        "qtype": row.get("qtype") or "other",
        "boxes": row["boxes"],
        "target": target,
        **geometry,
        "original_size": original.size,
        "lr_size": lr.size,
        "lr_tokens": lr_tokens,
        "second_tokens": grid**2,
        "answer_tokens": labels.numel(),
        "scores": scores,
    }


def main():
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "image_root", "out", *SPLITS):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=SAMPLES, required=True)
    parser.add_argument("--locators", nargs=2, metavar=("WHERE", "CENTERNET"))
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--factorial", action="store_true")
    controls.add_argument("--lr-sweep", action="store_true")
    controls.add_argument("--spatial-cues", action="store_true")
    controls.add_argument("--quality-seven", action="store_true")
    controls.add_argument("--fixed-four", action="store_true")
    args = parser.parse_args()
    if (args.factorial or args.lr_sweep or args.spatial_cues or args.quality_seven or args.fixed_four) and not args.locators:
        parser.error("E4, E5, E6A, E7 and E8B require --locators")
    rank, world, local = (
        int(os.environ.get(key, default))
        for key, default in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0))
    )
    torch.cuda.set_device(local)
    torch.manual_seed(0)
    print(f"rank={rank}/{world} loading {args.model} on {torch.cuda.get_device_name(local)}", flush=True)
    backbone = load_backbone(str(args.model), "qwen3_5", device=f"cuda:{local}")
    backbone.model.requires_grad_(False)
    area = backbone.factor**2
    cap = LR_BUDGET
    if args.fixed_four:
        from scripts import resolution8

        cap = resolution8.BUDGET
    elif args.quality_seven:
        from scripts import resolution7

        cap = 2560
    elif args.lr_sweep:
        from scripts import resolution5

        cap = max(resolution5.BUDGETS) + GRID**2
    elif args.spatial_cues:
        from scripts import resolution6

        cap = resolution6.BUDGET
    processor = AutoProcessor.from_pretrained(str(args.model), min_pixels=area, max_pixels=cap * area)
    locators = None
    if args.locators:
        from scripts.resolution_locators import Locators

        locators = Locators(backbone, processor, *args.locators)
    report = {
        "mode": args.mode,
        "model": str(args.model),
        "rank": rank,
        "world": world,
        "seed": 0,
        "factor": backbone.factor,
        "lr_budget": LR_BUDGET,
        "grid": GRID,
        "splits": {},
    }
    if locators is not None:
        report["locators"] = args.locators
    if args.fixed_four:
        report.update(lr_budget=cap, protocol=resolution8.PROTOCOL)
        print(f"E8B {report['protocol']}", flush=True)
    elif args.quality_seven:
        report.update(lr_budget=resolution7.BUDGET, protocol=resolution7.PROTOCOL)
        print(f"E7 {report['protocol']}", flush=True)
    elif args.lr_sweep:
        report.update(lr_budget=list(resolution5.BUDGETS), protocol=resolution5.protocol(args.mode),
                      gpu=torch.cuda.get_device_name(local))
        print(f"E5 {report['protocol']}", flush=True)
    elif args.spatial_cues:
        report.update(lr_budget=cap, protocol=resolution6.PROTOCOL)
        print(f"E6A {report['protocol']} LR <= {cap}", flush=True)
    for split in SPLITS:
        count = resolution6.COUNTS[args.mode][split] if args.spatial_cues else SAMPLES[args.mode]
        if args.fixed_four:
            count = resolution8.COUNTS["full"][split]
        elif args.quality_seven:
            count = resolution7.COUNTS["full"][split]
        data = held_rows(getattr(args, split), str(args.image_root), split, count)
        if args.fixed_four:
            data, reserve = resolution8.prepare(data, split, args.mode, getattr(args, split), str(args.image_root))
            if split == "sa1b_hd":
                report["reserve"] = reserve
        elif args.quality_seven:
            data = resolution7.cohort(data, split, args.mode)
        records = []
        for i in range(rank, len(data), world):
            try:
                if args.quality_seven or args.fixed_four:
                    source_index, row = data[i]
                    worker = resolution8 if args.fixed_four else resolution7
                    result = worker.evaluate(backbone, processor, locators, row, split)
                    result["source_index"] = source_index
                elif args.spatial_cues:
                    result = resolution6.evaluate(backbone, processor, locators, data[i], split)
                elif args.lr_sweep:
                    result = resolution5.evaluate(
                        backbone, processor, locators, data[i], split, args.mode, i, warmup=not records
                    )
                else:
                    result = evaluate(
                        backbone, processor, data[i], split, locators=locators, factorial=args.factorial
                    )
                records.append(dict(index=i, **result))
            except Exception as exc:
                raise RuntimeError(f"{split} index={i}, rank={rank}: {exc}") from exc
            if len(records) == 1 or len(records) % 10 == 0 or i + world >= len(data):
                print(f"rank={rank} {split} {len(records)}/{len(data[rank::world])}", flush=True)
        report["splits"][split] = records
    dest = args.out / f"rank-{rank}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    main()
