"""E6A quality checks for matched spatial prompts, clustered by image."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import resolution6 as e6
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution3 import absolute, paired
from scripts.resolution5 import crop_grid, preview_size
from scripts.resolution_views import SAMPLES, UNION_K


def validate_row(row, split, factor):
    prefix = f"{split} row {row['index']}"
    size = row["original_size"]
    require(
        row["image"] and len(size) == 2 and min(size) > 0 and row["answer_tokens"] > 0,
        f"{prefix}: bad metadata",
    )
    lr = preview_size(size, factor, e6.BUDGET)
    n = math.prod(lr) // factor**2
    require(row["lr_size"] == list(lr) and row["lr_tokens"] == n, f"{prefix}: wrong LR")
    cn, gt = row["cn"], row["gt"]
    require(1 <= len(cn) <= UNION_K, f"{prefix}: invalid CN count")
    for l, t, r, b in cn:
        require(0 <= l < r <= 1 and 0 <= t < b <= 1, f"{prefix}: invalid predicted box")
    require(
        gt == e6.gt_windows(row["boxes"], row["image"]),
        f"{prefix}: wrong GT order or geometry",
    )
    scores = row["scores"]
    expected = {"single", *e6.CN_ARMS}
    if gt:
        expected.update(e6.GT_ARMS)
    require(set(scores) == expected, f"{prefix}: wrong arms")
    for arm, score in scores.items():
        boxes = [] if arm == "single" else gt if arm.startswith("gt-") else cn
        require(
            score["cue"] == e6.cue(arm, boxes, row["image"]),
            f"{prefix}: incorrect {arm} cue",
        )
        tokens = n + (len(boxes) * math.prod(crop_grid(len(boxes))) if boxes else 0)
        require(
            score["visual_tokens"] == tokens
            and isinstance(score["prompt_tokens"], int)
            and score["prompt_tokens"] > tokens
            and math.isfinite(score["ce"])
            and score["ce"] >= 0,
            f"{prefix}: {arm} incorrect tokens or CE",
        )
        if split == "sa1b_hd":
            margin = score["margin"]
            require(
                row["answer_tokens"] == 1
                and isinstance(score["correct"], bool)
                and math.isfinite(margin)
                and (margin == 0 or (margin > 0) == score["correct"])
                and 0 <= score["option_ce"] <= score["ce"] + 1e-5,
                f"{prefix}: {arm} invalid answer score",
            )
        else:
            require("correct" not in score, f"{prefix}: unexpected MC score")
        if arm.endswith("-swap"):
            true = scores[arm.removesuffix("-swap") + "-xy"]
            require(
                score["prompt_tokens"] == true["prompt_tokens"],
                f"{prefix}: different XY lengths",
            )
            if score["cue"] == true["cue"]:
                require(
                    score == true, f"{prefix}: identical prompts have different results"
                )


def validate(root):
    def protocol(data):
        require(data["protocol"] == e6.PROTOCOL, "Expected E6A spatial controls")
        return data["protocol"]

    return base.validate(
        root,
        row_check=validate_row,
        predicted=True,
        protocol_check=protocol,
        lr_budget=e6.BUDGET,
        split_counts=e6.COUNTS,
    )


def new_images(rows):
    seen = {r["image"] for r in rows if r["index"] < SAMPLES["full"]}
    return [r for r in rows if r["image"] not in seen]


def isolated_pair(row):
    """Two predicted windows, each containing exactly one different GT centre."""
    if len(row["gt"]) != 2 or len(row["cn"]) != 2:
        return False
    centres = [((l + r) / 2, (t + b) / 2) for l, t, r, b in row["gt"]]
    assignments = [
        tuple(l <= x <= r and t <= y <= b for x, y in centres)
        for l, t, r, b in row["cn"]
    ]
    return set(assignments) == {(True, False), (False, True)}


def report_group(label, rows, mc, brief, *, relation=False):
    print(f"  {label} n={len(rows)} images={len({r['image'] for r in rows})}")
    if not rows:
        return
    metric = "correct" if mc else "ce"

    def compare(sample, label, ref, arm):
        if not sample:
            return
        result = (
            estimate(contrast(sample, ((ref, arm),), metric))
            if brief
            else paired(sample, ref, arm, mc)
        )
        print(f"    {label:<28} {result}")

    # Every positional comparison uses exactly the same question subset.
    cn = [r for r in rows if e6.swappable(r["cn"])]
    print(f"    CN distinct K>=2 n={len(cn)}")
    for title, ref, arm in (
        ("ID vs none", "multi", "multi-id"),
        ("list vs none", "multi", "multi-list"),
        ("random vs none", "multi", "multi-random"),
        ("XY vs none", "multi", "multi-xy"),
        ("XY vs ID", "multi-id", "multi-xy"),
        ("XY vs random", "multi-random", "multi-xy"),
        ("XY vs list", "multi-list", "multi-xy"),
        ("XY vs swap", "multi-swap", "multi-xy"),
        ("XY vs single", "single", "multi-xy"),
    ):
        compare(cn, title, ref, arm)
    if not relation:
        return
    gt = [r for r in rows if len(r["gt"]) == 2 and e6.swappable(r["gt"])]
    print(f"    GT pair n={len(gt)}")
    compare(gt, "GT XY vs none", "gt-multi", "gt-multi-xy")
    compare(gt, "GT XY vs swap", "gt-multi-swap", "gt-multi-xy")
    matched = [r for r in gt if e6.swappable(r["cn"])]
    for title, group in (
        ("common", matched),
        ("1:1 centres", [r for r in matched if isolated_pair(r)]),
    ):
        print(f"    {title} n={len(group)}")
        if group:
            compare(group, "CN XY vs swap", "multi-swap", "multi-xy")
            compare(group, "GT XY vs swap", "gt-multi-swap", "gt-multi-xy")
            terms = (("gt-multi-swap", "gt-multi-xy"), ("multi-xy", "multi-swap"))
            print(
                "    GT minus CN binding gain    ",
                estimate(contrast(group, terms, metric)),
            )


def summarize(split, rows, brief=False):
    mc = split == "sa1b_hd"
    print(f"\n{split} n={len(rows)}  main gains in {'MC pp' if mc else 'CE'}")
    print(f"  K=1..4 CN: {[sum(len(r['cn']) == k for r in rows) for k in range(1, 5)]}")
    print(f"  GT sets over four omitted: {sum(not r['gt'] for r in rows)}")
    for key in ("single", *e6.CN_ARMS):
        print(f"  {key:16} {absolute(rows, key, mc)}")
    print("  All rows XY vs single", paired(rows, "single", "multi-xy", mc))
    report_group("all", rows, mc, brief)
    if mc:
        for kind in ("relpos", "count"):
            group = [r for r in rows if r["qtype"] == kind]
            report_group(kind, group, mc, brief, relation=kind == "relpos")
        if len(rows) > SAMPLES["full"]:
            for title, subset in (
                ("E5 first 400", rows[: SAMPLES["full"]]),
                ("new images", new_images(rows)),
            ):
                report_group(
                    f"relpos {title}",
                    [r for r in subset if r["qtype"] == "relpos"],
                    mc,
                    brief,
                    relation=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=SAMPLES)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    mode, results = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print(
        "E6A LR <=1280. Positive = higher MC / lower CE. Paired 95% image bootstrap intervals."
    )
    print(
        "GT diagnostics only for relpos. GT crop counts would reveal counting answers."
    )
    for split, rows in results.items():
        summarize(split, rows, args.brief)
    print(f"\nPASS {mode}: 6A both splits, matched crop grids, cues and paired scores")


if __name__ == "__main__":
    main()
