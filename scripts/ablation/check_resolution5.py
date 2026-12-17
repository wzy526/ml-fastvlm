"""E5. Validate score and TTFT shards, then compare paired views by question."""

import argparse
import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution3 import absolute, paired
from scripts.resolution5 import (
    ARMS,
    BUDGETS,
    TIMED,
    TIMING,
    crop_grid,
    preview_size,
    protocol,
    xy_text,
)
from scripts.resolution_views import GRID, SAMPLES, UNION_K, windows


def validate_row(row, split, factor, mode):
    prefix = f"{split} row {row['index']}"
    size = row["original_size"]
    require(
        len(size) == 2 and min(size) > 0 and row["image"] and row["answer_tokens"] > 0,
        f"{prefix}: invalid metadata",
    )
    require(row["target"] == list(windows(row["boxes"])[0]), f"{prefix}: incorrect oracle")
    keys = set(map(str, BUDGETS))
    require(set(row["levels"]) == keys, f"{prefix}: missing LR levels")
    n, repeats = TIMING[mode]
    require(
        set(row["ms"]) == (keys if row["index"] < n else set()),
        f"{prefix}: timing cohort",
    )
    for budget in BUDGETS:
        level = row["levels"][str(budget)]
        w, h = preview_size(size, factor, budget)
        expected = w * h // factor**2
        require(
            level["lr_size"] == [w, h] and level["lr_tokens"] == expected,
            f"{prefix}: LR grid",
        )
        boxes, scores = level["boxes"], level["scores"]
        require(
            1 <= len(boxes) <= UNION_K and set(scores) == set(ARMS),
            f"{prefix}: arms or peaks",
        )
        for l, t, r, b in boxes:
            require(0 <= l < r <= 1 and 0 <= t < b <= 1, f"{prefix}: bad predicted window")
        global_size = preview_size(size, factor, budget + GRID**2)
        labels = [xy_text(box) for box in boxes]
        positions = {
            "cn-xy": [xy_text(windows(boxes)[0])],
            "multi-xy": labels,
            "multi-xy-lr": labels,
            "multi-swap": labels[1:] + labels[:1],
        }
        for arm, score in scores.items():
            require(score.get("xy") == positions.get(arm), f"{prefix}: {arm} incorrect position text")
            tokens = expected
            if arm == "global":
                tokens = math.prod(global_size) // factor**2
            elif arm != "single":
                k = len(boxes) if arm.startswith("multi") else 1
                tokens += k * math.prod(crop_grid(k))
            require(
                score["visual_tokens"] == tokens
                and isinstance(score["prompt_tokens"], int)
                and score["prompt_tokens"] > tokens
                and math.isfinite(score["ce"])
                and score["ce"] >= 0,
                f"{prefix}: {budget}/{arm} tokens or CE",
            )
            if split == "sa1b_hd":
                margin, option = score["margin"], score["option_ce"]
                require(
                    row["answer_tokens"] == 1
                    and isinstance(score["correct"], bool)
                    and math.isfinite(margin)
                    and (margin == 0 or (margin > 0) == score["correct"])
                    and 0 <= option <= score["ce"] + 1e-5,
                    f"{prefix}: {arm} MC diagnostics",
                )
            else:
                require("correct" not in score, f"{prefix}: unexpected letter prediction")
        for a, b in (
            ("gt-lr", "gt-hr"),
            ("cn-lr", "cn-hr"),
            ("multi-lr", "multi"),
            ("multi-xy-lr", "multi-xy"),
            ("multi-xy", "multi-swap"),
        ):
            require(
                scores[a]["prompt_tokens"] == scores[b]["prompt_tokens"],
                f"{prefix}: {a}/{b} lengths",
            )
        if len(boxes) == 1:
            require(
                scores["multi"] == scores["cn-hr"]
                and scores["multi-xy"] == scores["cn-xy"] == scores["multi-swap"],
                f"{prefix}: one-box mismatch",
            )
        if row["index"] < n:
            times = row["ms"][str(budget)]
            require(set(times) == set(TIMED), f"{prefix}: missing benchmark arms")
            for arm, values in times.items():
                require(
                    len(values) == repeats and all(math.isfinite(t) and t > 0 for t in values),
                    f"{prefix}: bad {arm} measurements",
                )


def validate(root):
    mode = (root / "mode").read_text().strip()

    def config(data):
        require(
            data["protocol"] == protocol(mode) and data["gpu"],
            "Invalid E5 timing or budget settings",
        )
        return data["gpu"]

    def check(row, split, factor):
        validate_row(row, split, factor, mode)

    return base.validate(
        root, row_check=check, predicted=True, protocol_check=config, lr_budget=list(BUDGETS)
    )


def strict(row):
    sizes = [row["levels"][str(b)]["lr_size"] for b in BUDGETS] + [row["original_size"]]
    return all(a[0] < b[0] and a[1] < b[1] for a, b in pairwise(sizes))


def gain_change(rows, budget, a, b, metric):
    """Gain of b over a at B minus that at 640, paired before bootstrap."""
    return contrast(rows, ((f"{budget}/{a}", f"{budget}/{b}"), (f"640/{b}", f"640/{a}")), metric)


def effects(rows, terms, mc):
    line = "CE " + estimate(contrast(rows, terms))
    if mc:
        line += " MC pp " + estimate(contrast(rows, terms, "correct"))
    return line


def flattened(rows):
    return [
        {
            "image": r["image"],
            "scores": {
                f"{b}/{m}": score for b, level in r["levels"].items() for m, score in level["scores"].items()
            },
        }
        for r in rows
    ]


def sweep(rows, mc, label):
    print(f"  {label} n={len(rows)} images={len({r['image'] for r in rows})}")
    if not rows:
        return
    flat = flattened(rows)
    for b in BUDGETS:
        groups = [r["levels"][str(b)] for r in rows]
        print(
            f"  B={b} actual LR={mean(g['lr_tokens'] for g in groups):.1f}"
            f"  mean crops={mean(len(g['boxes']) for g in groups):.2f}"
            f"  {absolute(flat, f'{b}/single', mc)}"
        )
        if b != 640:
            print("    single vs 640", paired(flat, "640/single", f"{b}/single", mc))
        for method, lr, hr in (
            ("GT", "gt-lr", "gt-hr"),
            ("CN", "cn-lr", "cn-hr"),
            ("Multi+XY", "multi-xy-lr", "multi-xy"),
        ):
            for name, ref in (
                ("total", "single"),
                ("detail", lr),
                ("vs global+400", "global"),
            ):
                line = paired(flat, f"{b}/{ref}", f"{b}/{hr}", mc)
                if b != 640 and ref != "global":
                    delta = estimate(gain_change(flat, b, ref, hr, "ce"))
                    if mc:
                        delta += " MC pp " + estimate(gain_change(flat, b, ref, hr, "correct"))
                    line += " | gain change vs 640 CE " + delta
                print(f"    {method} {name}: {line}")


def cross(rows, mc, label):
    print(f"    {label} n={len(rows)}")
    if not rows:
        return
    for a, b in (
        ("cn-hr", "cn-xy"),
        ("cn-hr", "multi"),
        ("multi", "multi-xy"),
        ("cn-xy", "multi-xy"),
        ("multi-swap", "multi-xy"),
        ("single", "multi-xy"),
    ):
        print(f"      {b} vs {a}", paired(rows, a, b, mc))
    print(
        "      split x XY interaction",
        effects(rows, (("multi", "multi-xy"), ("cn-xy", "cn-hr")), mc),
    )


def summarize(split, rows):
    mc = split == "sa1b_hd"
    print(f"\n{split}  5A. total vs single, detail vs same crop from LR; global+400 is a cap.")
    sweep(rows, mc, "All")
    sweep([r for r in rows if strict(r)], mc, "Strict (both axes increase through native)")
    print("  5B. Independent windows and global xyxy; swap rotates the labels only.")
    for b in BUDGETS:
        group = [dict(r["levels"][str(b)], image=r["image"], qtype=r["qtype"]) for r in rows]
        # Some peaks collapse to the same clipped box. Rotating identical text is a no-op.
        multi = [r for r in group if len({xy_text(box) for box in r["boxes"]}) >= 2]
        print(f"  B={b}  K=1..4: {[sum(len(r['boxes']) == k for r in group) for k in range(1, 5)]}")
        cross(group, mc, "all")
        cross(multi, mc, "distinct coordinates >=2")
        if mc:
            for kind in ("relpos", "count"):
                cross([r for r in group if r["qtype"] == kind], mc, kind)
                cross([r for r in multi if r["qtype"] == kind], mc, kind + " distinct >=2")
    speed(rows, mc)


def speed(rows, mc):
    timed = [r for r in rows if r["ms"]]
    print(f"  5C. TTFT ms from decoded RGB, batch 1, n={len(timed)}. Per-question medians.")
    print("  Accuracy uses all rows. Visual tokens count the final answer prompt only.")
    print(
        "  B    arm             visual   prompt    mean     P50     P90   extra vs single (mean ms)   quality"
    )
    stats = {}
    for b in BUDGETS:
        group = [r["levels"][str(b)] for r in rows]
        for arm in ARMS:
            scores = [r["scores"][arm] for r in group]
            fields = [mean(s[key] for s in scores) for key in ("visual_tokens", "prompt_tokens")]
            line = f"  {b:<4} {arm:15} {fields[0]:7.1f} {fields[1]:8.1f}"
            if arm in TIMED:
                lat = [median(r["ms"][str(b)][arm]) for r in timed]
                p50, p90 = np.percentile(lat, [50, 90])
                stats[b, arm] = (mean(lat), p50)
                line += f" {mean(lat):7.1f} {p50:7.1f} {p90:7.1f} {mean(lat) - stats[b, 'single'][0]:+10.1f}"
            else:
                line += "                  (untimed control)"
            print(line, absolute(group, arm, mc))
    flat = flattened(rows)
    singles = [k for k in stats if k[1] in ("single", "global")]
    for b in BUDGETS:
        for arm in ("cn-hr", "multi-xy"):
            p50 = stats[b, arm][1]
            near = min(singles, key=lambda k: abs(stats[k][1] - p50))
            cap = near[0] + (GRID**2 if near[1] == "global" else 0)
            ratio = p50 / stats[near][1]
            flag = "within 10%" if abs(ratio - 1) <= 0.10 else "UNMATCHED"
            print(
                f"    B={b} {arm} vs nearest single cap={cap}  P50 ratio={ratio:.3f} {flag}",
                paired(flat, f"{near[0]}/{near[1]}", f"{b}/{arm}", mc),
            )


def brief(split, rows):
    mc = split == "sa1b_hd"
    metric = "correct" if mc else "ce"
    print(f"\n{split} n={len(rows)} strict={sum(map(strict, rows))}  gains in {'MC pp' if mc else 'CE'}")
    print("B    arm          quality       TTFT P50/P90 ms    total gain          same-crop detail gain")
    flat = flattened(rows)
    for b in BUDGETS:
        group = [dict(r["levels"][str(b)], image=r["image"], qtype=r["qtype"]) for r in rows]
        for arm, low in (
            ("single", None),
            ("global", None),
            ("gt-hr", "gt-lr"),
            ("cn-hr", "cn-lr"),
            ("cn-xy", None),
            ("multi", "multi-lr"),
            ("multi-xy", "multi-xy-lr"),
        ):
            lat = [median(r["ms"][str(b)][arm]) for r in rows if r["ms"]]
            p50, p90 = np.percentile(lat, [50, 90])
            value = mean(r["scores"][arm][metric] for r in group)
            quality = f"{100 * value:.2f}%" if mc else f"{value:.4f}"
            summary = f"{b:<4} {arm:12} {quality:>7}  {p50:6.1f}/{p90:<6.1f}"
            if arm != "single":
                summary += " " + estimate(contrast(group, (("single", arm),), metric))
            if low:
                summary += " " + estimate(contrast(group, ((low, arm),), metric))
            print(summary)
        for kind in ("relpos", "count") if mc else ("all",):
            selected = [
                r
                for r in group
                if (kind == "all" or r["qtype"] == kind) and len({xy_text(box) for box in r["boxes"]}) >= 2
            ]
            if selected:
                xy, swap = (
                    estimate(contrast(selected, ((arm, "multi-xy"),), metric))
                    for arm in ("multi", "multi-swap")
                )
                print(f"     {kind} K>=2 distinct n={len(selected)} XY vs none {xy} vs swap {swap}")
    for arm, low in (
        ("gt-hr", "gt-lr"),
        ("cn-hr", "cn-lr"),
        ("multi-xy", "multi-xy-lr"),
    ):
        print(
            f"  {arm} change 2560 vs 640 total {estimate(gain_change(flat, 2560, 'single', arm, metric))}"
            f" detail {estimate(gain_change(flat, 2560, low, arm, metric))}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=SAMPLES)
    parser.add_argument("--brief", action="store_true", help="Validated short report for a terminal")
    args = parser.parse_args()
    mode, results = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    info = json.loads((args.directory / "rank-0.json").read_text())
    print(
        f"E5 {mode} GPU={info['gpu']} ranks={info['world']} timed per split={TIMING[mode][0]} repeats={TIMING[mode][1]}"
    )
    print("Positive gains = lower CE / higher MC. 95% paired image bootstrap intervals.")
    print("GT has free oracle boxes. CN and multi include a fresh CenterNet pass in every timed request.")
    for split, rows in results.items():
        (brief if args.brief else summarize)(split, rows)
    print(f"\nPASS {mode}: 5 both splits, LR caps, matched crops, multi-window positions and TTFT")


if __name__ == "__main__":
    main()
