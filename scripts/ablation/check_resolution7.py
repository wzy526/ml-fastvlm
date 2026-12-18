"""Verify E7 shards and evaluate count controls, held-out routing and spatial binding."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import resolution7 as e7
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution3 import absolute, paired
from scripts.ablation.check_resolution6a import new_images
from scripts.ablation.check_resolution6b import BASE, CANDIDATES, HIGH, UNION
from scripts.resolution5 import crop_grid, preview_size, xy_text
from scripts.resolution7_router import route
from scripts.resolution_views import SAMPLES, UNION_TAU


def validate_row(row, split, factor):
    mc = split == "sa1b_hd"
    kind = row["qtype"] if mc else "other"
    prefix = f"{split} index {row['index']}"
    size = row["original_size"]
    require(
        row["image"] and len(size) == 2 and min(size) > 0 and row["answer_tokens"] > 0,
        f"{prefix}: invalid metadata",
    )
    require(
        row["lr_size"] == list(preview_size(size, factor, e7.BUDGET)),
        f"{prefix}: wrong preview",
    )
    boxes, peaks, cn = row["four"], row["peaks"], row["cn"]
    require(
        1 <= len(boxes) == len(peaks) <= 4
        and peaks == sorted(peaks, reverse=True)
        and all(math.isfinite(p) and 0 <= p <= 1 for p in peaks)
        and 0 < sum(peaks) <= 1.00001
        and cn == boxes[: sum(p >= UNION_TAU * peaks[0] for p in peaks)],
        f"{prefix}: inconsistent peak selection",
    )
    for l, t, r, b in boxes:
        require(0 <= l < r <= 1 and 0 <= t < b <= 1, f"{prefix}: invalid window")
    require(
        len(row["hidden"]) == 64 and all(map(math.isfinite, row["hidden"])),
        f"{prefix}: hidden",
    )
    require(
        set(row["observations"]) == set(CANDIDATES), f"{prefix}: missing prompt feature"
    )
    for obs in row["observations"].values():
        require(
            set(obs) == {"top", "confidence", "entropy", "gap"}
            and type(obs["top"]) is int
            and obs["top"] >= 0
            and 0 <= obs["gap"] < math.inf
            and 0 < obs["confidence"] <= 1
            and 0 <= obs["entropy"] < math.inf,
            f"{prefix}: invalid next-token statistics",
        )
    scores = row["scores"]
    k = len(cn)
    counts = {
        key: 0 if key.endswith("/single") else 1 if key == UNION else k
        for key in CANDIDATES
    }
    if kind == "count":
        require(
            type(row["number"]) is int
            and row["number"] == len(row["targets"]) > 0
            and len(boxes) == 4,
            f"{prefix}: invalid count or fixed K",
        )
        bg = e7.background(cn, row["targets"], row["image"])
        require(row["background"] == bg, f"{prefix}: invalid background")
        if bg:
            counts["background-id"] = k
        for name in e7.COUNT:
            counts[name] = (
                0 if name.endswith("only") else 4 if name.startswith("fixed4") else k
            )
        if k == 4:
            require(
                scores["fixed4-xy"] == scores[HIGH]
                and scores["fixed4-blank"] == scores["blank-xy"],
                f"{prefix}: inconsistent four-window duplicate",
            )
        for a, b in (
            ("real-id", "blank-id"),
            (HIGH, "blank-xy"),
            ("fixed4-xy", "fixed4-blank"),
            ("real-id", "background-id"),
        ):
            if b in counts:
                require(
                    scores[a]["prompt_tokens"] == scores[b]["prompt_tokens"],
                    f"{prefix}: unequal {a}/{b} prompts",
                )
    if kind == "relpos":
        require(
            len(row["gt"]) == 2
            and row["gt"] == e7.gt_windows(row["targets"], row["image"]),
            f"{prefix}: GT order",
        )
        for src in ("cn", "gt"):
            n = len(row[src])
            counts[src + "-none"] = n
            order = list(range(n))
            for style in e7.SPATIAL:
                arm = f"{src}-{style}"
                counts[arm] = counts[arm + "-swap"] = n
                a, b = scores[arm], scores[arm + "-swap"]
                require(
                    a["mapping"] == order
                    and b["mapping"] == order[1:] + order[:1]
                    and a["prompt_tokens"] == b["prompt_tokens"]
                    and (n > 1 or a == b),
                    f"{prefix}: invalid assignment {arm}",
                )
            require(
                scores[f"{src}-none"]["prompt_tokens"]
                == scores[f"{src}-global"]["prompt_tokens"]
                == scores[f"{src}-hybrid"]["prompt_tokens"],
                f"{prefix}: unexpected M-RoPE text",
            )
        require(
            scores["cn-xy"] == dict(scores[HIGH], mapping=list(range(k))),
            f"{prefix}: XY baseline",
        )
    require(set(scores) == set(counts), f"{prefix}: missing or unexpected views")
    for name, n in counts.items():
        s = scores[name]
        cap = int(name.split("/")[0]) if name.endswith("/single") else e7.BUDGET
        tokens = math.prod(preview_size(size, factor, cap)) // factor**2
        if n:
            tokens += math.prod(crop_grid(n)) * n
        require(
            s["visual_tokens"] == tokens
            and isinstance(s["prompt_tokens"], int)
            and s["prompt_tokens"] > tokens
            and 0 <= s["ce"] < math.inf,
            f"{prefix}: {name} budget/CE",
        )
        if mc:
            require(
                row["answer_tokens"] == 1
                and type(s["correct"]) is bool
                and math.isfinite(s["margin"])
                and (s["margin"] == 0 or (s["margin"] > 0) == s["correct"])
                and 0 <= s["option_ce"] <= s["ce"] + 1e-5,
                f"{prefix}: {name} MC score",
            )
        else:
            require("correct" not in s, f"{prefix}: unexpected MC")


def validate(root):
    def protocol(data):
        require(data["protocol"] == e7.PROTOCOL, "Expected E7 shards")
        return data["protocol"]

    mode, data = base.validate(
        root,
        row_check=validate_row,
        predicted=True,
        protocol_check=protocol,
        lr_budget=e7.BUDGET,
        split_counts=e7.COUNTS,
    )
    for split, rows in data.items():
        indices = [r["source_index"] for r in rows]
        require(
            indices == sorted(set(indices))
            and 0 <= indices[0] <= indices[-1] < e7.COUNTS["full"][split],
            f"{split}: wrong source indices",
        )
        if mode == "full" or split == "viscot":
            require(indices == list(range(len(rows))), f"{split}: wrong cohort")
    types = Counter(r["qtype"] for r in data["sa1b_hd"])
    require(
        (types["count"], types["relpos"]) == ((624, 281) if mode == "full" else (4, 4)),
        "Unexpected SA-1B cohort",
    )
    return mode, data


def delta(rows, ref, key, mc=True):
    return estimate(contrast(rows, ((ref, key),), "correct" if mc else "ce"))


def report_count(rows, brief):
    rows = [r for r in rows if r["qtype"] == "count"]
    ks = [len(r["cn"]) for r in rows]
    numbers = [r["number"] for r in rows]
    corr = (
        f"{np.corrcoef(ks, numbers)[0, 1]:.4f}"
        if len(set(ks)) > 1 and len(set(numbers)) > 1
        else "undefined"
    )
    print(
        f"\n7A count n={len(rows)}   Pearson(K,answer)={corr}   exact K={mean(k == y for k, y in zip(ks, numbers)):.2%}"
    )
    for k in sorted(set(ks)):
        print(
            f"  K={k} true count frequencies",
            dict(sorted(Counter(y for j, y in zip(ks, numbers) if j == k).items())),
        )
    print("  background unavailable", sum(r["background"] is None for r in rows))
    for key in (BASE, *e7.COUNT, "background-id", HIGH):
        subset = [r for r in rows if key in r["scores"]]
        if not subset:
            continue
        print(
            f"  {key:20s} n={len(subset)}",
            absolute(subset, key, True),
            "vs single pp",
            delta(subset, BASE, key),
        )
    for a, b in (
        ("k-only", "boxes-only"),
        ("blank-id", "real-id"),
        ("background-id", "real-id"),
        ("real", "real-id"),
        ("real-id", HIGH),
        ("blank-xy", HIGH),
        ("fixed4-blank", "fixed4-xy"),
        (HIGH, "fixed4-xy"),
    ):
        subset = [r for r in rows if a in r["scores"]]
        if subset:
            print(
                f"  {b} vs {a} n={len(subset)}",
                delta(subset, a, b) if brief else paired(subset, a, b, True, True),
            )
    changed = [r for r in rows if len(r["cn"]) < 4]
    if changed:
        for a in (HIGH, "fixed4-blank"):
            print(
                f"  K<4 n={len(changed)} fixed4-xy vs {a}",
                delta(changed, a, "fixed4-xy"),
            )


def report_routing(rows, split, brief):
    mc = split == "sa1b_hd"
    folds, choices = route(rows, mc)
    metric = "correct" if mc else "ce"
    best = max if mc else min
    samples = []
    records = []
    for i, r in enumerate(rows):
        scores = {k: r["scores"][k] for k in CANDIDATES}
        scores["oracle"] = best(scores.values(), key=lambda s: s[metric])
        picked = {name: keys[i] for name, keys in choices.items()}
        scores.update({k: scores[v] for k, v in picked.items()})
        samples.append({"image": r["image"], "scores": scores})
        records.append(
            {
                "index": r["index"],
                "image": r["image"],
                "fold": folds[i],
                "selected": picked,
            }
        )
    print(
        f"\n7B {split} n={len(rows)} images={len({r['image'] for r in rows})} folds={len(set(folds))}",
        "MC pp" if mc else "CE",
    )
    print(
        "  pre = 1280 only (+ detector where named); post = all outputs; oracle uses answers"
    )
    print("  candidate order", *CANDIDATES)
    for name in (*CANDIDATES, "oracle", *choices):
        line = f"  {name:22s} {absolute(samples, name, mc)}"
        if name in choices:
            line += f" vs train-best {delta(samples, 'train-best', name, mc)}"
            if not brief:
                counts = Counter(choices[name])
                line += f" picks={[counts[v] for v in CANDIDATES]} vs 1280 {delta(samples, BASE, name, mc)}"
        print(line)
    if mc:
        if len(samples) > SAMPLES["full"]:
            original = samples[: SAMPLES["full"]]
            print(
                f"  E6B prefix n={len(original)} (OOF decisions trained on expanded cohort)"
            )
            for key in (
                HIGH,
                "train-best",
                "pre-global",
                "pre-global+detector",
                "post-all",
                "oracle",
            ):
                print(
                    f"    {key:22s}",
                    absolute(original, key, True),
                    "vs multi-xy",
                    delta(original, HIGH, key),
                )
        for kind in sorted({r["qtype"] for r in rows}):
            subset = [s for s, r in zip(samples, rows) if r["qtype"] == kind]
            for key in ("pre-global+detector", "post-all"):
                print(
                    f"  {kind} n={len(subset)} {key} vs train-best",
                    delta(subset, "train-best", key),
                )
    return records


def report_spatial(rows, brief, mode):
    print(
        "\n7C relpos. Matched subsets per cue, MC pp. Positive favours correct assignment."
    )
    groups = [("all", rows)]
    if mode == "full":
        groups.append(("new images", new_images(rows)))
    for label, group in groups:
        rel = [r for r in group if r["qtype"] == "relpos"]
        print(f"  {label} n={len(rel)}")
        if not rel:
            continue
        print("  single", absolute(rel, BASE, True))
        for style in ("none", *e7.SPATIAL):
            key = "cn-" + style
            print(
                f"  {key:11s} {absolute(rel, key, True)} all vs single",
                delta(rel, BASE, key),
            )
        for src in ("cn", "gt"):
            eligible = [
                r
                for r in rel
                if len(r[src]) >= 2 and len(set(map(xy_text, r[src]))) == len(r[src])
            ]
            for style in e7.SPATIAL:
                sample = eligible
                if style == "grid":
                    sample = [
                        r
                        for r in eligible
                        if len(set(map(e7.grid_tag, r[src]))) == len(r[src])
                    ]
                key = f"{src}-{style}"
                if not sample:
                    print(f"  {key} n=0")
                    continue
                print(
                    f"  {key:11s} n={len(sample)} {absolute(sample, key, True)}",
                    "vs swap",
                    delta(sample, key + "-swap", key),
                    "vs none",
                    delta(sample, src + "-none", key),
                    "vs single",
                    delta(sample, BASE, key),
                )
                if not brief:
                    print(
                        "    vs XY",
                        delta(sample, src + "-xy", key),
                        "swap vs none",
                        delta(sample, src + "-none", key + "-swap"),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=SAMPLES)
    parser.add_argument("--brief", action="store_true")
    parser.add_argument("--part", choices=["a", "b", "c", "all"], default="all")
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    if args.decisions and args.part not in ("all", "b"):
        parser.error("--decisions requires 7B")
    mode, data = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print(
        "E7 paired image bootstrap 95% intervals, positive = higher MC / lower CE. OOF predictions held fixed."
    )
    if mode == "smoke":
        print("Smoke verifies execution only. Do not interpret estimates.")
    if args.part in ("a", "all"):
        report_count(data["sa1b_hd"], args.brief)
    if args.part in ("b", "all"):
        records = {
            split: report_routing(rows, split, args.brief)
            for split, rows in data.items()
        }
        if args.decisions:
            with args.decisions.open("x") as f:
                json.dump(records, f, allow_nan=False)
    if args.part in ("c", "all"):
        report_spatial(data["sa1b_hd"], args.brief, mode)
    print(
        f"\nPASS {mode}: 7{args.part.upper() if args.part != 'all' else 'ABC'} validated both splits and paired controls"
    )


if __name__ == "__main__":
    main()
