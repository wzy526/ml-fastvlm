"""Validate experiment 2 and compute question-weighted, paired effects clustered by image."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.resolution_views import (
    CONDITIONS,
    GRID,
    LR_BUDGET,
    SAMPLES,
    SPLITS,
    windows,
)

# CE(base) - CE(treatment). For accuracy the sign is reversed.
CONTRASTS = {
    "detail": (("LR-Crop", "HR-Crop"),),
    "focus": (("LR-Global", "LR-Crop"),),
    "global_detail": (("LR-Global", "HR-Global"),),
    "detail_minus_global": (("LR-Crop", "HR-Crop"), ("HR-Global", "LR-Global")),
    "local_vs_global": (("HR-Global", "HR-Crop"),),
    "right_vs_wrong": (("HR-Wrong", "HR-Crop"),),
    "total_vs_single": (("LR-only", "HR-Crop"),),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_row(row, split, factor):
    prefix = f"{split} index {row['index']}"
    target, wrong = windows(row["boxes"])
    require(
        list(target) == row["target"] and (list(wrong) if wrong else None) == row["wrong"],
        f"{prefix}: unexpected target or wrong-window geometry",
    )
    required = CONDITIONS if wrong else CONDITIONS[:-1]
    validate_scores(row, split, factor, required)


def validate_scores(row, split, factor, required):
    prefix = f"{split} index {row['index']}"
    require(set(row["scores"]) == set(required), f"{prefix}: missing or unexpected views")
    w, h = row["lr_size"]
    require(
        w > 0
        and h > 0
        and w % factor == h % factor == 0
        and w * h // factor**2 == row["lr_tokens"] <= LR_BUDGET
        and row["second_tokens"] == GRID**2,
        f"{prefix}: invalid token budget",
    )
    require(
        row["image"]
        and len(row["original_size"]) == 2
        and min(row["original_size"]) > 0
        and row["answer_tokens"] > 0,
        f"{prefix}: invalid image or answer metadata",
    )
    for name, values in row["scores"].items():
        require(math.isfinite(values["ce"]) and values["ce"] >= 0, f"{prefix}: invalid {name} CE")
        if split == "sa1b_hd":
            require(
                isinstance(values.get("correct"), bool) and row["answer_tokens"] == 1,
                f"{prefix}: expected MC result for {name}",
            )
        else:
            require("correct" not in values, f"{prefix}: VisCoT does not have letter accuracy")


def validate(
    root, *, row_check=validate_row, predicted=False, protocol_check=None, lr_budget=LR_BUDGET,
    split_counts=None,
):
    mode = (root / "mode").read_text().strip()
    world = int((root / "world").read_text())
    require(mode in SAMPLES and world > 0, "Invalid run mode or world size")
    require(
        {p.name for p in root.glob("rank-*.json")} == {f"rank-{r}.json" for r in range(world)},
        "Missing or unexpected worker shards",
    )
    results = {s: [] for s in SPLITS}
    settings = None
    for rank in range(world):
        data = json.loads((root / f"rank-{rank}.json").read_text())
        require(
            (data["mode"], data["world"], data["rank"]) == (mode, world, rank),
            f"Unexpected run metadata in rank {rank}",
        )
        require(
            (data["lr_budget"], data["grid"], data["seed"]) == (lr_budget, GRID, 0)
            and set(data["splits"]) == set(SPLITS),
            f"Invalid protocol in rank {rank}",
        )
        heads = data.get("locators")
        if predicted:
            require(isinstance(heads, list) and len(heads) == 2 and all(heads), "Missing locator checkpoints")
        else:
            require(heads is None, "Use check_resolution3.py for a predicted-crop run")
        current = data["model"], data["factor"], heads
        if protocol_check is not None:
            current += (protocol_check(data),)
        require(
            current[0] and current[1] > 0 and (settings is None or settings == current),
            f"Inconsistent checkpoint or patch size in rank {rank}",
        )
        settings = current
        for split, rows in data["splits"].items():
            count = SAMPLES[mode] if split_counts is None else split_counts[mode][split]
            require(
                [r["index"] for r in rows] == list(range(rank, count, world)),
                f"{split} rank {rank}: incomplete or duplicated questions",
            )
            for row in rows:
                row_check(row, split, data["factor"])
            results[split].extend(rows)
    for rows in results.values():
        rows.sort(key=lambda row: row["index"])
    return mode, results


def contrast(rows, name, metric="ce"):
    """Resample whole image groups. Keep the mean over questions in each bootstrap replicate."""
    terms = CONTRASTS[name] if isinstance(name, str) else name
    scale = {"ce": 1, "option_ce": 1, "margin": -1, "correct": -100}[metric]
    diffs, groups, indices = [], {}, []
    for row in rows:
        scores = row["scores"]
        if any(a not in scores or b not in scores for a, b in terms):
            continue
        diff = sum(scores[a][metric] - scores[b][metric] for a, b in terms)
        diffs.append(scale * diff)
        indices.append(groups.setdefault(row["image"], len(groups)))
    if not diffs:
        return None
    n = len(groups)
    ci = None
    if n > 1:
        sums = np.bincount(indices, weights=diffs)
        counts = np.bincount(indices)
        draws = np.random.default_rng(0).integers(0, n, size=(2000, n))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        ci = np.percentile(means, [2.5, 97.5]).tolist()
    return {
        "n": len(diffs),
        "images": n,
        "mean": mean(diffs),
        "ci": ci,
        "win": mean(d > 0 for d in diffs),
        "tie": mean(d == 0 for d in diffs),
    }


def estimate(stat):
    if stat["ci"] is None:
        return f"{stat['mean']:+.4f} [one image]"
    lo, hi = stat["ci"]
    return f"{stat['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def summarize(split, rows):
    mc = split == "sa1b_hd"
    native = [r for r in rows if all(x > y for x, y in zip(r["original_size"], r["lr_size"]))]
    eligible = sum(r["wrong"] is not None for r in rows)
    clipped = sum(any(v < 0 or v > 1 for box in r["boxes"] for v in box) for r in rows)
    print(
        f"\n{split}  n={len(rows)}  images={len({r['image'] for r in rows})}  "
        f"original larger on both axes={len(native)}  wrong windows={eligible}/{len(rows)}  "
        f"rows with clipped boxes={clipped}"
    )
    for name in CONDITIONS:
        scores = [r["scores"][name] for r in rows if name in r["scores"]]
        if scores:
            acc = f"  MC={100 * mean(s['correct'] for s in scores):.2f}%" if mc else ""
            print(f"{name:12s} n={len(scores):3d}  CE={mean(s['ce'] for s in scores):.4f}{acc}")
    print("Paired gains (positive favours treatment), 95% image bootstrap CI, CE win/tie rates")
    for key, terms in CONTRASTS.items():
        stat = contrast(rows, key)
        if stat is None:
            print(f"{key}: unavailable, no disjoint same-size control")
            continue
        acc = f"  MC pp {estimate(contrast(rows, key, 'correct'))}" if mc else ""
        label = " + ".join(f"({a} - {b})" for a, b in terms)
        print(
            f"{key:20s} n={stat['n']:3d}  {estimate(stat)}  "
            f"{stat['win']:.1%}/{stat['tie']:.1%}{acc}  CE {label}"
        )
    groups = {kind: [r for r in rows if r["qtype"] == kind] for kind in sorted({r["qtype"] for r in rows})}
    if 0 < len(native) < len(rows):
        groups["original larger on both axes"] = native
    for kind, group in groups.items():
        if len(group) < len(rows):
            print(
                f"  {kind} n={len(group)}  CE detail {estimate(contrast(group, 'detail'))}"
                f"  focus {estimate(contrast(group, 'focus'))}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    mode, results = validate(args.directory)
    print(f"LR <= {LR_BUDGET} tokens, second view {GRID}x{GRID}, native positions. CE in nats/answer token.")
    for name, rows in results.items():
        summarize(name, rows)
    print(f"\nPASS {mode}: both splits, complete paired scores, token budgets and wrong-window geometry")


if __name__ == "__main__":
    main()
