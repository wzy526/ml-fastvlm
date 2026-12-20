"""Audit E7 counting predictions on CPU, recovering the actual shuffled choices."""

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import resolution8 as e8
from scripts.ablation import check_resolution7 as e7
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.resolution7_router import image_folds


def recover(records, source):
    rows = []
    for record in records:
        if record["qtype"] != "count":
            continue
        i = record["source_index"]
        qa = source[i]
        require(
            qa["qtype"] == "count"
            and record["image"] == e8.image_id(qa["path"])
            and qa["boxes"] == record["targets"]
            and record["number"] == len(qa["boxes"]),
            f"E7 / SA-1B mismatch at source_index={i}",
        )
        opts = e8.count_options(qa)
        for name, obs in record["observations"].items():
            require(
                obs["top"] < len(opts)
                and (opts[obs["top"]] == record["number"])
                == record["scores"][name]["correct"],
                f"Option order inconsistent with E7 at source_index={i}",
            )
        rows.append(dict(record, options=opts))
    return rows


def priors(rows):
    """Fixed diagnostic and out-of-fold P(answer | unordered set of options)."""
    result = {"pick-2": [2 if 2 in r["options"] else r["options"][0] for r in rows]}
    if len({r["image"] for r in rows}) < 2:
        return result
    folds = image_folds(rows)
    predictions = [None] * len(rows)
    keys = [tuple(sorted(r["options"])) for r in rows]
    for f in np.unique(folds):
        by_set, marginal = defaultdict(Counter), Counter()
        for i in np.flatnonzero(folds != f):
            number = rows[i]["number"]
            by_set[keys[i]][number] += 1
            marginal[number] += 1
        for i in np.flatnonzero(folds == f):
            counts = by_set[keys[i]]
            predictions[i] = max(keys[i], key=lambda v: (counts[v], marginal[v], -v))
    result["oof-options"] = predictions
    return result


def buckets(rows, grouped):
    parts = defaultdict(list)
    for r in rows:
        parts[min(5, r["number"]) if grouped else r["number"]].append(r)
    return dict(sorted(parts.items()))


def accuracy(rows, name):
    return 100 * mean(r["scores"][name]["correct"] for r in rows)


def macro(rows, name, grouped=False):
    parts = buckets(rows, grouped)
    if grouped and set(parts) != {2, 3, 4, 5}:
        return None
    return mean(accuracy(group, name) for group in parts.values())


def macro_gain(rows, ref, treatment):
    """Equal weight per bin. Bootstrap whole images within each true-count bin."""
    parts = buckets(rows, True)
    if set(parts) != {2, 3, 4, 5}:
        return None
    result = {"mean": macro(rows, treatment, True) - macro(rows, ref, True), "ci": None}
    rng = np.random.default_rng(8)
    seen, draws = set(), []
    for group in parts.values():
        clusters = defaultdict(list)
        for r in group:
            scores = r["scores"]
            clusters[r["image"]].append(
                int(scores[treatment]["correct"]) - int(scores[ref]["correct"])
            )
        n = len(clusters)
        if n < 2 or seen.intersection(clusters):
            return result
        seen.update(clusters)
        idx = rng.integers(0, n, size=(2000, n))
        sums = np.array([sum(v) for v in clusters.values()])
        counts = np.array([len(v) for v in clusters.values()])
        draws.append(100 * sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    result["ci"] = np.percentile(np.mean(draws, axis=0), [2.5, 97.5]).tolist()
    return result


def audit(rows, arms, brief=False):
    """All rows must be counting questions with options in the original prompt order."""
    predictions = priors(rows)
    rows = [
        dict(
            r,
            scores={
                **r["scores"],
                **{
                    name: {"correct": values[i] == r["number"]}
                    for name, values in predictions.items()
                },
            },
        )
        for i, r in enumerate(rows)
    ]
    names = (*arms, *predictions)
    print(
        f"Count n={len(rows)} images={len({r['image'] for r in rows})} "
        f"answers={dict(sorted(Counter(r['number'] for r in rows).items()))}"
    )

    def line(label, values):
        print(
            f"{label:17}"
            + "".join(
                f"{v:>{max(10, len(name) + 2)}}" for name, v in zip(names, values)
            )
        )

    def group_line(label, group):
        line(f"{label} n={len(group)}", [f"{accuracy(group, n):.2f}" for n in names])

    line("MC %", names)
    groups = buckets(rows, True)
    group_line("all", rows)
    for k, group in groups.items():
        group_line(k if k < 5 else "5+", group)
    if not brief:
        for number, group in buckets(rows, False).items():
            if number >= 5:
                group_line(f"exact={number}", group)
    for label, grouped in (("macro-exact", False), ("macro-4bins", True)):
        values = [macro(rows, n, grouped) for n in names]
        line(label, ["n/a" if v is None else f"{v:.2f}" for v in values])
    print("pick-2 chooses 2 else A (post hoc). oof-options uses training images only.")
    print("Paired MC pp, 95% image bootstrap, OOF predictions held fixed.")
    pairs = [(n, e8.HIGH) for n in names if n != e8.HIGH]
    if e8.LOW in arms and e8.GLOBAL in arms:
        pairs.append((e8.GLOBAL, e8.LOW))
    for ref, treatment in pairs:
        raw = contrast(rows, ((ref, treatment),), "correct")
        gain = macro_gain(rows, ref, treatment)
        balanced = (
            "n/a (missing bin)"
            if gain is None
            else (
                estimate(gain)
                if gain["ci"]
                else f"{gain['mean']:+.4f} [CI unavailable]"
            )
        )
        print(f"  {treatment} vs {ref} micro {estimate(raw)} macro-4bins {balanced}")
        if ref in (e8.BASE, e8.BLANK, e8.LOW, e8.GLOBAL) and not brief:
            for k, group in groups.items():
                print(
                    f"    y={k if k < 5 else '5+'} "
                    + estimate(contrast(group, ((ref, treatment),), "correct"))
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=("smoke", "full"))
    parser.add_argument("--brief", action="store_true")
    root = Path(
        os.environ.get("X", "/data/oss_bucket_0/wangziyi/vldat_experiments/sa1b_ldat")
    )
    parser.add_argument(
        "--sa1b_hd", type=Path, default=root / "data/sa1b_hd_qa_eval.json"
    )
    parser.add_argument(
        "--image_root", default=os.path.expanduser("~/sft_data/train_split")
    )
    args = parser.parse_args()
    mode, data = e7.validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    from scripts.resolution_probe import held_rows

    source = held_rows(
        args.sa1b_hd, args.image_root, "sa1b_hd", e8.COUNTS["full"]["sa1b_hd"]
    )
    rows = recover(data["sa1b_hd"], source)
    print(f"8A {mode} E7 counting audit (smoke is a wiring check only)")
    audit(rows, (e8.BASE, e8.BLANK, e8.HIGH), args.brief)
    print(f"PASS {mode}: 8A verified E7 shards, source alignment and count controls")


if __name__ == "__main__":
    main()
