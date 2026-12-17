"""Experiment 4. Check the six crop interventions and analyse paired geometry effects."""

import argparse
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution3 import absolute, paired, validate_predicted
from scripts.resolution_geometry import describe, factorial_windows
from scripts.resolution_views import SAMPLES

ARMS = {
    "A": "GT",
    "B": "GT centre, CN size",
    "C": "CN centre, GT size",
    "D": "CN union",
    "E": "GT sides x2",
    "F": "CN union sides x0.5",
}
LEVELS = ("640", "native")
# Pairs in (reference, treatment) order. Each combination is evaluated within row.
FACTORIAL = {
    "A-D oracle gap": (("D", "A"),),
    "B-D centre at CN size": (("D", "B"),),
    "A-C centre at GT size": (("C", "A"),),
    "C-D size at CN centre": (("D", "C"),),
    "A-B size at GT centre": (("B", "A"),),
    "A-B-C+D interaction": (("B", "A"), ("C", "D")),
}
SCALES = {"A-E tight vs doubled GT": (("E", "A"),), "F-D half vs full CN": (("D", "F"),)}


def validate_row(row, split, factor):
    prefix = f"{split} index {row['index']}"
    required = ["LR-only"] + [f"{arm}-{level}" for arm in ARMS for level in LEVELS]
    validate_predicted(row, split, factor, required)
    expected, _, _ = factorial_windows(row["target"], row["predicted"]["cn_union"])
    require(row["arms"] == {a: list(box) for a, box in expected.items()}, f"{prefix}: wrong A-F geometry")
    seen = {}
    for arm, (l, t, r, b) in expected.items():
        require(0 <= l < r <= 1 and 0 <= t < b <= 1, f"{prefix}: invalid {arm} window")
        for level, size in zip(LEVELS, (row["lr_size"], row["original_size"])):
            key = tuple(size), expected[arm]
            score = row["scores"][f"{arm}-{level}"]
            require(seen.setdefault(key, score) == score, f"{prefix}: inconsistent duplicate {arm}-{level}")


def validate(root):
    return base.validate(root, row_check=validate_row, predicted=True)


def effects(rows, pairs, metric):
    """Compare the same arms on LR pixels, native pixels and the change between them."""
    lr, native = [tuple((f"{a}-{level}", f"{b}-{level}") for a, b in pairs) for level in LEVELS]
    detail = native + tuple((b, a) for a, b in lr)
    return [contrast(rows, terms, metric) for terms in (lr, native, detail)]


def comparisons(label, rows, mc, contrasts):
    print(f"\n{label}  n={len(rows)}  images={len({r['image'] for r in rows})}")
    if not rows:
        return
    for title, pairs in contrasts.items():
        for metric in ("ce", "correct") if mc else ("ce",):
            lr, native, detail = effects(rows, pairs, metric)
            unit = "MC pp" if metric == "correct" else "CE"
            print(
                f"  {title:25} {unit:5} LR {estimate(lr)}"
                f"  native {estimate(native)}  detail difference {estimate(detail)}"
            )


def summarize(split, rows):
    mc = split == "sa1b_hd"
    flags = [factorial_windows(r["target"], r["predicted"]["cn_union"])[1:] for r in rows]
    print(f"\n{split}  n={len(rows)}  images={len({r['image'] for r in rows})}")
    print("LR-only", absolute(rows, "LR-only", mc))
    for arm, name in ARMS.items():
        stats = [describe(r["boxes"], r["arms"][arm]) for r in rows]
        lr, hr = f"{arm}-640", f"{arm}-native"
        print(
            f"{arm} {name:21} LR {absolute(rows, lr, mc)}  native {absolute(rows, hr, mc)}"
            f"  shifted={sum(arm in s for s, _ in flags)} capped={sum(arm in c for _, c in flags)}"
        )
        print(
            f"  centres={mean(s['centres'] for s in stats):.1%}"
            f"  all-centres={mean(s['centres'] == 1 for s in stats):.1%}"
            f"  all-box={mean(s['complete'] for s in stats):.1%}"
            f"  cells={mean(s['cells'] for s in stats):.2f}"
        )
        print("  detail", paired(rows, lr, hr, mc, True))
        print("  native vs LR-only", paired(rows, "LR-only", hr, mc))

    comparisons("All questions", rows, mc, {**FACTORIAL, **SCALES})
    for keys, contrasts in [("ABCD", FACTORIAL), ("AE", {"A-E tight vs doubled GT": (("E", "A"),)})]:
        strict = [r for r, (s, c) in zip(rows, flags) if not (s | c).intersection(keys)]
        comparisons(f"Strict {keys} (no shift or cap)", strict, mc, contrasts)

    # Single vs multiple targets can reveal dilution by the predicted union.
    for label, multi in [("single", False), ("multiple", True)]:
        group = [r for r in rows if (len(r["boxes"]) > 1) == multi]
        if group and len(group) != len(rows):
            comparisons(label, group, mc, {**FACTORIAL, **SCALES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=SAMPLES)
    args = parser.parse_args()
    mode, results = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print("E4 LR <=640, second view 20x20. cells = projected visible GT rectangle union area.")
    print("95% image bootstrap. Positive X-Y favours X (lower CE, higher MC or margin).")
    print("Detail = native gain over same-window LR. Detail difference = native contrast minus LR contrast.")
    for split, rows in results.items():
        summarize(split, rows)
    print(f"\nPASS {mode}: 4 both splits, LR-only and A-F paired windows, geometry and token budgets")


if __name__ == "__main__":
    main()
