"""Validate the predicted-crop and source-resolution probes. No torch or GPU required."""

import argparse
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.resolution_views import (
    CURVES,
    LEVELS,
    PEAK_CELLS,
    PREDICTED,
    source_sizes,
    strict_ladder,
    sweep_keys,
    windows,
)


def validate_predicted(row, split, factor, required):
    prefix = f"{split} index {row['index']}"
    base.validate_scores(row, split, factor, required)
    require(list(windows(row["boxes"])[0]) == row["target"], f"{prefix}: incorrect GT union")
    require(set(row["predicted"]) == set(PREDICTED), f"{prefix}: incomplete predicted windows")
    w, h = row["lr_size"]
    for method, (x, y, r, b) in row["predicted"].items():
        require(0 <= x < r <= 1 and 0 <= y < b <= 1, f"{prefix}: invalid {method} window")
        if method != "cn_union":
            require(
                math.isclose(r - x, min(1, PEAK_CELLS * factor / w))
                and math.isclose(b - y, min(1, PEAK_CELLS * factor / h)),
                f"{prefix}: unmatched peak windows",
            )
    if split == "sa1b_hd":
        for key, score in row["scores"].items():
            margin, option_ce = score["margin"], score["option_ce"]
            require(
                math.isfinite(margin) and math.isfinite(option_ce) and 0 <= option_ce <= score["ce"] + 1e-5,
                f"{prefix}: invalid option diagnostics in {key}",
            )
            require(
                margin == 0 or (margin > 0) == score["correct"], f"{prefix}: inconsistent margin in {key}"
            )


def validate_row(row, split, factor):
    prefix = f"{split} index {row['index']}"
    validate_predicted(row, split, factor, sweep_keys())
    sizes = source_sizes(row["original_size"], row["lr_size"], factor)
    require(row["sources"] == {k: list(v) for k, v in sizes.items()}, f"{prefix}: incorrect source sizes")
    for method in ("gt", *PREDICTED):
        seen = {}
        for level in LEVELS if method in CURVES else ("640", "native"):
            score = row["scores"][f"{method}-{level}"]
            require(seen.setdefault(sizes[level], score) == score, f"{prefix}: inconsistent duplicate raster")


def validate(root):
    return base.validate(root, row_check=validate_row, predicted=True)


def detail_gap(rows, method, metric):
    """GT detail gain minus predicted detail gain, paired before resampling."""
    terms = (("gt-640", "gt-native"), (method + "-native", method + "-640"))
    return contrast(rows, terms, metric)


def paired(rows, a, b, mc, diagnostics=False):
    """B relative to A. Positive = lower CE or higher accuracy / margin."""
    terms = ((a, b),)
    result = f"CE {estimate(contrast(rows, terms))}"
    if mc:
        pairs = [(r["scores"][a]["correct"], r["scores"][b]["correct"]) for r in rows]
        result += (
            f"  MC pp {estimate(contrast(rows, terms, 'correct'))}"
            f"  fixed={pairs.count((False, True))} broken={pairs.count((True, False))}"
        )
        if diagnostics:
            result += (
                f"  option_CE {estimate(contrast(rows, terms, 'option_ce'))}"
                f"  margin {estimate(contrast(rows, terms, 'margin'))}"
            )
    return result


def absolute(rows, key, mc):
    scores = [r["scores"][key] for r in rows]
    values = f"CE={mean(s['ce'] for s in scores):.4f}"
    if mc:
        values += f" MC={100 * mean(s['correct'] for s in scores):.2f}%"
    return values


def coverage(row, method):
    """Fraction of visible target centres inside this crop, averaged per question."""
    l, t, r, b = row["predicted"][method]
    return mean(
        l <= (max(0, x0) + min(1, x1)) / 2 <= r and t <= (max(0, y0) + min(1, y1)) / 2 <= b
        for x0, y0, x1, y1 in row["boxes"]
    )


def curve(rows, label, mc):
    print(f"3B {label}  n={len(rows)}  images={len({r['image'] for r in rows})}")
    if not rows:
        print("  No rows with a strictly increasing source ladder")
        return
    for method in CURVES:
        for i, level in enumerate(LEVELS):
            key = f"{method}-{level}"
            line = f"  {key:16s} {absolute(rows, key, mc)}"
            if i:
                prev = LEVELS[i - 1]
                changed = sum(r["sources"][prev] != r["sources"][level] for r in rows)
                line += f"  changed={changed}  vs {prev} " + paired(rows, f"{method}-{prev}", key, mc)
            print(line)
        print(
            f"  {method} remaining gain 1280 to native",
            paired(rows, method + "-1280", method + "-native", mc),
        )


def summarize(split, rows):
    mc = split == "sa1b_hd"
    print(f"\n{split}  n={len(rows)}  images={len({r['image'] for r in rows})}")
    print("3A  LR-only", absolute(rows, "LR-only", mc))
    for method in ("gt", *PREDICTED):
        lr, hr = method + "-640", method + "-native"
        print(f"  {method}  LR {absolute(rows, lr, mc)}  native {absolute(rows, hr, mc)}")
        print("    zoom vs LR-only", paired(rows, "LR-only", lr, mc))
        print("    detail", paired(rows, lr, hr, mc, True))
        print("    native vs LR-only", paired(rows, "LR-only", hr, mc))
        if method != "gt":
            print("    GT native vs predicted native", paired(rows, hr, "gt-native", mc))
            gap = "CE " + estimate(detail_gap(rows, method, "ce"))
            if mc:
                gap += "  MC pp " + estimate(detail_gap(rows, method, "correct"))
            print("    GT detail minus predicted detail", gap)
            print(f"    target centre coverage={mean(coverage(r, method) for r in rows):.1%}")
    print("  Matched peak windows, native pixels (positive favours first method)")
    for a, b in (("centernet", "where"), ("centernet", "rel11"), ("where", "rel11")):
        print(f"    {a} vs {b}", paired(rows, b + "-native", a + "-native", mc))
    if mc:
        kinds = sorted({r["qtype"] for r in rows})
        groups = [(q, [r for r in rows if r["qtype"] == q]) for q in kinds]
        groups.append(("non-count", [r for r in rows if r["qtype"] != "count"]))
        for name, group in groups:
            if group:
                for method in CURVES:
                    print(
                        f"  {name} n={len(group)} {method} detail",
                        paired(group, method + "-640", method + "-native", True, True),
                    )
    # Distinguish a diluted plateau due to source caps from genuine saturation.
    curve(rows, "all (including capped sources)", mc)
    strict = [r for r in rows if strict_ladder(r["sources"])]
    if len(strict) == len(rows):
        print("3B strict cohort equals all rows")
    else:
        curve(strict, "strict (every step larger on both axes)", mc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    mode, results = validate(args.directory)
    print("LR <=640, second view 20x20. 3B varies source pixels only, not LM tokens.")
    print("Gains with 95% image bootstrap intervals. Positive = lower CE / higher MC or margin.")
    for split, rows in results.items():
        summarize(split, rows)
    print(f"\nPASS {mode}: 3A predicted crops and 3B source ladders complete on both splits")


if __name__ == "__main__":
    main()
