"""Experiment 3.5. Diagnose validated E3 shards in place, without a model or GPU."""

import argparse
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution3 import detail_gap, paired, validate
from scripts.resolution_geometry import describe
from scripts.resolution_views import PREDICTED, SAMPLES


def complementarity(rows, keys):
    """Hindsight accuracy from the specified views, with and without a skip option."""
    baseline = [r["scores"]["LR-only"]["correct"] for r in rows]
    hits = [sum(r["scores"][k]["correct"] for k in keys) for r in rows]
    rescued = [h for h, ok in zip(hits, baseline) if not ok and h]
    return {
        "rescued": len(rescued),
        "shared": sum(h == len(keys) for h in rescued),
        "oracle": mean(h > 0 for h in hits),
        "with_skip": (sum(baseline) + len(rescued)) / len(rows),
    }


def mass_gain(rows, a, b):
    # For a single answer letter, CE_vocab - CE_options = -log P(any valid option).
    def mass(row, key):
        score = row["scores"][key]
        return {"ce": score["ce"] - score["option_ce"]}

    proxy = [{"image": r["image"], "scores": {key: mass(r, key) for key in (a, b)}} for r in rows]
    return contrast(proxy, ((a, b),))


def mc_diagnostics(rows):
    print("CE gain vs LR-only = option_CE gain + mass gain (-log P(valid letters))")
    for method in ("gt", *PREDICTED):
        for level in ("640", "native"):
            key = f"{method}-{level}"
            terms = (("LR-only", key),)
            print(
                f"  {key:18} CE {estimate(contrast(rows, terms))}"
                f"  option_CE {estimate(contrast(rows, terms, 'option_ce'))}"
                f"  mass {estimate(mass_gain(rows, 'LR-only', key))}"
            )
    print("Hindsight MC only. rescued = unique LR errors fixed by any, shared = fixed by all.")
    keys = tuple(m + "-native" for m in PREDICTED)
    for group in [*((k,) for k in keys), *combinations(keys, 2), keys]:
        c = complementarity(rows, group)
        print(
            f"  {'+'.join(k.removesuffix('-native') for k in group):32}"
            f"  rescued={c['rescued']} shared={c['shared']}"
            f"  oracle={c['oracle']:.2%} with_skip={c['with_skip']:.2%}"
        )


def summarize(split, rows):
    mc = split == "sa1b_hd"
    print(f"\n{split}  n={len(rows)}  images={len({r['image'] for r in rows})}")
    for method in ("gt", *PREDICTED):
        stats = [
            describe(r["boxes"], r["target"] if method == "gt" else r["predicted"][method]) for r in rows
        ]
        print(
            f"{method:12} centres={mean(s['centres'] for s in stats):.1%}"
            f"  all-centres={mean(s['centres'] == 1 for s in stats):.1%}"
            f"  all-box={mean(s['complete'] for s in stats):.1%}"
            f"  cells={mean(s['cells'] for s in stats):.2f}"
        )
        print("  native vs LR-only", paired(rows, "LR-only", method + "-native", mc))
        if method != "cn_union":
            continue
        print("  CN union strata. detail compares native to the same LR crop.")
        groups = {
            "all rows": rows,
            "no centre": [],
            "some centres": [],
            "all centres": [],
            "all centres, truncated": [],
            "all-box": [],
            "one target": [],
            "multiple targets": [],
        }
        for row, s in zip(rows, stats):
            fraction = s["centres"]
            label = "all centres" if fraction == 1 else "no centre" if fraction == 0 else "some centres"
            groups[label].append(row)
            groups["one target" if len(row["boxes"]) == 1 else "multiple targets"].append(row)
            if fraction == 1:
                groups["all-box" if s["complete"] else "all centres, truncated"].append(row)
            n = s["cells"]
            band = "0" if n == 0 else "(0,16)" if n < 16 else "[16,64)" if n < 64 else "[64,400]"
            groups.setdefault("cells " + band, []).append(row)
            if s["complete"]:
                groups.setdefault("all-box cells " + band, []).append(row)
        for label, subset in groups.items():
            print(f"    {label:24} n={len(subset):3} images={len({r['image'] for r in subset})}")
            if subset:
                print("      detail", paired(subset, "cn_union-640", "cn_union-native", mc))
                print("      total ", paired(subset, "LR-only", "cn_union-native", mc))
                gap = "CE " + estimate(detail_gap(subset, "cn_union", "ce"))
                if mc:
                    gap += "  MC pp " + estimate(detail_gap(subset, "cn_union", "correct"))
                print("      GT minus CN detail", gap)
    if mc:
        mc_diagnostics(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=SAMPLES)
    args = parser.parse_args()
    mode, results = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print("E3.5 exploratory paired gains, 95% image bootstrap intervals. Positive favours the new view.")
    print("cells = projected visible union of GT rectangles on 20x20, a continuous area proxy.")
    for split, rows in results.items():
        summarize(split, rows)
    print(f"\nPASS {mode}: 3.5 validated E3 shards, coverage, area, complementarity and CE decomposition")


if __name__ == "__main__":
    main()
