"""Quality-only hindsight bounds from existing E5 shards. No model or GPU."""

import argparse
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ablation.check_resolution import contrast, estimate, require
from scripts.ablation.check_resolution5 import flattened, validate
from scripts.resolution_views import SAMPLES

BASE = "1280/single"
SINGLES = ("640/single", BASE, "2560/single")
UNION, LOW, HIGH = "1280/cn-hr", "1280/multi-xy-lr", "1280/multi-xy"
CANDIDATES = (*SINGLES, UNION, LOW, HIGH)
# Each '+' group adds the named view(s) to the three singles independently.
POOLS = {
    "singles": SINGLES,
    "+union": (*SINGLES, UNION),
    "+multi-lr": (*SINGLES, LOW),
    "+multi-hr": (*SINGLES, HIGH),
    "+both-multi": (*SINGLES, LOW, HIGH),
    "all": CANDIDATES,
}


def analyze(rows, mc):
    """All MC bounds use correctness only. All open-answer bounds minimize mean token CE."""
    metric = "correct" if mc else "ce"
    scale = 100 if mc else 1
    optimum = max if mc else min
    fixed, stages, augmented = {}, {}, []
    for row in rows:
        scores = {k: row["scores"][k] for k in CANDIDATES}
        for pool, keys in POOLS.items():
            scores[pool] = {metric: optimum(scores[k][metric] for k in keys)}
        augmented.append({"image": row["image"], "scores": scores})

    def value(key):
        return scale * mean(r["scores"][key][metric] for r in augmented)

    def gain(a, b):
        return contrast(augmented, ((a, b),), metric)

    for key in CANDIDATES:
        unique = wins = losses = 0
        for r in augmented:
            s = r["scores"]
            v, ref = s[key][metric], s[BASE][metric]
            wins += v != ref and v == optimum(v, ref)
            losses += v != ref and ref == optimum(v, ref)
            unique += v == s["all"][metric] and all(
                v != s[k][metric] for k in CANDIDATES if k != key
            )
        fixed[key] = {
            "value": value(key),
            "wins": wins,
            "losses": losses,
            "unique": unique,
            "gain": gain(BASE, key),
        }
    best = optimum(CANDIDATES, key=value)
    for pool in POOLS:
        stages[pool] = {
            "value": value(pool),
            "gain": gain(BASE, pool),
            "vs_best": gain(best, pool),
        }
    return {
        "best": best,
        "fixed": fixed,
        "stages": stages,
        "detail": gain(LOW, HIGH),
        "extra_hr": gain("+multi-lr", "+both-multi"),
        "extra_local": gain("singles", "all"),
    }


def summarize(label, rows, mc, brief):
    result = analyze(rows, mc)
    unit = "MC %, gains in pp" if mc else "CE nats/answer token"
    print(f"\n{label} n={len(rows)} images={len({r['image'] for r in rows})}  {unit}")
    print("Fixed views. W/L vs 1280/single, unique = sole best among all six.")
    for key, stats in result["fixed"].items():
        line = (
            f"  {key:19} {stats['value']:.4f}  W/L={stats['wins']}/{stats['losses']}"
            f"  unique={stats['unique']}"
        )
        if not brief:
            line += "  gain " + estimate(stats["gain"])
        print(line)
    print(
        f"Best fixed on these rows: {result['best']}. Hindsight (+ adds to singles, noncumulative):"
    )
    for key, stats in result["stages"].items():
        line = f"  {key:19} {stats['value']:.4f}"
        if not brief:
            line += "  vs 1280/single " + estimate(stats["gain"])
        print(line)
    print(
        "  all vs best fixed (selection held fixed in CI)",
        estimate(result["stages"]["all"]["vs_best"]),
    )
    print("  all vs singles oracle", estimate(result["extra_local"]))
    print("  native vs LR, same multi-xy crops", estimate(result["detail"]))
    print(
        "  adding native multi-xy to singles + LR multi-xy oracle",
        estimate(result["extra_hr"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Existing resolution5 run or archive"
    )
    parser.add_argument("--expect", choices=SAMPLES)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    mode, results = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print("E6B. Hindsight uses answers, not a deployable selector. No GT windows.")
    print("Positive = higher MC / lower CE. Paired 95% image bootstrap intervals.")
    for split, rows in results.items():
        mc = split == "sa1b_hd"
        data = flattened(rows)
        summarize(split, data, mc, args.brief)
        if mc:
            for kind in sorted({r["qtype"] for r in rows}):
                subset = [d for d, r in zip(data, rows) if r["qtype"] == kind]
                summarize(f"{split}/{kind}", subset, mc, args.brief)
    print(f"\nPASS {mode}: 6B E5 shards, six fixed views and hindsight quality bounds")


if __name__ == "__main__":
    main()
