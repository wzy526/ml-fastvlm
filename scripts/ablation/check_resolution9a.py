"""Offline verification and paired localization report for E9A."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.resolution9a import ALPHAS, CAP, DENSE_LAYER, NAMES, SEED, SIZES, VECTORS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(data, expect):
    meta, rows = data["meta"], data["rows"]
    require(
        meta["mode"] == expect
        and meta["cap"] == CAP
        and meta["model"]
        and meta["world"] > 0
        and meta["seed"] == SEED,
        "Incorrect protocol",
    )
    require([r["index"] for r in rows] == list(range(meta["n"])), "Missing or repeated rows")
    n, v, limit, max_pairs = SIZES[expect]
    test = [r for r in rows if r["split"] == "test"]
    pairs = [r for r in rows if r["split"] == "pair"]
    require(
        [r["split"] for r in rows]
        == ["train"] * n + ["val"] * v + ["test"] * len(test) + ["pair"] * len(pairs)
        and len(test) >= 2
        and (limit is None or len(test) == limit)
        and len(pairs) <= max_pairs * 2
        and len(pairs) % 2 == 0,
        "Wrong counts or split order",
    )
    seen = {}
    for row in rows:
        image = row["digest"]
        require(image and seen.setdefault(image, row["split"]) == row["split"], "Split leakage")
        h, w = row["grid_hw"]
        require(h > 0 and w > 0 and h * w <= CAP, "Invalid grid")
        if row["split"] in ("test", "pair"):
            x, y, u, v = row["box"]
            xy = row["xy"]
            require(
                0 <= x < u <= 1
                and 0 <= y < v <= 1
                and set(xy) == set(NAMES)
                and all(len(p) == 2 and all(0 <= a <= 1 for a in p) for p in xy.values()),
                "Invalid test targets or predictions",
            )
    require(
        all(a["digest"] == b["digest"] for a, b in zip(pairs[::2], pairs[1::2])),
        "Unmatched natural question pair",
    )
    selected, curve = data["selected"], data["validation"]
    require(
        set(selected) == set(VECTORS) | {"D1"}
        and all(0 <= c["val_error"] <= math.sqrt(2) and c["state"] >= 1 for c in curve),
        "Invalid validation sweep",
    )
    expected = [
        (arm, i, alpha) for arm in VECTORS for i in range(1, meta["layers"] + 1) for alpha in ALPHAS
    ]
    dense = [
        (i, method) for i in range(1, 2 if expect == "smoke" else 5) for method in ("expectation", "peak")
    ]
    require(
        [(c["arm"], c["state"], c["alpha"]) for c in curve if c["arm"] != "D1"] == expected
        and [(c["epoch"], c["readout"]) for c in curve if c["arm"] == "D1"] == dense,
        "Incomplete validation sweep",
    )
    for arm in selected:
        require(
            selected[arm]
            == min((c for c in curve if c["arm"] == arm), key=lambda c: c["val_error"], default=None),
            "Selection mismatch",
        )
    require(selected["D1"]["state"] == DENSE_LAYER, "Wrong grid layer")
    for key, arms in (("single", ("A1", "A2")), ("text", ("C1q", "C1a", "C1m"))):
        require(
            data["choices"][key] == min(arms, key=lambda a: selected[a]["val_error"]),
            "Expected validation-only selection",
        )
    return test, pairs


def metrics(rows, pred):
    """Centre distance on [0,1]^2, point inside box, target centre covered at 10% area."""
    boxes = np.array([r["box"] for r in rows])
    p = np.asarray(pred)
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    inside = ((p >= boxes[:, :2]) & (p <= boxes[:, 2:])).all(1)
    half = math.sqrt(0.1) / 2
    window = p.clip(half, 1 - half)
    covered = (np.abs(centre - window) <= half).all(1)
    return np.column_stack((np.linalg.norm(centre - p, axis=1), inside, covered))


def swap_gain(rows, pred):
    """Change in pair-mean distance when exchanging predictions between two real questions."""
    swapped = np.asarray(pred).reshape(-1, 2, 2)[:, ::-1].reshape(-1, 2)
    return (metrics(rows, swapped)[:, 0] - metrics(rows, pred)[:, 0]).reshape(-1, 2).mean(1)


def interval(rows, delta):
    _, idx = np.unique([r["digest"] for r in rows], return_inverse=True)
    counts = np.bincount(idx)
    if len(counts) == 1:
        return f"{np.mean(delta):+.4f} [one image]"
    draw = np.random.default_rng(9).integers(len(counts), size=(2000, len(counts)))
    boot = np.bincount(idx, weights=delta)[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{np.mean(delta):+.4f} [{lo:+.4f}, {hi:+.4f}]"


def report(data, expect, brief):
    test, pairs = validate(data, expect)
    meta, chosen = data["meta"], data["choices"]
    print(f"E9A {expect} VisCoT LR <= {CAP} model={meta['model']} ranks={meta['world']}")
    if expect == "smoke":
        print("Smoke checks wiring only. Do not interpret effect sizes.")
    print(
        "Rows",
        dict(Counter(r["split"] for r in data["rows"])),
        "held-out images",
        len({r["digest"] for r in test}),
    )
    print("Selected on validation", chosen)
    print("Centre error lower is better. InBox and Cover10 higher are better.")
    print("arm  input              state   val_err   test_err   InBox%  Cover10%")
    scores = {}
    for arm, desc in NAMES.items():
        s = data["selected"].get(arm, {})
        scores[arm] = metrics(test, [r["xy"][arm] for r in test])
        err, hit, cover = scores[arm].mean(0)
        val = f"{s['val_error']:.4f}" if s else "-"
        print(
            f"{arm:4} {desc:18} {s.get('state', '-'):>5} {val:>9} {err:10.4f} {100 * hit:8.2f} {100 * cover:9.2f}"
        )
    print("Paired 95% image bootstrap. Positive = lower error or higher coverage for the first arm.")
    single, text = chosen["single"], chosen["text"]
    contrasts = [(single, a) for a in (text, "C2", "C3", "C0", "A3", "D1")]
    contrasts += [("A1", "C1q"), ("A2", "C1a"), ("A3", "C1m"), ("D1", text)]
    for a, b in dict.fromkeys(contrasts):
        d = scores[b] - scores[a]
        print(
            f"  {a} vs {b}  error gain {interval(test, d[:, 0])}  Cover10 pp {interval(test, -100 * d[:, 2])}"
        )
    if pairs:
        print(
            f"Same-image original question pairs n={len(pairs) // 2}. Positive = lower error with correct pairing."
        )
        gains = {a: swap_gain(pairs, [r["xy"][a] for r in pairs]) for a in (single, text, "A3", "D1")}
        for a, d in gains.items():
            print(f"  {a} swap gain {interval(pairs[::2], d)}")
        print(f"  {single} minus {text} swap gain {interval(pairs[::2], gains[single] - gains[text])}")
    else:
        print("Same-image pairs unavailable")
    if not brief:
        print("Validation minima per state (ridge alpha selected on validation)")
        for arm in VECTORS:
            curve = [c for c in data["validation"] if c["arm"] == arm]
            print(
                arm,
                " ".join(
                    f"{i}={min(c['val_error'] for c in curve if c['state'] == i):.4f}"
                    for i in sorted({c["state"] for c in curve})
                ),
            )
        print("D1", data["selected"]["D1"])
        for source in sorted({r["source"] for r in test}):
            mask = np.array([r["source"] == source for r in test])
            print(
                f"{source} n={sum(mask)} error",
                " ".join(
                    f"{arm}={scores[arm][mask, 0].mean():.4f}" for arm in (single, text, "C2", "D1")
                ),
            )
    print(f"PASS {expect}: E9A splits, grids, validation choices and paired predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expect", choices=SIZES, default="full")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    report(json.loads((args.run / "results.json").read_text()), args.expect, args.brief)
