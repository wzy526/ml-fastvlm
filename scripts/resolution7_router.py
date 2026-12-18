"""E7B. Out-of-fold view decisions; references enter training targets and evaluation only."""

from collections import Counter
from itertools import combinations

import numpy as np

from scripts.ablation.check_resolution6b import BASE, CANDIDATES


def geometry(boxes, peaks):
    areas = [(r - l) * (b - t) for l, t, r, b in boxes]
    overlaps = []
    for (a, b, c, d), (l, t, r, h) in combinations(boxes, 2):
        inter = max(0, min(c, r) - max(a, l)) * max(0, min(d, h) - max(b, t))
        overlaps.append(inter / ((c - a) * (d - b) + (r - l) * (h - t) - inter))
    l, t, r, b = zip(*boxes)
    return [
        len(boxes),
        max(areas),
        min(areas),
        sum(areas),
        (max(r) - min(l)) * (max(b) - min(t)),
        max(overlaps, default=0),
        sum(overlaps) / max(1, len(overlaps)),
        *peaks,
        *([0] * (4 - len(peaks))),
    ]


def features(row):
    """No IDs, question types, reference lengths, GT geometry or supervised scores."""
    obs = row["observations"]

    def uncertainty(key):
        return [obs[key][k] for k in ("confidence", "entropy", "gap")]

    base = uncertainty(BASE)
    geom = geometry(row["cn"], row["peaks"])
    hidden = row["hidden"]
    top = [obs[key]["top"] for key in CANDIDATES]
    agree = [int(a == b) for a, b in combinations(top, 2)]
    all_stats = [x for key in CANDIDATES for x in uncertainty(key)]
    return {
        "pre-confidence": base[:1],
        "pre-entropy": base[1:2],
        "pre-gap": base[2:],
        "pre-uncertainty": base,
        "pre-hidden": hidden,
        "pre-global": base + hidden,
        "pre-detector": geom,
        "pre-global+detector": base + geom + hidden,
        "post-agreement": agree,
        "post-all": all_stats + agree + geom + hidden,
    }


def image_folds(rows):
    images = sorted({r["image"] for r in rows})
    if len(images) < 2:
        raise ValueError("At least two images required for routing")
    np.random.default_rng(7).shuffle(images)
    groups = {im: i % 5 for i, im in enumerate(images)}
    return np.array([groups[r["image"]] for r in rows])


def ridge(x, y, test):
    """Fixed regularization. All preprocessing and intercepts fitted on this training fold."""
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x - center) / scale
    mu = y.mean(0)
    w = np.linalg.solve(z.T @ z + 0.05 * len(z) * np.eye(z.shape[1]), z.T @ (y - mu))
    return mu + ((test - center) / scale) @ w


def route(rows, mc):
    """Predict all six utilities; maximize correctness or negative per-token CE."""
    folds = image_folds(rows)
    obs = [features(r) for r in rows]
    choices = np.asarray(CANDIDATES)
    utility = np.array(
        [
            [
                float(r["scores"][key]["correct"]) if mc else -r["scores"][key]["ce"]
                for key in CANDIDATES
            ]
            for r in rows
        ]
    )
    predictions = {k: np.empty(len(rows), int) for k in ("train-best", *obs[0])}
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        labels = utility[train]
        predictions["train-best"][test] = labels.mean(0).argmax()
        for name in obs[0]:
            x = np.asarray([o[name] for o in obs], dtype=float)
            predictions[name][test] = ridge(x[train], labels, x[test]).argmax(1)
    decisions = {
        name: choices[indices].tolist() for name, indices in predictions.items()
    }
    decisions["post-max-confidence"] = [vote(r["observations"], False) for r in rows]
    decisions["post-consensus"] = [vote(r["observations"], True) for r in rows]
    return folds.tolist(), decisions


def vote(values, consensus):
    votes = Counter(v["top"] for v in values.values())

    def priority(key):
        v = values[key]
        return (votes[v["top"]] if consensus else 0, v["confidence"], key == BASE)

    return max(CANDIDATES, key=priority)
