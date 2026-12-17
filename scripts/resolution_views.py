"""Geometry shared by the resolution probe and its offline acceptance check."""

import itertools
import math

from PIL import Image

LR_BUDGET = 640
GRID = 20
SAMPLES = {"smoke": 8, "full": 400}
SPLITS = ("sa1b_hd", "viscot")
CONDITIONS = ("LR-only", "LR-Global", "LR-Crop", "HR-Global", "HR-Crop", "HR-Wrong")


def windows(boxes):
    """Tight union, plus a same-size window disjoint from every annotated box if feasible."""
    # E1 can retain detector boxes that extend past the frame. Keep the
    # original annotations in the report and use only visible geometry here.
    if not boxes or not all(len(box) == 4 and all(map(math.isfinite, box)) for box in boxes):
        raise ValueError(f"Invalid normalized target boxes: {boxes}")
    boxes = [(max(0, x), max(0, y), min(1, r), min(1, b)) for x, y, r, b in boxes]
    if not all(x < r and y < b for x, y, r, b in boxes):
        raise ValueError(f"Invalid normalized target boxes: {boxes}")
    left, top, right, bottom = zip(*boxes)
    x0, y0, x1, y1 = min(left), min(top), max(right), max(bottom)
    width, height = x1 - x0, y1 - y0
    # A feasible rectangle can slide up/left until it touches the frame or a box.
    # Also try the opposite frame edges, preferring distant controls.
    candidates = []
    for x in (0, 1 - width, *right):
        for y in (0, 1 - height, *bottom):
            if x + width > 1 or y + height > 1:
                continue
            if all(x >= r or y >= b or x + width <= l or y + height <= t for l, t, r, b in boxes):
                candidates.append((x, y, x + width, y + height))
    wrong = max(candidates, key=lambda w: (w[0] - x0) ** 2 + (w[1] - y0) ** 2, default=None)
    return (x0, y0, x1, y1), wrong


def render(image, window, side):
    x0, y0, x1, y1 = window
    edges = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    # Restrict the bicubic filter support to pixels intersecting the window.
    l, t, r, b = math.floor(edges[0]), math.floor(edges[1]), math.ceil(edges[2]), math.ceil(edges[3])
    patch = image.crop((l, t, r, b))
    size = side if isinstance(side, tuple) else (side, side)
    return patch.resize(size, Image.BICUBIC, box=(edges[0] - l, edges[1] - t, edges[2] - l, edges[3] - t))


def make_views(lr, original, target, wrong, side):
    """Same fractional edges on the two rasters, with no integer snapping of tiny boxes."""

    views = {}
    for name, source in (("LR", lr), ("HR", original)):
        views[name + "-Global"] = source.resize((side, side), Image.BICUBIC)
        views[name + "-Crop"] = render(source, target, side)
    if wrong is not None:
        views["HR-Wrong"] = render(original, wrong, side)
    return views


# E3A fixes the field of view for peak comparisons. E3B also sweeps the
# learned CenterNet union (the primary predicted region) and the E2 oracle.
PREDICTED = ("where", "centernet", "rel11", "cn_union")
CURVES = ("gt", "cn_union")
LEVELS = ("160", "320", "640", "1280", "2560", "native")
PEAK_CELLS = 8
UNION_K = 4
UNION_TAU = 0.25


def sweep_keys():
    return ["LR-only"] + [
        f"{method}-{level}"
        for method in ("gt", *PREDICTED)
        for level in (LEVELS if method in CURVES else ("640", "native"))
    ]


def source_sizes(original, lr, factor):
    """Pixel budgets of the *source* raster. The LM never receives these full rasters."""
    w, h = original
    sizes = {}
    for level in LEVELS:
        if level == "640":
            # The actual E2 raster includes processor rounding and may even
            # exceed the original on one axis. Keep this anchor verbatim.
            sizes[level] = tuple(lr)
        elif level == "native" or int(level) * factor**2 >= w * h:
            sizes[level] = tuple(original)
        else:
            scale = math.sqrt(int(level) * factor**2 / (w * h))
            sizes[level] = (max(1, round(w * scale)), max(1, round(h * scale)))
    return sizes


def strict_ladder(sizes):
    """Common cohort with every resolution step increasing on both axes."""
    return all(all(x < y for x, y in zip(sizes[a], sizes[b])) for a, b in itertools.pairwise(LEVELS))


def score_sweep(lr, original, factor, side, target, predicted, score):
    """Resample directly from native for every level. Reuse exact duplicates at the native cap."""
    sizes = source_sizes(original.size, lr.size, factor)
    results, cache = {}, {}
    for level, size in sizes.items():
        if level == "640":
            source = lr
        elif size == original.size:
            source = original
        else:
            source = original.resize(size, Image.BICUBIC)
        for method, region in {"gt": target, **predicted}.items():
            if method not in CURVES and level not in ("640", "native"):
                continue
            key = size, tuple(region)
            if key not in cache:
                cache[key] = score(render(source, region, side))
            results[f"{method}-{level}"] = cache[key]
    return results, sizes
