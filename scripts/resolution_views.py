"""Geometry shared by the resolution probe and its offline acceptance check."""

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


def make_views(lr, original, target, wrong, side):
    """Same fractional edges on the two rasters, with no integer snapping of tiny boxes."""

    def render(image, window):
        x0, y0, x1, y1 = window
        edges = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
        # Restrict the bicubic filter support to pixels intersecting the window.
        l, t, r, b = math.floor(edges[0]), math.floor(edges[1]), math.ceil(edges[2]), math.ceil(edges[3])
        patch = image.crop((l, t, r, b))
        return patch.resize(
            (side, side), Image.BICUBIC, box=(edges[0] - l, edges[1] - t, edges[2] - l, edges[3] - t)
        )

    views = {}
    for name, source in (("LR", lr), ("HR", original)):
        views[name + "-Global"] = source.resize((side, side), Image.BICUBIC)
        views[name + "-Crop"] = render(source, target)
    if wrong is not None:
        views["HR-Wrong"] = render(original, wrong)
    return views
