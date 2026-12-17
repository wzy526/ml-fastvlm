"""Normalized crop geometry and continuous GT box area on the second-view grid."""

from itertools import pairwise
from statistics import mean

from scripts.resolution_views import GRID, render


def union_area(boxes):
    """Sweep disjoint x strips, merging overlapping y intervals within each."""
    xs = sorted({v for l, _, r, _ in boxes for v in (l, r)})
    area = 0.0
    for left, right in pairwise(xs):
        end = 0.0
        for top, bottom in sorted((t, b) for l, t, r, b in boxes if l <= left and r >= right):
            area += (right - left) * max(0, bottom - max(top, end))
            end = max(end, bottom)
    return area


def describe(boxes, window):
    """Use the same visible portion of each annotated box as the E3 oracle."""
    l, t, r, b = window
    centres, complete, parts = [], [], []
    for x, y, u, v in boxes:
        x, y, u, v = max(0, x), max(0, y), min(1, u), min(1, v)
        centres.append(l <= (x + u) / 2 <= r and t <= (y + v) / 2 <= b)
        complete.append(l <= x and u <= r and t <= y and v <= b)
        x, y, u, v = max(l, x), max(t, y), min(r, u), min(b, v)
        if x < u and y < v:
            parts.append((x, y, u, v))
    return {
        "centres": mean(centres),
        "complete": all(complete),
        "cells": GRID**2 * min(1.0, union_area(parts) / ((r - l) * (b - t))),
    }


def factorial_windows(gt, cn):
    """A and D are the unmodified E3 windows. Track boundary confounds by arm."""
    shifted, capped = set(), set()

    def fit(arm, centre, extent, scale=1):
        def axis(i):
            mid = (centre[i] + centre[i + 2]) / 2
            size = (extent[i + 2] - extent[i]) * scale
            if size > 1 + 1e-12:
                capped.add(arm)
            size = min(1, size)
            # Avoid a one-pixel change in render's filter support from rounding.
            if abs(size - (centre[i + 2] - centre[i])) < 1e-12:
                return centre[i], centre[i + 2]
            if scale == 1 and abs(mid - (extent[i] + extent[i + 2]) / 2) < 1e-12:
                return extent[i], extent[i + 2]
            start = min(max(0, mid - size / 2), 1 - size)
            if abs(start + size / 2 - mid) > 1e-12:
                shifted.add(arm)
            return start, min(1, start + size)

        l, r = axis(0)
        t, b = axis(1)
        return l, t, r, b

    arms = {
        "A": tuple(gt),
        "B": fit("B", gt, cn),
        "C": fit("C", cn, gt),
        "D": tuple(cn),
        "E": fit("E", gt, gt, 2),
        "F": fit("F", cn, cn, 0.5),
    }
    return arms, shifted, capped


def score_factorial(lr, original, side, arms, score):
    scores, cache = {}, {}
    for level, source in (("640", lr), ("native", original)):
        for arm, box in arms.items():
            key = source.size, tuple(box)
            if key not in cache:
                cache[key] = score(render(source, box, side))
            scores[f"{arm}-{level}"] = cache[key]
    return scores
