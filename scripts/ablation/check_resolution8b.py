"""Verify E8B's paired four-window controls and report original-pixel gains."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import resolution8 as e8
from scripts.ablation import check_resolution as base
from scripts.ablation.check_resolution import require
from scripts.ablation.check_resolution3 import absolute, paired
from scripts.ablation.check_resolution8a import audit
from scripts.resolution5 import coordinate_cue, preview_size

COMPARISONS = (
    ("D-C native detail", e8.LOW, e8.HIGH),
    ("C-B LR focus", e8.GLOBAL, e8.LOW),
    ("D-E content", e8.BLANK, e8.HIGH),
    ("D-A total", e8.BASE, e8.HIGH),
    ("C-A LR total", e8.BASE, e8.LOW),
    ("B-A global", e8.BASE, e8.GLOBAL),
)


def validate_row(row, split, factor):
    prefix = f"{split} index {row['index']}"
    size = row["original_size"]
    require(
        row["image"]
        and len(size) == 2
        and min(size) > 0
        and row["answer_tokens"] > 0
        and row["lr_size"] == list(preview_size(size, factor, e8.BUDGET)),
        f"{prefix}: invalid preview or metadata",
    )
    boxes, peaks = row["four"], row["peaks"]
    require(
        len(boxes) == len(peaks) == 4
        and peaks == sorted(peaks, reverse=True)
        and all(0 <= p <= 1 for p in peaks)
        and 0 < sum(peaks) <= 1.00001
        and all(0 <= l < r <= 1 and 0 <= t < b <= 1 for l, t, r, b in boxes),
        f"{prefix}: invalid CenterNet windows",
    )
    scores = row["scores"]
    require(set(scores) == set(e8.ARMS), f"{prefix}: missing or unexpected views")
    require(
        len({scores[k]["prompt_tokens"] for k in (e8.LOW, e8.HIGH, e8.BLANK)}) == 1,
        f"{prefix}: mismatched local prompts",
    )
    mc = split == "sa1b_hd"
    if mc:
        require(
            row["answer_tokens"] == 1
            and 2 <= row["n_options"] <= 4
            and type(row["answer_index"]) is int
            and 0 <= row["answer_index"] < row["n_options"],
            f"{prefix}: invalid MC metadata",
        )
        if row["qtype"] == "count":
            opts = row["options"]
            require(
                len(set(opts)) == len(opts) == row["n_options"] == 4
                and all(type(n) is int and n > 0 for n in opts)
                and opts[row["answer_index"]] == row["number"] >= 2,
                f"{prefix}: invalid count options",
            )
    for name, score in scores.items():
        tokens = math.prod(row["lr_size"]) // factor**2 + (
            0 if name == e8.BASE else 400
        )
        windows = None if name == e8.BASE else e8.QUADS if name == e8.GLOBAL else boxes
        require(
            score["cue"] == coordinate_cue(windows)
            and score["visual_tokens"] == tokens
            and type(score["prompt_tokens"]) is int
            and score["prompt_tokens"] > tokens
            and 0 <= score["ce"] < math.inf,
            f"{prefix}: invalid {name} cue, budget or CE",
        )
        if mc:
            require(
                type(score["top"]) is int
                and 0 <= score["top"] < row["n_options"]
                and type(score["correct"]) is bool
                and score["correct"] == (score["top"] == row["answer_index"])
                and math.isfinite(score["margin"])
                and (score["margin"] == 0 or (score["margin"] > 0) == score["correct"])
                and 0 <= score["option_ce"] <= score["ce"] + 1e-5,
                f"{prefix}: invalid {name} MC score",
            )
        else:
            require(
                "correct" not in score and "top" not in score,
                f"{prefix}: unexpected MC",
            )


def validate(root):
    mode = (root / "mode").read_text().strip()
    require(mode in e8.COUNTS, "Unexpected E8 mode")
    meta = json.loads((root / "rank-0.json").read_text())
    manifest = meta["reserve"]
    require(
        isinstance(manifest, list) and (mode == "full" or not manifest),
        "Invalid reserve",
    )
    n = e8.COUNTS[mode]["sa1b_hd"]
    counts = {mode: dict(e8.COUNTS[mode], sa1b_hd=n + len(manifest))}

    def protocol(data):
        require(
            data["protocol"] == e8.PROTOCOL and data["reserve"] == manifest,
            "Mismatched E8 protocol or reserve",
        )
        return data["protocol"]

    mode, data = base.validate(
        root,
        row_check=validate_row,
        predicted=True,
        protocol_check=protocol,
        lr_budget=e8.BUDGET,
        split_counts=counts,
    )
    sa = data["sa1b_hd"]
    data["sa1b_hd"], extra = sa[:n], sa[n:]
    for split, rows in data.items():
        indices = [r["source_index"] for r in rows]
        if mode == "smoke" and split == "sa1b_hd":
            require(
                indices == sorted(set(indices))
                and 0 <= indices[0] <= indices[-1] < e8.COUNTS["full"][split],
                "Invalid smoke cohort",
            )
        else:
            require(indices == list(range(len(rows))), f"{split}: invalid main cohort")
    types = Counter(r["qtype"] for r in data["sa1b_hd"])
    require(
        (types["count"], types["relpos"]) == ((624, 281) if mode == "full" else (4, 4)),
        "Invalid SA-1B question mix",
    )
    require(
        [[r["source_index"], r["image"]] for r in extra] == manifest,
        "Reserve manifest mismatch",
    )
    seen = {r["image"] for r in data["sa1b_hd"]}
    last = -1
    for r in extra:
        index = r["source_index"]
        require(
            r["image"] not in seen
            and index > last
            and (index == 0 or index > n)
            and r["qtype"] == "count"
            and sorted(r["options"]) == [2, 3, 4, 5],
            "Reserve overlap or invalid fixed options",
        )
        seen.add(r["image"])
        last = index
    return mode, data, extra


def report(label, rows, mc, brief):
    print(f"\n{label} n={len(rows)} images={len({r['image'] for r in rows})}")
    for letter, key in zip("ABCDE", e8.ARMS):
        print(f"  {letter} {key:16} {absolute(rows, key, mc)}")
    for title, ref, key in COMPARISONS:
        print(f"  {title:18} {paired(rows, ref, key, mc, diagnostics=not brief)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", choices=e8.COUNTS)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    mode, data, extra = validate(args.directory)
    require(args.expect in (None, mode), f"Expected {args.expect}, got {mode}")
    print("8B paired 95% image bootstrap. Positive = higher MC / lower CE.")
    if mode == "smoke":
        print("Smoke checks execution only.")
    for split, rows in data.items():
        mc = split == "sa1b_hd"
        report(split, rows, mc, args.brief)
        native = [
            r
            for r in rows
            if all(a > b for a, b in zip(r["original_size"], r["lr_size"]))
        ]
        print(f"  native larger on both axes n={len(native)} of {len(rows)}")
        if 0 < len(native) < len(rows):
            print("  D-C native larger", paired(native, e8.LOW, e8.HIGH, mc))
        if mc:
            for kind in sorted({r["qtype"] for r in rows}):
                sample = [r for r in rows if r["qtype"] == kind]
                if not args.brief or kind == "count":
                    report(f"sa1b_hd/{kind}", sample, True, args.brief)
                if kind == "count":
                    audit(sample, e8.ARMS, args.brief)
                    if not args.brief:
                        for name in e8.ARMS:
                            freq = Counter(
                                r["options"][r["scores"][name]["top"]] for r in sample
                            )
                            print(
                                f"  {name} predicted counts {dict(sorted(freq.items()))}"
                            )
    if mode == "full":
        print(
            f"\nreserve n={len(extra)} (other SA-1B eval images, fixed options 2-5, diagnostic only)"
        )
        if extra:
            audit(extra, e8.ARMS, args.brief)
    print(
        f"\nPASS {mode}: 8B both splits, matched four-window prompts, budgets and image separation"
    )


if __name__ == "__main__":
    main()
