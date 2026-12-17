"""Validate one experiment-1 run and print comparable per-map results. Standard library only."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(path, expected, paired):
    data = json.loads(path.read_text())
    rows, layers = data["rows"], data["layers"]
    require(layers and len(set(layers)) == len(layers), "Missing/duplicate full-attention layers")
    require(len(rows) == data["held"] == expected > 0, f"{path}: expected {expected} rows")
    require([r["index"] for r in rows] == list(range(expected)), "Incomplete or duplicated shard")
    names = ["centre", "where_head", "centernet"]
    for i in layers:
        names.extend([f"attn{i}_last", f"rel{i}_last", f"attn{i}_text", f"rel{i}_text"])
    names.extend(f"sim{i}" for i in sorted(set(layers + [data["where_layer"]])))
    pairs = [r["pair"] for r in rows if r.get("pair")]
    require(len(pairs) <= data["pair_candidates"] <= len(rows), "Invalid pair counts")
    require(bool(pairs) == paired, f"{path}: unexpected or missing same-image pairs")
    for maps, fields in [(r["intr"], ("top_in", "near", "dist", "found", "all", "mass")) for r in rows] + [
        (pair, ("choice", "both", "match", "peak_both")) for pair in pairs
    ]:
        require(set(maps) == set(names), f"{path}: missing or unexpected maps {set(names) ^ set(maps)}")
        for name, metrics in maps.items():
            for field in fields:
                v = metrics[field]
                require(
                    math.isfinite(v) and v >= 0 and (field == "dist" or v <= 1.00001),
                    f"{path}: invalid {name}.{field} = {v}",
                )
    control = {"choice": 0.5, "both": 0.0, "match": 0.5, "peak_both": 0.0}
    for row in rows:
        if not row.get("pair"):
            continue
        actual = row["pair"]["centre"]
        if actual != control:
            mismatches = ", ".join(
                f"centre.{k}={actual.get(k)} (expected {control.get(k)})"
                for k in sorted(set(actual) | set(control)) if actual.get(k) != control.get(k)
            )
            raise ValueError(f"{path}: row {row['index']} failed static negative control: {mismatches}")
    return data, names, pairs


def summarize(name, data, names, pairs):
    rows = data["rows"]
    print(f"\n{name}   n={len(rows)}   LR={data['lr_tok']}   full layers (zero-based)={data['layers']}")
    print("Rates in %, median distance in LR cells. 'all4' means every target found with four peaks.")
    print(f"{'map':<16}   inBox   near   medD  found4   all4   mass")
    for key in names:
        ms = [r["intr"][key] for r in rows]
        values = [
            median(m[field] for m in ms) if field == "dist" else 100 * mean(m[field] for m in ms)
            for field in ("top_in", "near", "dist", "found", "all", "mass")
        ]
        print(f"{key:<16} " + " ".join(f"{x:6.2f}" for x in values))
    if not pairs:
        return
    print(f"\nSame image, different nouns   n={len(pairs)}/{data['pair_candidates']} image pairs")
    print(
        "choice = correct object per prompt, both = both strict, match = joint assignment, peakBoth = both peaks"
    )
    print(f"{'map':<16}  choice   both  match peakBoth")
    for key in names:
        values = [100 * mean(p[key][f] for p in pairs) for f in ("choice", "both", "match", "peak_both")]
        print(f"{key:<16} " + " ".join(f"{x:6.2f}" for x in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    mode = (root / "mode").read_text().strip()
    require(mode in ("smoke", "full"), "Invalid run mode")
    source = root / "viscot.source"
    if source.is_file():
        require(mode == "smoke", "Full runs cannot reuse VisCoT")
        print(f"Reusing unpaired VisCoT from smoke run {source.read_text().strip()}")
    reports = {}
    for name in ("sa1b_hd", "viscot"):
        n = int((root / f"{name}.expected").read_text())
        if mode == "smoke":
            require(n == 16, "Expected 16 rows per smoke split")
        reports[name] = validate(root / f"{name}.json", n, name == "sa1b_hd")
    for field in ("layers", "where_layer", "lr_tok", "neutral", "seed"):
        require(reports["sa1b_hd"][0][field] == reports["viscot"][0][field], f"Inconsistent {field}")
    for name, report in reports.items():
        summarize(name, *report)
    print(f"\nPASS {mode}: both splits, complete maps, finite metrics, valid pairs and static control")


if __name__ == "__main__":
    main()
