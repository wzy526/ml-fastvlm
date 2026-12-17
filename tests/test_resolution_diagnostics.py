"""Offline E3.5 diagnostics and the E4 window interventions."""

import json
import subprocess
import sys

import pytest
from test_resolution_launch import sweep_shard


def test_projected_area_deduplicates_overlap_clips_and_distinguishes_centres():
    from scripts.resolution_geometry import describe

    # Visible union is [0, .75] x [0, .5]. Both centres are in the crop.
    boxes = [[-0.3, 0, 0.5, 0.5], [0.25, 0, 0.75, 0.5]]
    stats = describe(boxes, (0, 0, 0.625, 1))
    assert stats["centres"] == 1 and not stats["complete"]
    assert stats["cells"] == pytest.approx(200)
    assert describe(boxes, (0, 0, 1, 1))["cells"] == pytest.approx(150)
    assert describe(boxes, (0, 0, 1, 1))["complete"]
    assert describe(boxes, (0.1, 0.6, 1, 1))["cells"] == 0
    assert describe(boxes, (0, 0, 0.3, 0.5))["centres"] == 0.5


def test_oracles_exclude_gt_and_keep_shared_rescues_separate():
    from scripts.ablation.check_resolution35 import complementarity

    rows = [
        {"scores": {k: {"correct": x} for k, x in zip(("LR-only", "a", "b", "gt-native"), flags)}}
        for flags in [(1, 0, 0, 1), (0, 1, 0, 1), (0, 1, 1, 1), (0, 0, 0, 1)]
    ]
    stats = complementarity(rows, ("a", "b"))
    assert stats == {"rescued": 2, "shared": 1, "oracle": 0.5, "with_skip": 0.75}
    assert complementarity(rows, ("b",))["with_skip"] == 0.5


def test_option_mass_decomposition_resamples_whole_images():
    from scripts.ablation.check_resolution35 import mass_gain

    scores = {"x": {"ce": 2.5, "option_ce": 1}, "y": {"ce": 2, "option_ce": 1.25}}
    rows = [{"image": "same", "scores": scores}] * 2
    stat = mass_gain(rows, "x", "y")
    assert stat["mean"] == pytest.approx(0.75) and stat["ci"] is None
    assert "mass" not in scores["x"]


def test_offline_e35_acceptance_and_mode_guard(tmp_path):
    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("2")
    for rank in range(2):
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(sweep_shard("smoke", rank, 2)))
    cmd = [sys.executable, "scripts/ablation/check_resolution35.py", str(tmp_path), "--expect"]
    out = subprocess.run([*cmd, "smoke"], text=True, capture_output=True, check=True).stdout
    assert all(s in out for s in ("PASS smoke", "all-box", "cells", "shared", "option_CE", "mass"))
    assert "GT minus CN detail" in out
    assert "MC" not in out.split("viscot  n=")[1]
    assert subprocess.run([*cmd, "full"], capture_output=True, check=False).returncode != 0
    (tmp_path / "rank-1.json").unlink()
    assert subprocess.run([*cmd, "smoke"], capture_output=True, check=False).returncode != 0


def test_factorial_changes_only_requested_dimensions():
    from scripts.resolution_geometry import factorial_windows

    gt = (0.25, 0.25, 0.5, 0.75)
    cn = (0.375, 0.25, 0.875, 0.5)
    arms, shifted, capped = factorial_windows(gt, cn)
    assert arms == {
        "A": gt,
        "B": (0.125, 0.375, 0.625, 0.625),
        "C": (0.5, 0.125, 0.75, 0.625),
        "D": cn,
        "E": (0.125, 0, 0.625, 1),
        "F": (0.5, 0.3125, 0.75, 0.4375),
    }
    assert not shifted and not capped
    changed, _, _ = factorial_windows((0.05, 0.05, 0.7, 0.7), cn)
    assert all(arms[k] == changed[k] for k in ("D", "F"))


def test_inward_translation_and_oversized_scales_are_flagged():
    from scripts.resolution_geometry import factorial_windows

    arms, shifted, capped = factorial_windows((0, 0, 0.75, 0.125), (0.75, 0.5, 1, 1))
    assert arms["B"] == (0.25, 0, 0.5, 0.5)
    assert arms["C"] == (0.25, 0.6875, 1, 0.8125)
    assert arms["E"] == (0, 0, 1, 0.25)
    assert set(shifted) == {"B", "C", "E"} and set(capped) == {"E"}


def test_identical_boxes_do_not_move_fractional_edges():
    from scripts.resolution_geometry import describe, factorial_windows

    # Reconstructing the left edge from centre and width can change floor(x * image.width).
    box = (0.1, 0.2, 0.5, 0.7)
    arms, _, _ = factorial_windows(box, box)
    assert arms["A"] == arms["B"] == arms["C"] == arms["D"] == box
    assert describe([box], box)["cells"] == 400


def test_interactions_use_paired_differences_before_bootstrap():
    from scripts.ablation.check_resolution4 import effects

    scores = {
        f"{k}-{level}": {"ce": ce, "correct": ce < 2}
        for k, pair in zip("ABCD", [(3, 1), (3, 2), (4, 3), (6, 5)])
        for level, ce in zip(("640", "native"), pair)
    }
    rows = [{"scores": scores, "image": "x"}]
    result = effects(rows, (("D", "B"),), "ce")
    assert [s["mean"] for s in result] == [3, 3, 0]
    result = effects(rows, (("B", "A"), ("C", "D")), "ce")
    assert [s["mean"] for s in result] == [-2, -1, 1]
    mc = effects(rows, (("B", "A"), ("C", "D")), "correct")
    assert [s["mean"] for s in mc] == [0, 100, 100]


def test_real_prefill_matches_e3_anchors_and_keeps_positions(tmp_path):
    from unittest.mock import patch

    import numpy as np
    import torch
    from PIL import Image
    from test_resolution_probe import tiny_backbone

    from scripts import resolution_probe as probe

    backbone, processor = tiny_backbone(tmp_path)
    path = tmp_path / "factor.png"
    Image.fromarray(np.random.default_rng(7).integers(0, 255, (276, 420, 3), dtype=np.uint8)).save(path)
    row = {"path": str(path), "q": "What color", "a": "red color", "boxes": [[0.2, 0.3, 0.4, 0.5]]}

    def locate(lr, question):
        assert question == "What color"
        return {"cn_union": (0.35, 0.4, 0.75, 0.7)}

    e3 = probe.evaluate(backbone, processor, row, "viscot", grid=2, locators=locate)
    with patch.object(backbone, "forward", wraps=backbone.forward) as forward:
        e4 = probe.evaluate(backbone, processor, row, "viscot", grid=2, locators=locate, factorial=True)
    assert len(e4["scores"]) == 13
    assert e4["scores"]["LR-only"] == e3["scores"]["LR-only"]
    for level in ("640", "native"):
        for arm, key in [("A", "gt"), ("D", "cn_union")]:
            assert e4["scores"][f"{arm}-{level}"] == e3["scores"][f"{key}-{level}"]
    inputs = [c.kwargs for c in forward.call_args_list][1:]
    assert len(inputs) >= 6
    for x in inputs:
        assert x["mm_token_type_ids"].sum() == 4 + e4["lr_tokens"]
        torch.testing.assert_close(x["position_ids"], inputs[0]["position_ids"])
