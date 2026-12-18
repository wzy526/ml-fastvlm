"""Quality-only E7 controls, answer isolation and real Qwen forward passes on CPU."""

import copy
import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

BOXES = [[0, 0, 0.25, 0.5], [0.5, 0.5, 1, 1], [0, 0.5, 0.25, 1], [0.5, 0, 1, 0.25]]


def test_peaks_keep_low_confidence_windows_without_padding_or_changing_old_decoder():
    from scripts.resolution_locators import cn_boxes, cn_peaks

    cn = torch.zeros(8, 8, 5)
    cn[..., 0] = -20
    for point, value in zip([(1, 1), (4, 1), (1, 4), (4, 4)], [7, 6, 3, 1]):
        cn[point][0] = value
    boxes, probs, k = cn_peaks(cn)
    assert k == 2 and len(boxes) == 4
    assert boxes[:k] == cn_boxes(cn)
    assert [b[0] for b in boxes] == [0.0625, 0.0625, 0.4375, 0.4375]
    assert probs[1] / probs[0] == pytest.approx(np.exp(-1))


def test_background_avoids_all_targets_and_abstains_when_impossible():
    from scripts.resolution7 import background

    targets = [[0, 0, 0.2, 1], [0.8, 0, 1, 1]]
    bg = background(BOXES[:2], targets, "image")
    assert bg == background(BOXES[:2], targets, "image")
    assert len(bg) == 2
    for (x, y, r, b), w in zip(bg, [0.25, 0.5]):
        assert 0.2 <= x < r <= 0.8 and 0 <= y < b <= 1
        assert (r - x, b - y) == pytest.approx((w, 0.5))
    assert background(BOXES[:1], [[0, 0, 1, 1]], "x") is None


def test_mrope_maps_patch_centres_preserving_text_global_and_time():
    from scripts.resolution7 import remap

    # Full 2x4 grid starting at 3, then two 1x1 crops and a final text token.
    pos = torch.arange(16).repeat(3, 1, 1)
    pos[1:, 0, 3:11] = torch.tensor([[3] * 4 + [4] * 4, [3, 4, 5, 6] * 2])
    slots = torch.tensor([*range(3, 11), 12, 14])
    boxes = [[0, 0, 0.5, 1], [0.5, 0, 1, 1]]
    actual = remap(pos, slots, (4, 2), (1, 1), boxes, "global")
    assert actual[1:, 0, [12, 14]].tolist() == [[3.5, 3.5], [3.5, 5.5]]
    assert torch.equal(actual[0], pos[0])
    assert torch.equal(actual[:, :, :12], pos[:, :, :12])
    assert torch.equal(actual[:, :, 15:], pos[:, :, 15:])
    mixed = remap(pos, slots, (4, 2), (1, 1), boxes[::-1], "hybrid")
    assert mixed[2, 0, 12] == (12 + 5.5) / 2
    assert pos[2, 0, 12] == 12


def test_router_is_grouped_and_label_free_at_test_time():
    from scripts.ablation.check_resolution6b import CANDIDATES
    from scripts.resolution7_router import features, route

    rows = []
    for i in range(40):
        high = (i // 2) % 2
        obs = {
            key: {"top": j, "confidence": 0.6 + 0.3 * high, "entropy": 0.5, "gap": 0.3}
            for j, key in enumerate(CANDIDATES)
        }
        rows.append(
            {
                "image": str(i // 2),
                "observations": obs,
                "hidden": [1] * 64,
                "cn": BOXES[:2],
                "peaks": [0.4, 0.25, 0.01, 0.001],
                "scores": {
                    key: {"correct": (j == high), "ce": 10}
                    for j, key in enumerate(CANDIDATES)
                },
            }
        )
    folds, decisions = route(rows, True)
    assert len(set(folds)) == 5
    assert all(folds[i] == folds[i + 1] for i in range(0, 40, 2))
    assert decisions["pre-confidence"] == [CANDIDATES[(i // 2) % 2] for i in range(40)]
    altered = copy.deepcopy(rows)
    for i, r in enumerate(altered):
        if folds[i] == folds[0]:
            for s in r["scores"].values():
                s["correct"] = not s["correct"]
                s["ce"] = 0.0
            r["qtype"] = "count"
            r["answer_tokens"] = 50
    assert features(rows[0]) == features(altered[0])
    _, again = route(altered, True)
    for key, picks in decisions.items():
        assert all(picks[i] == again[key][i] for i in range(40) if folds[i] == folds[0])
    altered[0]["observations"][CANDIDATES[-1]]["confidence"] = 0.01
    for key, values in features(rows[0]).items():
        if key.startswith("pre-"):
            assert features(altered[0])[key] == values
    for r in rows:
        for s in r["scores"].values():
            s["ce"] = 0.1 if s["correct"] else 2.0
            del s["correct"]
    assert route(rows, False)[1]["pre-confidence"] == decisions["pre-confidence"]


@pytest.fixture
def micro(tmp_path):
    from test_resolution_probe import tiny_backbone

    from scripts import resolution7 as e7
    from scripts.ablation.check_resolution7 import validate_row

    model, proc = tiny_backbone(tmp_path)
    proc.tokenizer.add_tokens(["A", "B"])
    model.model.resize_token_embeddings(len(proc.tokenizer))
    area = model.factor**2
    proc.image_processor.size = {"shortest_edge": area, "longest_edge": 2560 * area}
    path = tmp_path / "sample.png"
    Image.fromarray(
        np.random.default_rng(1).integers(0, 255, (112, 168, 3), dtype=np.uint8)
    ).save(path)
    locator = Mock()
    locator.peaks.return_value = (BOXES, [0.4, 0.25, 0.01, 0.001], 2)

    def run(kind, answer="B"):
        split = "viscot" if kind == "other" else "sa1b_hd"
        row = {
            "path": str(path),
            "q": "What color\n(A) 5\n(B) 2",
            "a": answer,
            "boxes": BOXES[:2],
            "qtype": kind,
        }
        result = json.loads(
            json.dumps(e7.evaluate(model, proc, locator, row, split), allow_nan=False)
        )
        result.update(index=0, source_index=0)
        validate_row(result, split, model.factor)
        return result

    return run


def test_real_count_controls_and_protocol_corruption(micro):
    from scripts.ablation.check_resolution7 import validate_row

    row = micro("count")
    s = row["scores"]
    assert row["number"] == 2
    assert s["k-only"]["visual_tokens"] == s["boxes-only"]["visual_tokens"] == 24
    assert s["blank-id"]["visual_tokens"] == s["real-id"]["visual_tokens"] == 416
    assert s["fixed4-xy"]["visual_tokens"] == s["fixed4-blank"]["visual_tokens"] == 424
    assert s["k-only"]["prompt_tokens"] > s["1280/single"]["prompt_tokens"]
    assert s["fixed4-xy"]["prompt_tokens"] == s["fixed4-blank"]["prompt_tokens"]
    for key, value in [
        ("peaks", [1, 0, 0, 0]),
        ("number", 99),
        ("hidden", [float("nan")] * 64),
    ]:
        with pytest.raises(ValueError):
            validate_row(dict(row, **{key: value}), "sa1b_hd", 28)
    s["fixed4-xy"]["visual_tokens"] -= 1
    with pytest.raises(ValueError):
        validate_row(row, "sa1b_hd", 28)


def test_real_spatial_controls_have_matched_grids_and_swap(micro):
    from scripts.ablation.check_resolution7 import validate_row

    row = micro("relpos")
    scores = row["scores"]
    for src in ("cn", "gt"):
        for cue in ("number", "color", "grid", "global", "hybrid", "xy"):
            a, b = (scores[f"{src}-{cue}{suffix}"] for suffix in ("", "-swap"))
            assert a["visual_tokens"] == b["visual_tokens"] == 416
            assert a["prompt_tokens"] == b["prompt_tokens"]
            assert a["mapping"] == [0, 1] and b["mapping"] == [1, 0]
    scores["gt-global-swap"]["mapping"] = [0, 1]
    with pytest.raises(ValueError):
        validate_row(row, "sa1b_hd", 28)


def test_observations_invariant_to_reference_even_for_multitoken_viscot(micro):
    a, b = micro("other", "red color"), micro("other", "What")
    assert a["observations"] == b["observations"] and a["hidden"] == b["hidden"]
    assert a["scores"] != b["scores"]
    assert len(a["scores"]) == 6 and len(a["hidden"]) == 64


def quality_shard(mode, rank, world):
    from test_resolution_launch import shard

    from scripts import resolution7 as e7
    from scripts.ablation.check_resolution6b import BASE, CANDIDATES, HIGH

    data = shard(mode, rank, world)
    data.update(locators=["where", "cn"], lr_budget=1280, protocol=e7.PROTOCOL)
    for split in data["splits"]:
        rows = []
        sa = split == "sa1b_hd"
        for i in range(rank, e7.COUNTS[mode][split], world):
            nc, nr = (624, 281) if mode == "full" else (4, 4)
            kind = (
                ("count" if i < nc else "relpos" if i < nc + nr else "color")
                if sa
                else "other"
            )
            row = {
                "index": i,
                "source_index": i,
                "qtype": kind,
                "image": str(i // 2),
                "original_size": [1120, 1120],
                "lr_size": [1120, 1120],
                "cn": BOXES[:2],
                "four": BOXES,
                "peaks": [0.4, 0.25, 0.01, 0.001],
                "answer_tokens": 1,
                "observations": {
                    k: {"top": 0, "confidence": 0.6, "entropy": 0.7, "gap": 0.2}
                    for k in CANDIDATES
                },
                "hidden": [0] * 64,
            }
            scores = {}

            def add(name, n, *, scores=scores, sa=sa, **kw):
                s = dict(ce=0.9, prompt_tokens=n + 100, visual_tokens=n, **kw)
                if sa:
                    s.update(correct=True, margin=0.5, option_ce=0.6)
                scores[name] = s

            for name in CANDIDATES:
                add(
                    name,
                    {
                        "640/single": 625,
                        BASE: 1225,
                        "2560/single": 1225,
                        e7.UNION: 1625,
                    }.get(name, 1617),
                )
            if kind == "count":
                row.update(
                    number=2,
                    targets=BOXES[:2],
                    background=e7.background(BOXES[:2], BOXES[:2], row["image"]),
                )
                for key in e7.COUNT:
                    add(
                        key,
                        1225
                        if key.endswith("only")
                        else 1625
                        if key.startswith("fixed4")
                        else 1617,
                    )
                if row["background"]:
                    add("background-id", 1617)
            if kind == "relpos":
                row.update(targets=BOXES[:2], gt=e7.gt_windows(BOXES[:2], row["image"]))
                for src in ("cn", "gt"):
                    add(src + "-none", 1617)
                    for style in e7.SPATIAL:
                        add(f"{src}-{style}", 1617, mapping=[0, 1])
                        add(f"{src}-{style}-swap", 1617, mapping=[1, 0])
                assert scores["cn-xy"] == dict(scores[HIGH], mapping=[0, 1])
            row["scores"] = scores
            rows.append(row)
        data["splits"][split] = rows
    return data


def test_smoke_covers_tasks_when_first_eight_do_not():
    from scripts.resolution7 import cohort

    rows = [{"qtype": k} for k in ["color"] * 15 + ["count", "relpos"] * 5]
    assert [i for i, _ in cohort(rows, "sa1b_hd", "smoke")] == list(range(15, 23))


def test_unlabelled_margin_uses_two_largest_candidate_logits():
    from scripts.resolution7 import observation

    out = observation(torch.tensor([12.0, 2.0, 5.0, 6.0]), [1, 3, 2])
    assert out["top"] == 1
    assert out["gap"] == 1.0
    assert out["confidence"] == pytest.approx(
        torch.tensor([2.0, 6.0, 5.0]).softmax(0)[1].item()
    )


def test_overlays_leave_source_and_crop_interior_unchanged():
    from scripts.resolution7 import spatial_input

    full = Image.new("RGB", (128, 128), "white")
    crops = [Image.new("RGB", (128, 128), c) for c in ("blue", "black")]
    for style in ("number", "color"):
        true = spatial_input(full, crops, BOXES[:2], style, [0, 1])
        swapped = spatial_input(full, crops, BOXES[:2], style, [1, 0])
        assert true[0].tobytes() == swapped[0].tobytes() != full.tobytes()
        assert true[1][0].tobytes() != swapped[1][0].tobytes()
        assert true[2] == swapped[2]
        for output in (true, swapped):
            for c, orig in zip(output[1], crops):
                assert (
                    c.crop((20, 20, 108, 108)).tobytes()
                    == orig.crop((20, 20, 108, 108)).tobytes()
                )


def test_report_includes_single_window_questions_in_net_effect(capsys):
    from scripts.ablation.check_resolution7 import report_spatial

    row = quality_shard("smoke", 0, 1)["splits"]["sa1b_hd"][-1]
    row["cn"] = row["cn"][:1]
    row["scores"]["1280/single"]["correct"] = False
    report_spatial([row], True, "smoke")
    lines = capsys.readouterr().out.splitlines()
    assert any(
        "cn-global" in s and "all vs single" in s and "+100.0000" in s for s in lines
    )
    assert any("cn-global" in s and "n=0" in s for s in lines)
