"""LR sweep, actual multi-image prompts, timing boundaries, and paired E5 checks."""

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import resolution_probe as probe
from scripts.resolution_locators import Locators, decode


def test_grids_union_and_permutation():
    from scripts.resolution5 import crop_grid, crop_spec, xy_text
    from scripts.resolution_locators import cn_boxes

    assert [crop_grid(i) for i in range(1, 5)] == [
        (20, 20),
        (14, 14),
        (12, 11),
        (10, 10),
    ]
    cn = torch.zeros(20, 20, 5)
    cn[..., 0] = -20
    cn[1, 2] = torch.tensor([4, 0, 0, 0.5, 0.5])
    cn[3, 15] = torch.tensor([3, 0, 0, 0.5, 0.5])
    boxes = cn_boxes(cn)
    assert len(boxes) == 2
    assert boxes[0] == pytest.approx([0.1, 0.05, 0.15, 0.1])
    target = [0.1, 0.1, 0.3, 0.3]
    union = decode(cn[..., 0], cn, cn[..., 0])["cn_union"]
    assert crop_spec("cn-hr", target, boxes) == ([union], None)
    assert crop_spec("cn-xy", target, boxes) == ([union], [union])
    assert crop_spec("multi", target, boxes) == (boxes, None)
    assert crop_spec("multi-xy", target, boxes) == (boxes, boxes)
    assert crop_spec("multi-swap", target, boxes) == (boxes, boxes[::-1])
    assert xy_text(boxes[0]) == "[0100,0050,0150,0100]"
    assert crop_spec("gt-hr", target, boxes) == ([target], None)


def test_real_first_token_and_untimed_pairing(tmp_path):
    from test_resolution_probe import tiny_backbone

    from llava.model.where_dat import _WhereXAttnHead
    from scripts.resolution5 import crop_spec, evaluate_level, run_view

    backbone, processor = tiny_backbone(tmp_path)
    for name, n in (("where", 1), ("cn", 5)):
        head = _WhereXAttnHead(64, 64, d=16, layers=1, heads=2, n_out=n)
        torch.save(head.state_dict(), tmp_path / name)
        (tmp_path / (name + ".json")).write_text(json.dumps({"d": 16, "layers": 1, "heads": 2}))
    processor.image_processor.size = {
        "shortest_edge": 28**2,
        "longest_edge": 640 * 28**2,
    }
    loc = Locators(
        backbone,
        processor,
        tmp_path / "where",
        tmp_path / "cn",
        where_layer=1,
        rel_layer=1,
    )
    original = Image.fromarray(np.random.default_rng(0).integers(0, 255, (784, 840, 3), dtype=np.uint8))
    path = tmp_path / "test.png"
    original.save(path)
    row = {
        "path": str(path),
        "q": "What color",
        "a": "red color",
        "boxes": [[0.1, 0.2, 0.4, 0.6]],
    }
    ref = probe.evaluate(backbone, processor, row, "viscot")
    # The equal-budget global control must be allowed to exceed the old cap.
    processor.image_processor.size = {
        "shortest_edge": 28**2,
        "longest_edge": 2960 * 28**2,
    }
    lr = original.resize(ref["lr_size"], Image.BICUBIC)
    assert loc.boxes(lr, row["q"])
    assert loc(lr, row["q"])["cn_union"] == pytest.approx(
        crop_spec("cn-hr", None, loc.boxes(lr, row["q"]))[0][0]
    )
    boxes = [(0, 0, 0.25, 0.25), (0.5, 0.5, 0.75, 0.75)]
    labels = torch.tensor([9, 8])
    with patch.object(loc, "boxes", return_value=boxes) as predict:
        result = evaluate_level(
            backbone,
            processor,
            loc,
            original,
            row["q"],
            ref["target"],
            640,
            labels,
            None,
        )
        assert predict.call_count == 1
        assert result["lr_tokens"] == ref["lr_tokens"]
        for key, old in (
            ("single", "LR-only"),
            ("gt-lr", "LR-Crop"),
            ("gt-hr", "HR-Crop"),
        ):
            assert result["scores"][key]["ce"] == pytest.approx(ref["scores"][old]["ce"], abs=2e-5)
        with patch.object(backbone, "forward", wraps=backbone.forward) as forward:
            with patch.object(
                processor, "apply_chat_template", wraps=processor.apply_chat_template
            ) as template:
                for method in ["multi-xy", "multi-swap", "single"]:
                    run_view(
                        backbone,
                        processor,
                        loc,
                        original,
                        row["q"],
                        ref["target"],
                        640,
                        method,
                    )
            assert predict.call_count == 3  # recompute for each timed CN arm, never for single
            a, b, single = [c.kwargs for c in forward.call_args_list]
            assert a["use_cache"] and a["logits_to_keep"] == 1
            assert a["image_grid_thw"].tolist()[1:] == [[1, 28, 28], [1, 28, 28]]
            torch.testing.assert_close(a["pixel_values"], b["pixel_values"])
            assert single["input_ids"].shape[1] == result["scores"]["single"]["prompt_tokens"]
            msgs = [c.args[0][1]["content"] for c in template.call_args_list]
            assert "[0000,0000,0250,0250]" in str(msgs[0])
            assert str(msgs[1]).index("0500,0500") < str(msgs[1]).index("0000,0000")
            assert sum(c["type"] == "image" for c in msgs[0]) == 3
            assert "0250,0250" not in str(msgs[-1])


def test_benchmark_interleaves_and_excludes_warmup():
    from scripts.resolution5 import benchmark

    calls = []
    times = benchmark(
        lambda b, m: calls.append((b, m)),
        [320, 640],
        ["single", "cn-hr"],
        repeats=3,
        warmup=True,
        seed=10,
        sync=lambda: None,
    )
    assert len(calls) == 16
    assert len(set(calls[:4])) == 4 and calls[4:8] != calls[8:12]
    assert all(len(x) == 3 and min(x) > 0 for group in times.values() for x in group.values())


def test_paired_interactions_and_strict_filter():
    from scripts.ablation.check_resolution5 import gain_change, strict

    scores = {
        "640/single": {"ce": 2},
        "640/gt-hr": {"ce": 1},
        "2560/single": {"ce": 1},
        "2560/gt-hr": {"ce": 0.75},
    }
    rows = [{"image": str(i), "scores": scores} for i in range(3)]
    assert gain_change(rows, 2560, "single", "gt-hr", "ce")["mean"] == -0.75
    row = {
        "original_size": [900, 900],
        "levels": {str(b): {"lr_size": [x, x]} for b, x in zip((320, 640, 1280, 2560), (100, 200, 400, 800))},
    }
    assert strict(row)
    row["original_size"][1] = 800
    assert not strict(row)


def lr_shard(mode, rank, world):
    from test_resolution_launch import shard

    from scripts.resolution5 import ARMS, BUDGETS, TIMED, TIMING, protocol

    data = shard(mode, rank, world)
    data.update(locators=["where", "cn"], lr_budget=list(BUDGETS), protocol=protocol(mode), gpu="test GPU")
    n, repeats = TIMING[mode]
    for split, rows in data["splits"].items():
        for row in rows:
            row.update(levels={}, ms={}, qtype="relpos", original_size=[3200, 3200])
            for k in ("lr_size", "lr_tokens", "wrong", "second_tokens", "scores"):
                del row[k]
            for b in BUDGETS:
                scores = {}
                for m in ARMS:
                    tokens = int(np.sqrt(b + 400 if m == "global" else b)) ** 2
                    if m not in ("single", "global"):
                        tokens += 392 if m.startswith("multi") else 400
                    hit = m in ("gt-hr", "multi-xy")
                    scores[m] = {
                        "ce": 1 if hit else 2,
                        "visual_tokens": tokens,
                        "prompt_tokens": tokens + 80,
                    }
                    if split == "sa1b_hd":
                        scores[m].update(correct=hit, option_ce=0.5, margin=1 if hit else -1)
                    if m == "cn-xy":
                        scores[m]["xy"] = ["[0000,0000,0700,0700]"]
                    if m in ("multi-xy", "multi-xy-lr", "multi-swap"):
                        labels = ["[0000,0000,0200,0200]", "[0500,0500,0700,0700]"]
                        scores[m]["xy"] = labels[::-1] if m == "multi-swap" else labels
                side = int(np.sqrt(b))
                row["levels"][str(b)] = {
                    "lr_size": [side * 32] * 2,
                    "lr_tokens": side**2,
                    "scores": scores,
                    "boxes": [[0, 0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]],
                }
                if row["index"] < n:
                    row["ms"][str(b)] = {m: [float(10 + i)] * repeats for i, m in enumerate(TIMED)}
    return data


@pytest.mark.parametrize(
    "bad", ["negative", "nan", "missing", "budget", "boxes", "protocol", "swap", "grid", "mislabel"]
)
def test_invalid_shards_rejected(tmp_path, bad):
    from scripts.ablation import check_resolution5 as check

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    data = lr_shard("smoke", 0, 1)
    row = data["splits"]["sa1b_hd"][1]
    level = row["levels"]["640"]
    if bad in {"negative", "nan"}:
        row["ms"]["640"]["multi"] = [-1 if bad == "negative" else float("nan")]
    elif bad == "missing":
        del row["ms"]["320"]
    elif bad == "budget":
        level["scores"]["multi"]["visual_tokens"] += 1
    elif bad == "boxes":
        level["boxes"][0][0] = -0.1
    elif bad == "protocol":
        data["protocol"]["repeats"] = 4
    elif bad == "swap":
        level["scores"]["multi-swap"]["prompt_tokens"] += 10
    elif bad == "grid":
        level["lr_size"] = [640, 640]
    elif bad == "mislabel":
        level["scores"]["multi-swap"]["xy"].reverse()
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check.validate(tmp_path)


def test_compact_summary_and_changed_signs(tmp_path, capsys):
    from scripts.ablation import check_resolution5 as check

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    data = lr_shard("smoke", 0, 1)
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    _, results = check.validate(tmp_path)
    check.brief("sa1b_hd", results["sa1b_hd"])
    out = capsys.readouterr().out
    assert "relpos" in out and "swap" in out and "P50/P90" in out and "2560" in out
    assert "+100.0000" in out
    check.brief("viscot", results["viscot"])
    assert "relpos" not in capsys.readouterr().out


def test_real_multicrop_end_to_end_and_no_answer_in_ttft(tmp_path):
    from test_resolution_probe import tiny_backbone

    from scripts import resolution5
    from scripts.ablation.check_resolution5 import validate_row

    backbone, processor = tiny_backbone(tmp_path)
    processor.image_processor.size = {
        "shortest_edge": 28**2,
        "longest_edge": 2960 * 28**2,
    }
    path = tmp_path / "sample.png"
    Image.new("RGB", (168, 224), "green").save(path)
    row = {
        "path": str(path),
        "q": "What color",
        "a": "red color",
        "boxes": [[0.1, 0.1, 0.4, 0.4]],
    }

    class FixedPeaks:
        def boxes(self, lr, question):
            return [
                (0.0, 0.0, 0.4, 0.4),
                (0.25, 0.25, 0.5, 0.5),
                (0.75, 0.75, 1.0, 1.0),
            ]

    with patch.object(torch.cuda, "synchronize", return_value=None):
        actual = resolution5.evaluate(backbone, processor, FixedPeaks(), row, "viscot", "smoke", 0, False)
    actual = json.loads(json.dumps(actual, allow_nan=False))
    validate_row(dict(actual, index=0), "viscot", 28, "smoke")
    for level in actual["levels"].values():
        assert level["scores"]["multi-xy"]["visual_tokens"] == 48 + 396
        assert level["scores"]["multi-xy"]["ce"] == pytest.approx(level["scores"]["multi-xy-lr"]["ce"])
