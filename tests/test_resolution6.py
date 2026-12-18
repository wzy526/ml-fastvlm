"""Quality-only E6. No GPUs, production images or new timing samples required."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_complementary_views_do_not_double_count_or_use_gt():
    from scripts.ablation.check_resolution6b import CANDIDATES, analyze

    # Singles rescue the same question, both crops rescue another. One
    # question is uniquely rescued by native crops, one has only GT correct.
    rows = []
    for i, correct in enumerate(([0, 1], [4, 5], [5], [], [1])):
        scores = {
            name: {"correct": j in correct, "ce": 9.0}
            for j, name in enumerate(CANDIDATES)
        }
        scores["1280/gt-hr"] = {"correct": True, "ce": 0.0}
        rows.append({"image": f"im{i // 2}", "scores": scores})
    result = analyze(rows, True)
    assert result["best"] == "1280/single"
    assert result["stages"]["singles"]["value"] == 40
    assert result["stages"]["+multi-lr"]["value"] == 60
    assert result["stages"]["all"]["value"] == 80
    assert result["stages"]["all"]["gain"]["mean"] == 40
    assert result["stages"]["all"]["gain"]["images"] == 3
    assert result["fixed"]["1280/multi-xy"]["unique"] == 1
    assert result["fixed"]["1280/multi-xy"]["wins"] == 2
    assert result["fixed"]["1280/multi-xy"]["losses"] == 2
    assert result["detail"]["mean"] == 20
    assert result["stages"]["all"]["vs_best"]["mean"] == 40


def test_viscot_oracle_minimizes_ce_and_excludes_ties_from_unique():
    from scripts.ablation.check_resolution6b import CANDIDATES, analyze

    rows = [
        {"image": str(i), "scores": {k: {"ce": v} for k, v in zip(CANDIDATES, values)}}
        for i, values in enumerate([[1, 2, 3, 2, 1, 1], [2, 3, 1, 2, 1, 0.5]])
    ]
    results = analyze(rows, False)
    assert results["stages"]["singles"]["value"] == 1.0
    assert results["stages"]["all"]["value"] == 0.75
    assert results["stages"]["all"]["gain"]["mean"] == 1.75
    assert results["fixed"]["1280/multi-xy"]["unique"] == 1
    assert results["best"] == "1280/multi-xy"
    assert results["stages"]["all"]["vs_best"]["mean"] == 0
    assert results["detail"]["mean"] == 0.25


def test_offline_cli_reuses_e5_validates_and_never_imports_torch(tmp_path):
    from test_resolution5 import lr_shard

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("4")
    for rank in range(4):
        shard = lr_shard("smoke", rank, 4)
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(shard))
    (tmp_path / "torch.py").write_text(
        "raise AssertionError('unexpected GPU dependency')"
    )
    import os

    cmd = [
        sys.executable,
        "scripts/ablation/check_resolution6b.py",
        str(tmp_path),
        "--expect",
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )

    def run(mode):
        return subprocess.run(
            cmd + [mode], capture_output=True, text=True, cwd=ROOT, env=env, check=False
        )

    done = run("smoke")
    assert done.returncode == 0, done.stderr
    assert (
        "PASS smoke: 6B" in done.stdout
        and "relpos" in done.stdout
        and "viscot" in done.stdout
    )
    assert "TTFT" not in done.stdout and "gt-hr" not in done.stdout
    assert run("full").returncode != 0
    (tmp_path / "rank-2.json").unlink()
    assert run("smoke").returncode != 0


def test_spatial_cues_preserve_boxes_and_hide_gt_annotation_order():
    from scripts.resolution5 import xy_text
    from scripts.resolution6 import cue, gt_windows, swappable

    a, b = [0, 0.125, 0.25, 0.5], [0.625, 0.375, 1, 1]
    boxes = [a, b]
    tags = [xy_text(x) + " " for x in boxes]
    assert cue("multi", boxes, "im") == {"lead": "", "tags": []}
    assert cue("multi-id", boxes, "im")["tags"] == [" Region 1 ", " Region 2 "]
    true = cue("multi-xy", boxes, "im")
    assert true["tags"] == tags
    assert cue("multi-swap", boxes, "im") == dict(true, tags=tags[::-1])
    wrong = cue("multi-random", boxes, "im")
    assert wrong == cue("multi-random", boxes, "im")
    assert not set(wrong["tags"]).intersection(tags) and len(set(wrong["tags"])) == 2
    assert wrong["lead"] == true["lead"]
    unordered = cue("multi-list", boxes, "im")
    assert unordered == cue("multi-list", [b, a], "im")
    assert not unordered["tags"] and all(
        tag.strip() in unordered["lead"] for tag in tags
    )
    assert gt_windows(boxes, "im") == gt_windows([b, a], "im")
    assert len({str(gt_windows(boxes, str(i))) for i in range(20)}) == 2
    assert gt_windows([[-0.01, 0, 0.2, 0.2]], "im") == [[0, 0, 0.2, 0.2]]
    assert gt_windows([a, b, b, a, b], "im") == []
    assert swappable(boxes) and not swappable([a]) and not swappable([a, a, b])
    assert boxes == [a, b]


def test_real_qwen_spatial_controls_use_identical_pixels(tmp_path):
    from unittest.mock import Mock, patch

    import numpy as np
    import torch
    from PIL import Image
    from test_resolution_probe import tiny_backbone

    from scripts import resolution6 as e6
    from scripts.ablation.check_resolution6a import validate_row

    backbone, processor = tiny_backbone(tmp_path)
    area = backbone.factor**2
    processor.image_processor.size = {
        "shortest_edge": area,
        "longest_edge": e6.BUDGET * area,
    }
    path = tmp_path / "sample.png"
    Image.fromarray(
        np.random.default_rng(3).integers(0, 255, (112, 168, 3), dtype=np.uint8)
    ).save(path)
    a, b = [0.0, 0.0, 0.375, 0.75], [0.50, 0.25, 0.875, 1.0]
    row = {"q": "What color", "a": "red color", "path": str(path), "boxes": [b, a]}
    locator = Mock()
    locator.boxes.return_value = [a, b]
    with (
        patch.object(backbone, "forward", wraps=backbone.forward) as calls,
        patch.object(
            processor, "apply_chat_template", wraps=processor.apply_chat_template
        ) as prompts,
        patch(
            "torch.cuda.synchronize", side_effect=AssertionError("unexpected timing")
        ),
    ):
        result = e6.evaluate(backbone, processor, locator, row, "viscot")
    locator.boxes.assert_called_once()
    assert "ms" not in result
    names = list(result["scores"])
    assert set(names) == {"single", *e6.CN_ARMS, *e6.GT_ARMS}
    assert len(calls.call_args_list) == len(names)
    actual = dict(zip(names, [c.kwargs for c in calls.call_args_list]))
    content = dict(
        zip(names, [c.args[0][1]["content"] for c in prompts.call_args_list])
    )
    for arms in (e6.CN_ARMS, e6.GT_ARMS):
        first = actual[arms[0]]
        for name in arms:
            assert not actual[name]["use_cache"]
            torch.testing.assert_close(
                first["pixel_values"], actual[name]["pixel_values"]
            )
            assert actual[name]["image_grid_thw"].tolist()[1:] == [
                [1, 28, 28],
                [1, 28, 28],
            ]
    assert "Region 1" in str(content["multi-id"])
    assert "0000,0000" not in str(content["multi"])
    assert "0000,0000" in str(content["multi-list"])
    assert content["multi-xy"][-3]["text"] == content["multi-swap"][-5]["text"]
    assert content["multi-xy"][-3]["text"] != content["multi-xy"][-5]["text"]
    assert actual["single"]["image_grid_thw"].shape[0] == 1
    validate_row(
        dict(json.loads(json.dumps(result)), index=0), "viscot", backbone.factor
    )


def test_geometry_matched_pairs_and_image_disjoint_extension():
    from scripts.ablation.check_resolution6a import isolated_pair, new_images

    a, b = [0.1, 0.3, 0.2, 0.4], [0.5, 0.2, 0.7, 0.3]
    r = {"image": "a", "index": 0, "cn": [b, a], "gt": [a, b]}
    assert isolated_pair(r)
    assert not isolated_pair(dict(r, cn=[a, a]))
    assert not isolated_pair(dict(r, cn=[a, [0, 0, 1, 1]]))
    rows = [r, dict(r, index=400), dict(r, index=401, image="b")]
    assert new_images(rows) == [rows[-1]]


def spatial_shard(mode, rank, world):
    from test_resolution_launch import sample, shard

    from scripts import resolution6 as e6
    from scripts.resolution5 import crop_grid

    data = shard(mode, rank, world)
    data.update(locators=["where", "cn"], protocol=e6.PROTOCOL, lr_budget=e6.BUDGET)
    data["splits"]["sa1b_hd"] = [
        sample(i, "sa1b_hd") for i in range(rank, e6.COUNTS[mode]["sa1b_hd"], world)
    ]
    for split, rows in data["splits"].items():
        for row in rows:
            a, b = [0.1, 0.3, 0.2, 0.4], [0.5, 0.2, 0.7, 0.3]
            boxes = [a, b] if split == "sa1b_hd" else [a]
            cn = [b, a] if row["index"] % 3 else [a]
            row.update(
                original_size=[2240, 2240],
                lr_size=[1120, 1120],
                lr_tokens=1225,
                boxes=boxes,
                gt=e6.gt_windows(boxes, row["image"]),
                cn=cn,
                qtype="relpos" if split == "sa1b_hd" else "other",
                scores={},
            )
            for name in ("single", *e6.CN_ARMS, *e6.GT_ARMS):
                regions = (
                    []
                    if name == "single"
                    else row["gt"]
                    if name.startswith("gt-")
                    else cn
                )
                cells = 1225
                if regions:
                    w, h = crop_grid(len(regions))
                    cells += len(regions) * w * h
                text = e6.cue(name, regions, row["image"])
                hit = name.endswith("-xy") and len(regions) == 2
                score = {
                    "ce": 0.5 if hit else 1.0,
                    "cue": text,
                    "visual_tokens": cells,
                    "prompt_tokens": cells + 70,
                }
                if split == "sa1b_hd":
                    score.update(correct=hit, option_ce=0.25, margin=1 if hit else -1)
                row["scores"][name] = score
    return data


@pytest.mark.parametrize(
    "bad", ["swap", "tokens", "order", "missing", "rank", "old", "nan", "k1"]
)
def test_e6a_rejects_broken_shards(tmp_path, bad):
    from scripts.ablation.check_resolution6a import validate

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    data = spatial_shard("smoke", 0, 1)
    r = data["splits"]["sa1b_hd"][1]
    if bad == "swap":
        r["scores"]["multi-swap"]["cue"] = r["scores"]["multi-xy"]["cue"]
    elif bad == "tokens":
        r["scores"]["multi-list"]["visual_tokens"] += 1
    elif bad == "order":
        r["gt"].reverse()
    elif bad == "missing":
        r["scores"].pop("multi-id")
    elif bad == "rank":
        data["splits"]["viscot"].pop()
    elif bad == "old":
        data["protocol"] = "e5"
    elif bad == "nan":
        r["scores"]["gt-multi"]["ce"] = float("nan")
    elif bad == "k1":
        data["splits"]["viscot"][0]["scores"]["multi-swap"]["ce"] = 2
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate(tmp_path)


def test_report_pairing_and_four_rank_smoke(tmp_path, capsys):
    from scripts.ablation import check_resolution6a as check

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("4")
    for rank in range(4):
        (tmp_path / f"rank-{rank}.json").write_text(
            json.dumps(spatial_shard("smoke", rank, 4))
        )
    mode, results = check.validate(tmp_path)
    assert mode == "smoke"
    assert len(results["sa1b_hd"]) == 8
    check.summarize("sa1b_hd", results["sa1b_hd"], brief=True)
    out = capsys.readouterr().out
    assert "relpos" in out and "XY vs swap" in out and "GT minus CN" in out
    assert "n=5" in out and "+100.0000" in out
    assert "TTFT" not in out
    check.summarize("viscot", results["viscot"], brief=False)
    out = capsys.readouterr().out
    assert "MC pp" not in out and "GT minus CN" not in out


def test_worker_uses_spatial_protocol_without_e5_or_timing(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import torch
    from transformers import AutoProcessor

    from scripts import resolution5, resolution6, resolution_locators
    from scripts import resolution_probe as worker

    argv = [
        "probe",
        "--model",
        "m",
        "--sa1b_hd",
        "sa",
        "--viscot",
        "vc",
        "--image_root",
        ".",
        "--out",
        str(tmp_path),
        "--mode",
        "full",
        "--locators",
        "w",
        "cn",
        "--spatial-cues",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("LOCAL_RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "6")
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_name", Mock(return_value="mock"))
    monkeypatch.setattr(worker, "load_backbone", Mock(return_value=Mock(factor=32)))
    factory = Mock()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", factory)
    monkeypatch.setattr(resolution_locators, "Locators", Mock())
    monkeypatch.setattr(
        worker, "held_rows", lambda path, root, split, n: list(range(n))
    )
    monkeypatch.setattr(
        resolution5, "evaluate", Mock(side_effect=AssertionError("E5 must be off"))
    )
    monkeypatch.setattr(
        resolution6, "evaluate", lambda bb, proc, loc, i, split: {"source": i}
    )
    worker.main()
    assert factory.call_args.kwargs["max_pixels"] == 1280 * 32**2
    data = json.loads((tmp_path / "rank-5.json").read_text())
    assert data["lr_budget"] == 1280 and data["protocol"] == resolution6.PROTOCOL
    for key, n in (("sa1b_hd", 1212), ("viscot", 400)):
        assert data["splits"][key] == [
            {"index": i, "source": i} for i in range(5, n, 6)
        ]
