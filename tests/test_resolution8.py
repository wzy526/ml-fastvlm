"""E8 regressions for answer priors, frozen four-window sources and image isolation."""

import copy
import json
from unittest.mock import Mock

import pytest
from PIL import Image
from test_resolution7 import BOXES


def sample(i, value=2, options=(5, 2, 3, 4)):
    return {
        "path": f"/data/image-{i}.png",
        "qtype": "count",
        "q": "How many?\n" + "\n".join(f"({l}) {v}" for l, v in zip("ABCD", options)),
        "a": "ABCD"[options.index(value)],
        "boxes": [BOXES[0]] * value,
    }


def test_e7_join_checks_source_and_numeric_answer():
    from scripts import resolution8 as e8
    from scripts.ablation.check_resolution8a import recover

    qa = sample(3)
    record = {
        "source_index": 1,
        "image": e8.image_id(qa["path"]),
        "qtype": "count",
        "targets": qa["boxes"],
        "number": 2,
        "scores": {},
        "observations": {},
    }
    out = recover([record], [sample(1), qa])
    assert out[0]["options"] == [5, 2, 3, 4]
    for field, value in [
        ("path", "other"),
        ("a", "A"),
        ("boxes", BOXES),
        ("q", qa["q"].replace("(D) 4", "(D) 2")),
    ]:
        with pytest.raises(ValueError):
            recover([record], [sample(1), dict(qa, **{field: value})])


def test_priors_ignore_test_answers_and_group_images():
    from scripts.ablation.check_resolution8a import priors

    rows = [
        {"image": str(i // 2), "number": 2, "options": [3, 4, 2, 1]} for i in range(20)
    ]
    rows[1]["options"] = [5, 6, 4, 3]
    rows[1]["number"] = 4
    predictions = priors(rows)
    assert predictions["pick-2"][0] == 2 and predictions["pick-2"][1] == 5
    assert predictions["oof-options"][0] == 2
    for r in rows[:2]:
        r["number"] = 3
    assert priors(rows)["oof-options"][:2] == predictions["oof-options"][:2]


def test_balancing_keeps_tail_separate_and_uses_paired_sign():
    from scripts.ablation.check_resolution8a import macro, macro_gain

    rows = [
        {
            "image": str(i),
            "number": y,
            "scores": {"hr": {"correct": y == 2}, "blank": {"correct": False}},
        }
        for i, y in enumerate([2] * 8 + [3, 3, 4, 4, 5, 5, 6, 6])
    ]
    assert macro(rows, "hr") == pytest.approx(20)
    assert macro(rows, "hr", grouped=True) == pytest.approx(25)
    gain = macro_gain(rows, "blank", "hr")
    assert gain["mean"] == 25 and gain["ci"] == pytest.approx([25, 25])
    assert macro(rows[:8], "hr", grouped=True) is None
    assert macro_gain(rows[:8], "blank", "hr") is None


def test_reserved_set_excludes_any_main_image_and_fixes_candidates():
    from scripts import resolution8 as e8

    data = [
        sample(1),
        dict(sample(1), qtype="color"),
        sample(2),
        sample(3, 4),
        sample(4, 5),
        sample(4, 3),
        sample(5, 6, (2, 3, 5, 6)),
    ]
    rows = e8.reserve(data, data[1:3])
    assert rows == e8.reserve(data, data[1:3])
    assert [i for i, r in rows] == [2, 3]
    for i, row in rows:
        opts = e8.count_options(row)
        assert sorted(opts) == [2, 3, 4, 5]
        assert opts[ord(row["a"]) - 65] == len(data[i + 1]["boxes"])
    assert "directly" not in data[3]["q"]


def test_lr_global_and_fixed_crop_sources_and_tags():
    from scripts import resolution8 as e8

    lr = Image.new("RGB", (200, 300), "blue")
    native = Image.new("RGB", (500, 800), "red")
    views = e8.views(lr, native, BOXES, 28)
    assert len(views) == 5 and not views[e8.BASE][0]
    for name, color in [
        (e8.GLOBAL, (0, 0, 255)),
        (e8.LOW, (0, 0, 255)),
        (e8.HIGH, (255, 0, 0)),
        (e8.BLANK, (128, 128, 128)),
    ]:
        crops, cue = views[name]
        assert len(crops) == 4 and all(
            c.size == (280, 280) and c.getpixel((0, 0)) == color for c in crops
        )
        assert cue == e8.coordinate_cue(e8.QUADS if name == e8.GLOBAL else BOXES)
    with pytest.raises(ValueError):
        e8.views(lr, native, BOXES[:2], 28)


@pytest.mark.parametrize("split", ["sa1b_hd", "viscot"])
def test_real_qwen_and_corrupted_e8_controls(tmp_path, split):
    from test_resolution_probe import tiny_backbone

    from scripts import resolution8 as e8
    from scripts.ablation.check_resolution8b import validate_row

    model, proc = tiny_backbone(tmp_path)
    proc.tokenizer.add_tokens(list("ABCD"))
    model.model.resize_token_embeddings(len(proc.tokenizer))
    area = model.factor**2
    proc.image_processor.size = {"shortest_edge": area, "longest_edge": 1280 * area}
    path = tmp_path / "example.png"
    Image.new("RGB", (168, 112), "green").save(path)
    loc = Mock()
    loc.peaks.return_value = (BOXES, [0.4, 0.25, 0.01, 0.001], 2)
    qa = dict(sample(1), path=str(path))
    if split == "viscot":
        qa.update(qtype="other", a="red color", q="What color")
    row = json.loads(
        json.dumps(e8.evaluate(model, proc, loc, qa, split), allow_nan=False)
    )
    row.update(index=0, source_index=0)
    loc.peaks.assert_called_once()
    validate_row(row, split, model.factor)
    scores = row["scores"]
    assert scores[e8.BASE]["visual_tokens"] == 24
    assert scores[e8.HIGH]["visual_tokens"] == 424
    assert scores[e8.HIGH]["ce"] == scores[e8.LOW]["ce"]
    if split == "viscot":
        assert row["answer_tokens"] == 2
    for key, value in [
        ("visual_tokens", 420),
        ("prompt_tokens", 9999),
        ("cue", e8.coordinate_cue(BOXES[::-1])),
        ("ce", float("nan")),
    ]:
        bad = copy.deepcopy(row)
        bad["scores"][e8.LOW][key] = value
        with pytest.raises(ValueError):
            validate_row(bad, split, model.factor)


def fixed_shard(mode, rank, world):
    from test_resolution_launch import shard

    from scripts import resolution8 as e8

    data = shard(mode, rank, world)
    extra = [[1240 + i, f"reserve-{i}"] for i in range(4)] if mode == "full" else []
    data.update(
        locators=["where", "cn"], lr_budget=1280, protocol=e8.PROTOCOL, reserve=extra
    )
    for split in data["splits"]:
        rows = []
        sa = split == "sa1b_hd"
        n = e8.COUNTS[mode][split]
        for i in range(rank, n + (len(extra) if sa else 0), world):
            nc, nr = (624, 281) if mode == "full" else (4, 4)
            kind = (
                ("count" if i < nc or i >= n else "relpos" if i < nc + nr else "color")
                if sa
                else "other"
            )
            source, image = extra[i - n] if i >= n else (i, str(i))
            row = {
                "index": i,
                "source_index": source,
                "image": image,
                "qtype": kind,
                "original_size": [1600, 1600],
                "lr_size": [1120, 1120],
                "answer_tokens": 1,
                "four": BOXES,
                "peaks": [0.4, 0.25, 0.01, 0.001],
                "scores": {},
            }
            if sa:
                row.update(n_options=2 if kind == "relpos" else 4, answer_index=0)
            if kind == "count":
                opts = [2, 3, 4, 5]
                shift = i % 4
                row.update(options=opts[shift:] + opts[:shift], number=opts[shift])
            for name in e8.ARMS:
                tokens = 1225 if name == e8.BASE else 1625
                cue = e8.coordinate_cue(
                    None
                    if name == e8.BASE
                    else e8.QUADS
                    if name == e8.GLOBAL
                    else BOXES
                )
                score = {
                    "visual_tokens": tokens,
                    "prompt_tokens": tokens + 100,
                    "ce": 0.9,
                    "cue": cue,
                }
                if sa:
                    score.update(option_ce=0.5, margin=1.0, correct=True, top=0)
                row["scores"][name] = score
            rows.append(row)
        data["splits"][split] = rows
    return data


def test_reserved_overlap_and_unexpected_shard(tmp_path):
    from scripts.ablation.check_resolution8b import validate

    (tmp_path / "mode").write_text("full")
    (tmp_path / "world").write_text("2")
    data = [fixed_shard("full", rank, 2) for rank in range(2)]

    def save():
        for rank, shard in enumerate(data):
            (tmp_path / f"rank-{rank}.json").write_text(json.dumps(shard))

    save()
    mode, main, extra = validate(tmp_path)
    assert mode == "full" and len(main["sa1b_hd"]) == 1212 and len(extra) == 4
    data[0]["reserve"][0][1] = "1"
    save()
    with pytest.raises(ValueError):
        validate(tmp_path)
    data[1]["reserve"][0][1] = "1"
    data[0]["splits"]["sa1b_hd"][-2]["image"] = "1"
    save()
    with pytest.raises(ValueError):
        validate(tmp_path)


def test_cpu_e7_audit_against_original_shuffled_json(tmp_path):
    import random
    import subprocess
    import sys

    from test_resolution7 import quality_shard

    from scripts import resolution7 as e7
    from scripts import resolution8 as e8
    from scripts.resolution_probe import held_rows

    n = 1347
    indices = list(range(n))
    random.Random(0).shuffle(indices)
    samples = [None] * n
    data = quality_shard("smoke", 0, 1)
    for i, j in enumerate(indices):
        qa = sample(j, 2, (2, 5, 3, 4))
        samples[j] = {
            "image": qa["path"],
            "qtype": "count",
            "mc": True,
            "bbox": qa["boxes"][0],
            "bboxes": qa["boxes"],
            "conversations": [{"value": "<image>\n" + qa["q"]}, {"value": qa["a"]}],
        }
        if 1 <= i <= 4:
            row = data["splits"]["sa1b_hd"][i - 1]
            row.update(image=e8.image_id(qa["path"]), targets=qa["boxes"])
            row["background"] = e7.background(row["cn"], row["targets"], row["image"])
    source = tmp_path / "qa.json"
    source.write_text(json.dumps(samples))
    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    result = subprocess.run(
        [
            sys.executable,
            "scripts/ablation/check_resolution8a.py",
            str(tmp_path),
            "--expect",
            "smoke",
            "--sa1b_hd",
            str(source),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PASS smoke: 8A" in result.stdout and "n=4 images=4" in result.stdout
    main = held_rows(source, "", "sa1b_hd", 1212)
    combined, manifest = e8.prepare(main, "sa1b_hd", "full", source, "")
    assert len(manifest) == n - 1213 and len(combined) == n - 1
    assert [index for index, _ in combined] == list(range(n - 1))


def test_cluster_sequence_and_smoke_failure(tmp_path):
    import os
    import subprocess

    root = tmp_path / "logs"
    root.mkdir()
    e7 = tmp_path / "archive" / "resolution7_v1" / "full_1"
    e7.mkdir(parents=True)
    (e7 / "mode").write_text("full")
    (e7 / "summary.txt").write_text("PASS full: 7ABC")
    activation = tmp_path / "activate"
    activation.write_text('[[ "$1" == fastvlm ]]\n')
    log = tmp_path / "calls"
    for name, text in [
        ("python", 'echo "python $*" >> "$CALLS"'),
        (
            "bash",
            'echo "bash $SMOKE $EVAL_NPROC $*" >> "$CALLS"\nif [[ "$SMOKE" == 1 && -n "${FAIL:-}" ]]; then exit 2; fi',
        ),
    ]:
        stub = tmp_path / name
        stub.write_text("#!/bin/bash\n" + text + "\n")
        stub.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        CALLS=str(log),
        L=str(root),
        A=str(tmp_path / "archive"),
        EVAL_NPROC="4",
        CONDA_SH=str(activation),
        CONDA_ENV=str(tmp_path / "missing-env"),
    )
    command = ["/bin/bash", "scripts/ablation/resolution8.sh"]
    subprocess.run(command, check=True, env=env)
    calls = log.read_text().splitlines()
    assert "check_resolution8a.py" in calls[0] and str(e7) in calls[0]
    assert calls[1:] == [
        "bash 1 4 scripts/ablation/resolution8b.sh",
        "bash 0 4 scripts/ablation/resolution8b.sh",
    ]
    assert subprocess.run(command, env=dict(env, FAIL="1"), check=False).returncode != 0
    assert log.read_text().splitlines()[-1].startswith("bash 1 4")
