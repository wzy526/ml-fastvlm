"""Acceptance checks and GPU-free integration of both cluster launch modes."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts import resolution_views as views
from scripts.ablation import check_resolution as check
from scripts.resolution_views import CONDITIONS, SAMPLES, SPLITS

ROOT = Path(__file__).resolve().parents[1]


def sample(index, split, can_fit=True):
    target = [0, 0, 0.25, 0.25] if can_fit else [0, 0, 1, 1]
    wrong = [0.75, 0.75, 1, 1] if can_fit else None
    scores = {}
    for i, name in enumerate(CONDITIONS):
        if name == "HR-Wrong" and not can_fit:
            continue
        scores[name] = {"ce": [4, 3, 2, 2.75, 1, 5][i]}
        if split == "sa1b_hd":
            scores[name]["correct"] = name == "HR-Crop"
    return {
        "index": index,
        "image": str(index // 2),
        "lr_size": [640, 960],
        "original_size": [1280, 1920],
        "lr_tokens": 600,
        "second_tokens": 400,
        "answer_tokens": 1,
        "qtype": "color",
        "boxes": [target],
        "target": target,
        "wrong": wrong,
        "scores": scores,
    }


def shard(mode, rank, world):
    splits = {s: [sample(i, s, i % 3 != 0) for i in range(rank, SAMPLES[mode], world)] for s in SPLITS}
    return {
        "mode": mode,
        "model": "frozen",
        "rank": rank,
        "world": world,
        "seed": 0,
        "factor": 32,
        "lr_budget": 640,
        "grid": 20,
        "splits": splits,
    }


def test_paired_contrasts_and_bootstrap_unit():
    rows = [sample(i, "sa1b_hd", i % 3 != 0) for i in range(8)]
    assert check.contrast(rows, "detail")["mean"] == 1
    assert check.contrast(rows, "focus")["mean"] == 1
    assert check.contrast(rows, "detail_minus_global")["mean"] == 0.75
    assert check.contrast(rows, "right_vs_wrong")["n"] == 5
    assert check.contrast(rows, "right_vs_wrong")["mean"] == 4
    assert check.contrast(rows, "detail", "correct")["mean"] == 100
    # Two questions in one image always resample together.
    rows[0]["scores"]["HR-Crop"]["ce"] = 3
    rows[1]["scores"]["HR-Crop"]["ce"] = 1
    stat = check.contrast(rows[:2], "detail")
    assert stat["images"] == 1 and stat["mean"] == 0 and stat["win"] == 0.5
    assert stat["ci"] is None
    stat = check.contrast(rows[:3], "detail")
    assert stat["images"] == 2 and stat["mean"] == pytest.approx(1 / 3)
    assert stat["ci"] == pytest.approx([0, 1])
    assert check.contrast([rows[0]], "right_vs_wrong") is None


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "nan", "budget", "wrong", "options", "mode", "shard"]
)
def test_reject_broken_runs(tmp_path, bad):
    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    data = shard("smoke", 0, 1)
    row = data["splits"]["sa1b_hd"][1]
    if bad == "missing":
        del row["scores"]["HR-Wrong"]
    elif bad == "duplicate":
        row["index"] = 0
    elif bad == "nan":
        row["scores"]["LR-only"]["ce"] = float("nan")
    elif bad == "budget":
        row["second_tokens"] = 399
    elif bad == "wrong":
        row["wrong"] = row["target"]
    elif bad == "options":
        del row["scores"]["LR-Crop"]["correct"]
    elif bad == "mode":
        data["mode"] = "full"
    elif bad == "shard":
        (tmp_path / "world").write_text("2")
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check.validate(tmp_path)


def sweep_shard(mode, rank, world):
    data = shard(mode, rank, world)
    data["locators"] = ["where", "cn"]
    for split, rows in data["splits"].items():
        for row in rows:
            del row["wrong"]
            row["predicted"] = {m: [0, 0, 8 / 20, 8 / 30] for m in views.PREDICTED}
            row["predicted"]["cn_union"] = [0.1, 0.1, 0.5, 0.5]
            row["sources"] = views.source_sizes(row["original_size"], row["lr_size"], 32)
            row["scores"] = {}
            for key in views.sweep_keys():
                good = key.endswith(("-native", "-2560"))
                score = {"ce": 1 if good else 2}
                if split == "sa1b_hd":
                    score.update(correct=good, margin=1 if good else -1, option_ce=0.3 if good else 1.3)
                row["scores"][key] = score
    return data


@pytest.mark.parametrize("bad", ["source", "method", "level", "peak", "margin", "capped", "rank"])
def test_reject_broken_sweep(tmp_path, bad):
    from scripts.ablation import check_resolution3 as check3

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("2")
    data = sweep_shard("smoke", 0, 2)
    row = data["splits"]["sa1b_hd"][0]
    if bad == "source":
        row["sources"]["640"] = [640, 640]
    elif bad == "method":
        del row["predicted"]["where"]
    elif bad == "level":
        del row["scores"]["cn_union-1280"]
    elif bad == "peak":
        row["predicted"]["rel11"] = [0, 0, 1, 1]
    elif bad == "margin":
        row["scores"]["gt-native"]["margin"] = float("nan")
    elif bad == "capped":
        row["scores"]["gt-2560"]["ce"] += 1
    elif bad == "rank":
        data["locators"][0] = "other"
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    (tmp_path / "rank-1.json").write_text(json.dumps(sweep_shard("smoke", 1, 2)))
    with pytest.raises(ValueError):
        check3.validate(tmp_path)


@pytest.mark.parametrize("experiment", ["resolution", "resolution3", "resolution4", "resolution5", "resolution6a", "resolution7", "resolution8b"])
@pytest.mark.parametrize(("world", "mode"), [(1, "smoke"), (3, "full")])
def test_resolution_launch(tmp_path, world, mode, experiment):
    # Neither probe requires a density checkpoint or eval repository.
    for name in ("checkpoint-1000", "extra_0916/viscot_bbox.heldout.json", "data/sa1b_hd_qa_eval.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    e3 = experiment == "resolution3"
    e4 = experiment == "resolution4"
    e5 = experiment == "resolution5"
    e6 = experiment == "resolution6a"
    e7 = experiment == "resolution7"
    e8 = experiment == "resolution8b"
    if e3 or e4 or e5 or e6 or e7 or e8:
        for name in ("loc/where_lm8_ce20.pt", "archive/heads/where_lm8_smcn_hd.pt"):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    make = factorial_shard if e4 else sweep_shard if e3 else shard
    if e5:
        from test_resolution5 import lr_shard

        make = lr_shard
    if e6:
        from test_resolution6 import spatial_shard

        make = spatial_shard
    if e7:
        from test_resolution7 import quality_shard

        make = quality_shard
    if e8:
        from test_resolution8 import fixed_shard

        make = fixed_shard
    for rank in range(world):
        (tmp_path / f"stub-{rank}").write_text(json.dumps(make(mode, rank, world)))
    stub = tmp_path / "torchrun"
    stub.write_text("""#!/usr/bin/env python3
import os, sys, shutil
from pathlib import Path
args = sys.argv
if Path(args[0]).name == "python":
    if args[1:3] != ["-u", "scripts/resolution_probe.py"]:
        os.execv(sys.executable, [sys.executable, *args[1:]])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    assert os.environ["WORLD_SIZE"] == "1" and os.environ["LOCAL_RANK"] == os.environ["RANK"] == "0"
    world = 1
else:
    world = int(args[args.index("--nproc_per_node")+1])
    assert world == 3 and "scripts/resolution_probe.py" in args
out = Path(args[args.index("--out")+1])
assert ("--locators" in args) == ("resolution_v1" not in out.parts)
assert ("--fixed-four" in args) == ("resolution8b_v1" in out.parts)
assert ("--quality-seven" in args) == ("resolution7_v1" in out.parts)
assert ("--spatial-cues" in args) == ("resolution6a_v1" in out.parts)
assert ("--lr-sweep" in args) == ("resolution5_v1" in out.parts)
assert ("--factorial" in args) == ("resolution4_v1" in out.parts)
if "--locators" in args:
    i = args.index("--locators")
    assert [Path(x).name for x in args[i+1:i+3]] == ["where_lm8_ce20.pt", "where_lm8_smcn_hd.pt"]
assert args[args.index("--mode")+1] == ("smoke" if world == 1 else "full")
if os.environ.get("BROKEN"):
    print("RuntimeError: simulated worker failure")
    sys.exit(1)
for rank in range(world):
    shutil.copy(Path(os.environ["X"]) / f"stub-{rank}", out / f"rank-{rank}.json")
if os.environ.get("CORRUPT"):
    (out / "rank-0.json").write_text("{}")
""")
    stub.chmod(0o755)
    (tmp_path / "python").symlink_to(stub)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:" + os.environ["PATH"],
        CONDA_SH="/dev/null",
        E=str(tmp_path),
        X=str(tmp_path),
        OSS_DATA=str(tmp_path),
        A=str(tmp_path / "archive"),
        L=str(tmp_path / "logs"),
        SKIP_LOCK="1",
        EVAL_NPROC=str(world),
        RUN_ID="trial",
        SMOKE=str(int(mode == "smoke")),
        CUDA_VISIBLE_DEVICES="5,7,3",
        WORLD_SIZE="4",
        LOCAL_RANK="2",
    )

    def launch(**kw):
        return subprocess.run(
            ["bash", f"scripts/ablation/{experiment}.sh"],
            env=dict(env, **kw),
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    result = launch()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS {mode}" in result.stdout
    if e4 or e5 or e6 or e7 or e8:
        fields = ("A-B-C+D interaction", "F-D", "Strict ABCD", "Strict AE")
        if e5:
            fields = ("multi-xy", "swap", "P90", "vs 640", "relpos", "Strict", "nearest single")
        if e6:
            fields = ("XY vs ID", "XY vs list", "XY vs random", "GT minus CN", "PASS " + mode + ": 6A")
            assert "TTFT" not in result.stdout
            if mode == "full":
                assert "sa1b_hd n=1212" in result.stdout and "relpos new images" in result.stdout
        if e7:
            fields = ("7A", "7B", "7C", "pre-global", "post-all", "fixed4-xy", "hybrid")
            assert "TTFT" not in result.stdout
            saved = tmp_path / "logs/resolution7_v1/trial/decisions.json"
            assert len(json.loads(saved.read_text())["sa1b_hd"]) == (1212 if mode == "full" else 8)
            if mode == "full":
                assert (tmp_path / "archive/resolution7_v1/trial/decisions.json").read_bytes() == saved.read_bytes()
        if e8:
            fields = ("8B", "D-C", "C-B", "D-E", "macro-4bins", "global-2x2", "viscot")
            assert "TTFT" not in result.stdout
            assert ("reserve n=4" in result.stdout) == (mode == "full")
        assert all(s in result.stdout for s in fields)
        pointer = tmp_path / "logs" / (experiment + (".last" if mode == "full" else ".smoke.last"))
        assert Path(pointer.read_text().strip()) == tmp_path / f"logs/{experiment}_v1/trial"
        if mode == "smoke":
            assert not (tmp_path / "logs" / (experiment + ".last")).exists()
        assert launch(CORRUPT="1", RUN_ID="bad").returncode != 0
        assert Path(pointer.read_text().strip()).name == "trial"
        assert not (tmp_path / f"archive/{experiment}_v1/bad/summary.txt").exists()
    elif e3:
        assert all(x in result.stdout for x in ("3A", "3B", "cn_union", "fixed=", "broken=", "strict"))
        assert "centernet vs rel11" in result.stdout
    else:
        assert "detail_minus_global" in result.stdout
    archive = tmp_path / f"archive/{experiment}_v1/trial"
    assert (archive / "summary.txt").exists() == (mode == "full")
    assert launch().returncode != 0
    if mode == "full":
        assert launch(L=str(tmp_path / "another_node")).returncode != 0
    result = launch(BROKEN="1", RUN_ID="failed")
    assert result.returncode != 0 and "simulated worker failure" in result.stdout


def factorial_shard(mode, rank, world):
    from scripts.resolution_geometry import factorial_windows

    data = sweep_shard(mode, rank, world)
    for rows in data["splits"].values():
        for row in rows:
            del row["sources"]
            arms, _, _ = factorial_windows(row["target"], row["predicted"]["cn_union"])
            row["arms"] = {k: list(v) for k, v in arms.items()}
            row["scores"] = {
                "LR-only": row["scores"]["LR-only"],
                **{
                    f"{arm}-{level}": row["scores"][f"gt-{level}"].copy()
                    for arm in "ABCDEF"
                    for level in ("640", "native")
                },
            }
    return data


@pytest.mark.parametrize("bad", ["arm", "size", "baseline", "score", "source", "duplicate", "margin"])
def test_reject_broken_factorial(tmp_path, bad):
    from scripts.ablation import check_resolution4 as check4

    (tmp_path / "mode").write_text("smoke")
    (tmp_path / "world").write_text("1")
    data = factorial_shard("smoke", 0, 1)
    row = data["splits"]["sa1b_hd"][0]
    if bad == "arm":
        row["arms"]["B"][0] += 0.01
    elif bad == "size":
        row["second_tokens"] = 200
    elif bad == "baseline":
        del row["scores"]["LR-only"]
    elif bad == "score":
        del row["scores"]["F-native"]
    elif bad == "source":
        row["original_size"] = row["lr_size"]
    elif bad == "duplicate":
        # Full-frame GT, so the doubled and capped window E equals A.
        row["scores"]["E-native"]["ce"] += 0.5
    elif bad == "margin":
        row["scores"]["C-native"]["margin"] = float("nan")
    (tmp_path / "rank-0.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check4.validate(tmp_path)
