"""CPU wiring and leakage checks for E9A. Fixtures never enter the experiment."""

import copy
from types import SimpleNamespace

import pytest
import torch

from scripts import resolution9a as e9


def sample(i, q="original question?", x=0.1):
    return {
        "image": f"docvqa/{i}.png",
        "source": "viscot_docvqa",
        "bbox": [x, 0.2, x + 0.05, 0.3],
        "conversations": [{"value": "<image>\n" + q}, {"value": "private reference"}],
    }


def test_image_split_excludes_heldout_and_preserves_real_questions(tmp_path):
    train = [sample(i, q, x) for i in range(50) for q, x in [("one?", 0.1), ("two?", 0.8)]]
    held = [sample(i) for i in range(45, 60)]
    rows = e9.split_rows(train, held, tmp_path, "smoke")
    assert rows == e9.split_rows(train, held, tmp_path, "smoke")
    by_path = {}
    for row in rows:
        path = row["image"]
        assert by_path.setdefault(path, row["split"]) == row["split"]
        if row["split"] != "test":
            assert path not in {r["image"] for r in held}
        assert row["q"] in ("one?", "two?", "original question?")
        assert "private reference" not in str(row)
    assert {r["q"] for r in rows if r["split"] == "pair"} == {"one?", "two?"}
    with pytest.raises(ValueError):
        e9.split_rows(train, held, tmp_path, "full")
    with pytest.raises(ValueError):
        e9.split_rows(train, [dict(sample(70), bbox=[0.4, 0, 0.1, 0.8])], tmp_path, "smoke")


def test_span_after_expansion_excludes_template():
    # The question also appears in the system prefix. One image placeholder expands.
    text = "foo!Xfoo!|assistant\n"
    tokenizer = lambda x, **kw: {
        "input_ids": list(map(ord, x)),
        "offset_mapping": [(i, i + 1) for i in range(len(x))],
    }
    ids = list(map(ord, text.replace("X", "XXX")))
    start, end = e9.question_span(tokenizer, text, "foo!", ids)
    assert ids[start:end] == list(map(ord, "foo!"))
    assert start == 7 and ids[end] == ord("|")
    with pytest.raises(ValueError):
        e9.question_span(tokenizer, text, "foo!", ids[:-2])


def test_ridge_uses_train_labels_only():
    from scripts.fit_resolution9a import ridge

    x = torch.randn(12, 16, generator=torch.Generator().manual_seed(1))
    y = torch.rand(8, 2)
    for d in (3, 16):
        a = ridge(x[:, :d], y, 0.1)
        b = ridge(torch.cat([x[:10, :d], x[10:, :d] * 100]), y, 0.1)
        assert a.shape == (4, 2)
        torch.testing.assert_close(a[:2], b[:2])


def test_scores_and_same_image_swap():
    from scripts.ablation.check_resolution9a import metrics, swap_gain

    rows = [{"box": [0, 0, 0.2, 0.2]}, {"box": [0.8, 0.8, 1, 1]}]
    pred = [[0.1, 0.1], [0.9, 0.9]]
    assert metrics(rows, pred).tolist() == [[0, 1, 1], [0, 1, 1]]
    assert swap_gain(rows, pred)[0] > 1
    assert swap_gain(rows, pred[::-1])[0] < -1
    assert swap_gain(rows, [[0.5, 0.5]] * 2)[0] == 0


def test_features_from_two_separate_prefills(tmp_path):
    from PIL import Image

    class Tokenizer:
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                return {"input_ids": torch.tensor([list(map(ord, text[0]))])}
            return {
                "input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **kwargs):
            content = messages[-1]["content"]
            assert content[-1] == {"type": "text", "text": "q?"}
            return ("#" if len(content) == 2 else "") + "q?|a"

        def __call__(self, text, images, **kwargs):
            assert len(images) == 1
            return {
                "input_ids": torch.tensor([[35, 35, 113, 63, 124, 97]]),
                "image_grid_thw": torch.tensor([[1, 2, 4]]),
                "pixel_values": torch.ones(1),
            }

    calls = []

    def forward(input_ids, **kwargs):
        calls.append(kwargs)
        v = input_ids.unsqueeze(-1).float()
        return SimpleNamespace(hidden_states=[v + i for i in range(9)])

    backbone = SimpleNamespace(
        forward=forward,
        factor=32,
        merge_size=2,
        model=SimpleNamespace(config=SimpleNamespace(image_token_id=35), device="cpu"),
        language_model=SimpleNamespace(layers=range(8)),
        visual=SimpleNamespace(dtype=torch.float32),
    )
    path = tmp_path / "pic.png"
    Image.new("RGB", (64, 32)).save(path)
    obs = e9.extract(backbone, Processor(), path, "q?")
    assert obs["features"][:, 0, 0].tolist() == [64, 98, 89, 36, 64, 98, 89]
    assert obs["grid"].shape == (1, 2, 1) and obs["words"].shape == (2, 1)
    assert "pixel_values" in calls[0] and "pixel_values" not in calls[1]
    assert not any("labels" in c or c["use_cache"] for c in calls)


@pytest.fixture
def cached_run(tmp_path):
    import hashlib
    import json

    train = [sample(i, q, x) for i in range(40) for q, x in [("one?", 0.15), ("two?", 0.75)]]
    rows = e9.split_rows(train, [sample(i) for i in range(50, 58)], tmp_path, "smoke")
    manifest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    meta = {
        "model": "tiny",
        "seed": e9.SEED,
        "mode": "smoke",
        "cap": e9.CAP,
        "n": len(rows),
        "world": 3,
        "manifest": manifest,
    }
    gen = torch.Generator().manual_seed(9)
    for i, r in enumerate(rows):
        r.update(
            index=i,
            digest=r["image"],
            question_last_id=2,
            assistant_last_id=1,
            grid=torch.rand(2, 3, 12, generator=gen),
            words=torch.rand(3, 12, generator=gen),
            features=torch.rand(len(e9.VECTORS), 8, 12, generator=gen),
        )
    (tmp_path / "world").write_text("3")

    def write():
        for rank in range(meta["world"]):
            shard = {"meta": meta, "rank": rank, "rows": rows[rank :: meta["world"]]}
            torch.save(shard, tmp_path / f"rank-{rank}.pt")

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield meta, rows, write
    finally:
        torch.set_num_threads(prev)


def test_sharded_fit_report_isolation_and_checker(tmp_path, capsys, cached_run):
    from scripts.ablation.check_resolution9a import report, validate
    from scripts.fit_resolution9a import fit, load_run

    meta, rows, write = cached_run
    write()
    result = fit(*load_run(tmp_path, "smoke"), torch.device("cpu"))
    report(result, "smoke", False)
    assert "PASS smoke" in capsys.readouterr().out
    altered = copy.deepcopy(rows)
    for row in altered:
        if row["split"] == "test":
            row["box"] = [0, 0, 1, 1]
    rerun = fit(meta, altered, torch.device("cpu"))
    assert result["selected"] == rerun["selected"]
    assert [r.get("xy") for r in result["rows"]] == [r.get("xy") for r in rerun["rows"]]
    validate(rerun, "smoke")  # Legacy report without an exclusion log.
    rerun["rows"][24]["digest"] = rerun["rows"][0]["digest"]
    with pytest.raises(ValueError, match="Split leakage"):
        validate(rerun, "smoke")
    with pytest.raises(ValueError):
        validate(result, "full")
    broken = copy.deepcopy(result)
    broken["validation"].pop(0)
    with pytest.raises(ValueError, match="sweep"):
        validate(broken, "smoke")
    result["rows"][-1]["xy"]["A1"] = [0, float("nan")]
    with pytest.raises(ValueError):
        validate(result, "smoke")
    (tmp_path / "rank-1.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        load_run(tmp_path, "smoke")


def test_cached_aliases_keep_test_questions_and_fit_only_clean_rows(tmp_path, cached_run, capsys):
    from scripts.ablation.check_resolution9a import report, validate
    from scripts.fit_resolution9a import fit, load_run

    raw_meta, rows, write = cached_run
    # Different file paths can carry the same image. Keep both held-out questions.
    rows[0]["digest"] = rows[16]["digest"] = rows[25]["digest"] = rows[24]["digest"]
    rows[1]["digest"] = rows[17]["digest"]
    rows[3]["digest"] = rows[2]["digest"]
    rows[19]["digest"] = rows[18]["digest"]
    rows[32]["digest"] = rows[33]["digest"] = rows[4]["digest"]
    write()
    with pytest.raises(ValueError, match="Split leakage"):
        fit(raw_meta, rows, torch.device("cpu"))
    meta, kept = load_run(tmp_path, "smoke")
    removed = {r["index"]: r["kept_index"] for r in meta["excluded"]}
    assert removed == {0: 24, 16: 24, 1: 17, 3: 2, 19: 18, 32: 4, 33: 4}
    assert [r["index"] for r in kept] == [i for i in range(len(rows)) if i not in removed]
    result = fit(meta, kept, torch.device("cpu"))
    test, pairs = validate(result, "smoke")
    assert [r["index"] for r in test] == list(range(24, 32))
    assert [r["index"] for r in pairs] == [34, 35]
    train = torch.tensor([r["box"] for r in kept if r["split"] == "train"])
    assert test[0]["xy"]["C3"] == pytest.approx(((train[:, :2] + train[:, 2:]) / 2).mean(0).tolist())
    assert all("xy" not in r and "box" not in r for r in result["rows"] if r["index"] < 24)
    report(result, "smoke", True)
    log = capsys.readouterr().out
    assert "held-out images 7" in log and "excluded=7" in log and "pair excluded for train=2" in log
    for change in ("missing", "wrong_owner", "leak"):
        bad = copy.deepcopy(result)
        if change == "missing":
            bad["meta"]["excluded"].pop()
        elif change == "wrong_owner":
            bad["meta"]["excluded"][0]["kept_index"] = 31
        else:
            bad["rows"][0]["digest"] = test[0]["digest"]
        with pytest.raises(ValueError):
            validate(bad, "smoke")


def test_alias_cleanup_rejects_inconsistent_input_or_empty_fit(tmp_path, cached_run):
    from scripts.fit_resolution9a import load_run

    _, rows, write = cached_run
    rows[33]["digest"] = "changed"
    write()
    with pytest.raises(ValueError):
        load_run(tmp_path, "smoke")
    rows[33]["digest"] = rows[32]["digest"]
    for r in rows[:16]:
        r["digest"] = rows[24]["digest"]
    write()
    with pytest.raises(ValueError, match="Insufficient"):
        load_run(tmp_path, "smoke")


def test_launcher_respects_allocation_and_requires_smoke_success(tmp_path):
    import os
    import subprocess
    from pathlib import Path

    for file in ("config.json", "viscot_bbox.train.json", "viscot_bbox.heldout.json"):
        (tmp_path / file).touch()
    stub = tmp_path / "torchrun"
    stub.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
argv = sys.argv
if Path(argv[0]).name == "torchrun":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,7"
    assert argv[argv.index("--nproc_per_node")+1]=="2"
    assert "scripts.resolution9a" in argv
    dst = Path(argv[argv.index("--out")+1])
    if os.environ.get('FAIL'):
        sys.exit(1)
    for i in range(2):
        (dst/f"rank-{i}.pt").touch()
elif "scripts.resolution9a" in argv:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["EXPECTED_MASK"]
    (Path(argv[argv.index("--out")+1])/"rank-0.pt").touch()
elif "scripts.fit_resolution9a" in argv:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ.get("EXPECTED_MASK", "4")
    assert [os.environ[k] for k in ("WORLD_SIZE","RANK","LOCAL_RANK")] == ["1","0","0"]
    assert argv[argv.index("--device")+1] == os.environ.get("FIT_DEVICE","cuda:0")
    if os.environ.get("FIT_FAIL"):
        sys.exit("CUDA failed at initialization")
    assert (Path(argv[-1])/"rank-0.pt").exists()
    (Path(argv[-1])/"results.json").touch()
else:
    assert "scripts/ablation/check_resolution9a.py" in argv
""")
    stub.chmod(0o755)
    (tmp_path / "python").symlink_to(stub)
    (tmp_path / "flock").write_text("#!/bin/bash\nexit 0\n")
    (tmp_path / "flock").chmod(0o755)
    env = dict(
        os.environ,
        CONDA_SH="/dev/null",
        VISCOT_DIR=str(tmp_path),
        IMAGE_ROOT=str(tmp_path),
        MODEL_PATH=str(tmp_path),
        L=str(tmp_path),
        A=str(tmp_path / "archive"),
        EVAL_NPROC="2",
        CUDA_VISIBLE_DEVICES="4,7",
        PATH=f"{tmp_path}:" + os.environ["PATH"],
        RUN_ID="ok",
        KEEP_FEATURES="0",
    )
    for key in ("SMOKE", "RESUME_FIT", "FIT_DEVICE"):
        env.pop(key, None)

    def run(**opts):
        child = dict(env, **opts)
        if child.get("CUDA_VISIBLE_DEVICES") is None:
            child.pop("CUDA_VISIBLE_DEVICES", None)
        return subprocess.run(
            ["bash", "scripts/ablation/resolution9a.sh"],
            env=child,
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            check=False,
            text=True,
        )

    assert run(EVAL_NPROC="4").returncode != 0
    assert run(RUN_ID="bad", FAIL="1").returncode != 0
    assert not (tmp_path / "resolution9a_v1/full_bad").exists()
    assert not (tmp_path / "resolution9a.last").exists()
    trial = run()
    assert trial.returncode == 0, trial.stderr
    assert (tmp_path / "resolution9a.last").read_text().strip().endswith("full_ok")
    assert (tmp_path / "resolution9a.smoke.last").read_text().strip().endswith("smoke_ok")
    assert (tmp_path / "archive/resolution9a_v1/full_ok/results.json").exists()

    assert run(RESUME_FIT="latest").returncode != 0
    # Retrying the smoke fit must keep the old ranks, then launch full with the original mask.
    assert run(RUN_ID="repeat", FIT_FAIL="1").returncode != 0
    failed = tmp_path / "resolution9a_v1/smoke_repeat"
    assert (failed / "rank-1.pt").exists()
    retry = run(RUN_ID="continued", RESUME_FIT="latest")
    assert retry.returncode == 0, retry.stderr
    assert (tmp_path / "resolution9a.smoke.last").read_text().strip() == str(failed)
    assert "CUDA failed" in (failed / "fit.log").read_text()
    assert (tmp_path / "archive/resolution9a_v1/full_continued/results.json").exists()

    # A full fit retry doesn't need the checkpoint, extraction process count or original allocation.
    assert run(RUN_ID="cached", SMOKE="0", FIT_FAIL="1").returncode != 0
    (tmp_path / "config.json").unlink()
    retry = run(
        RESUME_FIT="latest", CUDA_VISIBLE_DEVICES="GPU-first", EXPECTED_MASK="GPU-first", FAIL="1"
    )
    assert retry.returncode == 0, retry.stderr
    assert (tmp_path / "archive/resolution9a_v1/full_cached/results.json").exists()
    (tmp_path / "config.json").touch()
    trial = run(EVAL_NPROC="1", SMOKE="1", RUN_ID="elastic", CUDA_VISIBLE_DEVICES=None, EXPECTED_MASK="0")
    assert trial.returncode == 0, trial.stderr

    trial = run(RUN_ID="cpu", SMOKE="1", FIT_DEVICE="cpu", EXPECTED_MASK="")
    assert trial.returncode == 0, trial.stderr
