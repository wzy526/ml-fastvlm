"""Exercise the cluster wrapper with stand-ins for the GPU workers."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.env = dict(
            os.environ,
            PATH=f"{root}:" + os.environ["PATH"],
            CONDA_SH="/dev/null",
            E=str(root),
            L=str(root / "logs"),
            X=str(root),
            OSS_DATA=str(root),
            A=str(root / "ablation"),
            LMMS_EVAL_DIR=str(root / "unused-lmms"),
            SKIP_LOCK="1",
            SMOKE="1",
            SMOKE_VISCOT_FROM="",
            RUN_ID="trial",
            EVAL_NPROC="2",
        )
        self.run_dir = root / "logs/intrinsic_v2/trial"
        for f in (
            "checkpoint-1000",
            "loc/where_lm8_ce20.pt",
            "ablation/heads/where_lm8_smcn_hd.pt",
            "extra_0916/viscot_bbox.heldout.json",
            "data/sa1b_hd_qa_eval.json",
        ):
            p = root / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps([{}] * 24))
        cli = root / "torchrun"
        cli.write_text("""#!/usr/bin/env python3
import json, os, sys
args = sys.argv
if os.path.basename(args[0]) == 'python':
    if args[1:3] != ['-u', 'scripts/offset_feat_train.py']:
        os.execv(sys.executable, [sys.executable, *args[1:]])
    assert os.environ['EVAL_NPROC'] == '1'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == os.environ['EXPECTED_MASK']
    assert os.environ['LOCAL_RANK'] == '0' and os.environ['WORLD_SIZE'] == '1'
else:
    assert args[args.index('--nproc_per_node')+1] == '2'
n = int(args[args.index('--held_from_train')+1])
if os.environ.get("SMOKE") == "1":
    assert args[args.index('--held_eval_n')+1] == '16'
    n = 16
else:
    assert '--held_eval_n' not in args
is_sa = 'sa1b_hd' in args[args.index('--train_json')+1]
assert is_sa == ('--intrinsic_pairs' in args)
if os.environ.get('BROKEN') == 'launch':
    print('RuntimeError: CUDA capability check failed')
    print('torchrun traceback\\n' * 40)
    sys.exit(11)
keys = ['attn3_last', 'attn3_text', 'rel3_last', 'rel3_text', 'sim3', 'sim8', 'centre', 'where_head', 'centernet']
if os.environ.get('BROKEN') == 'maps':
    keys.remove('rel3_text')
intr = {k:dict(top_in=.25, dist=1., near=.25, found=.3, all=.1, mass=.2) for k in keys}
rows = [dict(index=i, n=2 if is_sa else 1, intr=intr) for i in range(n)]
if is_sa and os.environ.get('BROKEN') != 'pairs':
    rows[0]['pair'] = {k:dict(choice=.5, both=0., match=.5, peak_both=0.) for k in keys}
    if os.environ.get('BROKEN') == 'control':
        rows[0]['pair']['centre']['match'] = 1.
with open(args[args.index('--out')+1], 'w') as f:
    json.dump(dict(layers=[3], rows=rows, held=n, where_layer=8, lr_tok=640, pair_candidates=int(is_sa),
                   neutral="Describe the image.", seed=0), f)
""")
        cli.chmod(0o755)
        (root / "python").symlink_to(cli)

    def launch(self, broken=""):
        return subprocess.run(
            ["bash", "scripts/ablation/intrinsic.sh"],
            cwd=ROOT,
            text=True,
            env=dict(self.env, BROKEN=broken),
            capture_output=True,
            check=False,
            timeout=20,
        )

    def test_smoke_and_stale_run(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.run_dir / "summary.txt").read_text().count("rel3_text") >= 2)
        self.assertIn("PASS", result.stdout)
        self.assertNotEqual(self.launch().returncode, 0)

    def test_single_rank_uses_python_with_only_the_first_visible_device(self):
        self.env.update(EVAL_NPROC="1", WORLD_SIZE="8", LOCAL_RANK="3")
        for run, mask, expected in (("elastic", None, "0"), ("assigned", "5,7", "5")):
            with self.subTest(run=run):
                self.env.update(RUN_ID=run, EXPECTED_MASK=expected)
                if mask is None:
                    self.env.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    self.env["CUDA_VISIBLE_DEVICES"] = mask
                result = self.launch()
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("PASS smoke", result.stdout)

    def test_reports_initial_error_even_with_a_long_torchrun_tail(self):
        result = self.launch("launch")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError: CUDA capability check failed", result.stdout)

    def test_broken_static_control_identifies_row_and_score_and_blocks_archive(self):
        self.env["SMOKE"] = "0"
        result = self.launch("control")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sa1b_hd.json", result.stderr)
        self.assertIn("row 0", result.stderr)
        self.assertIn("centre.match=1.0", result.stderr)
        self.assertNotIn("PASS", result.stdout)
        self.assertFalse((Path(self.env["A"]) / "intrinsic_v2/trial/summary.txt").exists())

    def test_recheck_only_reuses_unpaired_viscot_for_smoke(self):
        self.assertNotEqual(self.launch("control").returncode, 0)
        self.env.update(SMOKE_VISCOT_FROM=str(self.run_dir), RUN_ID="recheck")
        retry = self.launch()
        self.assertEqual(retry.returncode, 0, retry.stdout + retry.stderr)
        retry_dir = self.run_dir.parent / "recheck"
        self.assertTrue((retry_dir / "sa1b_hd.log").exists())
        self.assertFalse((retry_dir / "viscot.log").exists())
        self.assertEqual((retry_dir / "viscot.source").read_text().strip(), str(self.run_dir))
        self.assertIn("PASS smoke", retry.stdout)

        self.env.update(SMOKE="0", RUN_ID="full")
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertFalse((self.run_dir.parent / "full/sa1b_hd.log").exists())

    def test_full_archives_both_splits_without_eval_or_density_dependencies(self):
        self.env["SMOKE"] = "0"
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        dest = Path(self.env["A"]) / "intrinsic_v2/trial"
        self.assertEqual((dest / "mode").read_text().strip(), "full")
        for name, expected in (("sa1b_hd", 21), ("viscot", 19)):
            self.assertEqual(len(json.loads((dest / f"{name}.json").read_text())["rows"]), expected)
        self.assertIn("PASS full", (dest / "summary.txt").read_text())

    def test_full_cannot_reuse_another_nodes_archive(self):
        self.env["SMOKE"] = "0"
        dest = Path(self.env["A"]) / "intrinsic_v2/trial"
        dest.mkdir(parents=True)
        original = dest / "summary.txt"
        original.write_text("other node")
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(original.read_text(), "other node")
        self.assertFalse((self.run_dir / "sa1b_hd.log").exists())

    def test_fail_closed(self):
        for failure in ("launch", "maps", "pairs"):
            with self.subTest(failure=failure):
                self.env["RUN_ID"] = failure
                result = self.launch(failure)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("PASS", result.stdout)
