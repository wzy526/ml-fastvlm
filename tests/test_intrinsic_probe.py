"""Frozen-model localization controls. Small tensors, no checkpoint downloads."""

import unittest
from types import SimpleNamespace

import torch

from scripts import intrinsic_probe as probe


class IntrinsicTests(unittest.TestCase):
    def test_gated_gqa_matches_qwen_eager_attention(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5Attention,
            Qwen3_5TextConfig,
        )

        cfg = Qwen3_5TextConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=1,
            layer_types=["full_attention"],
        )
        cfg._attn_implementation = "eager"
        torch.manual_seed(41)
        attn = Qwen3_5Attention(cfg, 0).eval()
        h = torch.randn(1, 8, 32)
        angle = torch.randn(1, 8, 2).repeat(1, 1, 2)
        rope = (angle.cos(), angle.sin())
        mask = torch.full((1, 1, 8, 8), -torch.inf).triu(1)
        _, expected = attn(h, position_embeddings=rope, attention_mask=mask)
        p = probe.image_attention(attn, h, rope, torch.tensor([1, 2, 3, 4]), torch.arange(5, 8))
        torch.testing.assert_close(p, expected[0, :, 5:, 1:5])

    def test_full_layer_discovery_is_not_silent(self):
        layers = [
            SimpleNamespace(linear_attn=1),
            SimpleNamespace(block_type="full_attention", self_attn=2),
            SimpleNamespace(layer_type="full_attention", self_attn=3),
        ]
        self.assertEqual(probe.full_layers(layers), [1, 2])
        with self.assertRaisesRegex(ValueError, "full.attention"):
            probe.full_layers(layers[:1])

    def test_ratio_cancels_image_prior_and_stays_finite(self):
        a = torch.tensor([[8.0, 2.0], [1.0, 0.0]])
        b = torch.tensor([[80.0, 10.0], [10.0, 0.0]])
        r = probe.relative_map(a, b)
        self.assertTrue(torch.isfinite(r).all())
        self.assertAlmostEqual(float(r.sum()), 1.0, places=6)
        torch.testing.assert_close(r, torch.tensor([[0.25, 0.5], [0.25, 0.0]]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(probe.relative_map(a * 4, b * 9), r)
        with self.assertRaises(ValueError):
            probe.relative_map(a, b * 0)

    def test_only_named_disjoint_targets_one_pair_per_image(self):
        a, b = [0, 0, 0.2, 0.2], [0.8, 0.8, 1, 1]
        row = {"qtype": "relpos", "path": "im", "phrase": "bird | car", "boxes": [a, b]}
        rows = [
            dict(row, qtype="count"),
            dict(row, phrase="bird | bird"),
            dict(row, boxes=[a, a]),
            dict(row, phrase="bird"),
            row,
            row.copy(),
        ]
        pairs = probe.pair_indices(rows)
        self.assertEqual(list(pairs), [4])
        self.assertEqual(probe.select_pair(pairs[4], 3, 3), (("bird", a), ("car", b)))
        pick = dict(row, qtype="pick", phrase="bird | car | desk", boxes=[a, a, b])
        self.assertEqual(probe.select_pair(probe.pair_indices([pick])[0], 3, 3)[1], ("desk", b))

    def test_switch_requires_preferring_the_correct_object_in_both_queries(self):
        a = torch.tensor([[4.0, 4.0, 1.0], [1.0, 1.0, 1.0]])
        b = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 5.0]])
        boxes = ([0.0, 0.0, 0.6, 0.5], [0.7, 0.5, 1.0, 1.0])

        # A occupies two cells. A static map must tie at 50% even if biased towards A.
        def score(x, y):
            return probe.pair_metrics({"m": x}, {"m": y}, boxes)["m"]

        self.assertEqual(score(a, b)["both"], 1.0)
        self.assertEqual(score(b, a)["choice"], 0.0)
        self.assertEqual(score(a, a)["choice"], 0.5)
        self.assertEqual(score(a, a)["match"], 0.5)
        self.assertEqual(score(a, a)["both"], 0.0)
        flat = torch.ones_like(a)
        self.assertEqual(score(flat, flat)["choice"], 0.5)
        self.assertEqual(score(flat, flat)["both"], 0.0)
        self.assertEqual(score(a, b)["match"], 1.0)
        self.assertEqual(score(a, b)["peak_both"], 1.0)
        self.assertIsNone(probe.pair_metrics({"m": a}, {"m": b}, ([0, 0, 0.1, 0.1], [0.11, 0, 0.2, 0.1])))

    def test_pick_uses_third_target_if_first_two_share_a_cell(self):
        a, b, c = [0, 0, 0.1, 0.1], [0.11, 0, 0.2, 0.1], [0.8, 0.8, 1, 1]
        row = {"qtype": "pick", "path": "im", "phrase": "bird | car | desk", "boxes": [a, b, c]}
        candidates = probe.pair_indices([row])[0]
        self.assertEqual(probe.select_pair(candidates, 3, 3), (("bird", a), ("desk", c)))
        self.assertEqual(probe.select_pair(candidates, 10, 10), (("bird", a), ("car", b)))
        self.assertIsNone(probe.select_pair(candidates, 1, 1))

    def test_normalization_roundoff_does_not_turn_a_tie_into_a_match(self):
        boxes = ([0, 0, 0.45, 0.45], [0.55, 0.55, 1, 1])
        m = torch.tensor([[1.0, 1.0], [1.0, 3.0]])
        # A one-ULP change in scale can happen when normalization sums are
        # reduced in different orders. Test the rule on a non-control map too.
        shifted = m * (1 + torch.finfo(torch.float32).eps)
        expected = {"choice": 0.5, "both": 0.0, "match": 0.5, "peak_both": 0.0}
        for a, b in [(m, shifted), (shifted, m)]:
            scores = probe.pair_metrics({"attn": a}, {"attn": b}, boxes)
            self.assertEqual(scores["attn"], expected)

    def test_weak_real_switch_on_tiny_masses_is_not_a_tie(self):
        boxes = ([0, 0, 0.45, 0.45], [0.55, 0.55, 1, 1])
        m = torch.tensor([[1.001e-9, 1.0], [1.0, 1e-9]])
        s = probe.pair_metrics({"a": m}, {"a": m.flip((0, 1))}, boxes)["a"]
        self.assertEqual((s["choice"], s["match"], s["both"]), (1.0, 1.0, 1.0))

    def test_static_control_maps_must_be_identical_before_scoring(self):
        boxes = ([0, 0, 0.45, 0.45], [0.55, 0.55, 1, 1])
        m = torch.tensor([[1.0, 1.0], [1.0, 3.0]])
        with self.assertRaisesRegex(ValueError, "centre.*differ"):
            probe.pair_metrics({"centre": m}, {"centre": m * 2}, boxes)

    def test_odd_grid_centre_is_static_with_multiple_maps(self):
        h, w = 23, 27
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        centre = 1 / (1 + (y + 0.5 - h / 2) ** 2 + (x + 0.5 - w / 2) ** 2)
        boxes = ([0, 0, 0.13, 0.2], [0.53, 0.57, 0.7, 0.75])
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            maps = {f"m{i}": centre.to(device) for i in range(33)}
            maps["centre"] = centre.to(device)
            s = probe.pair_metrics(maps, maps, boxes)["centre"]
            self.assertEqual(s, {"choice": 0.5, "both": 0.0, "match": 0.5, "peak_both": 0.0})

    def test_real_qwen_prefill_through_report(self):
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from PIL import Image
        from test_ldat_pipeline import save_tiny_model
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        from ldat_eval.backbone import VLMBackbone
        from llava.model.where_dat import _WhereXAttnHead
        from scripts import offset_feat_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_tiny_model(root)  # existing offline image processor, 14px patches
            cfg = Qwen3_5Config(
                text_config={
                    "vocab_size": 128,
                    "hidden_size": 64,
                    "intermediate_size": 96,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "layer_types": ["full_attention"] * 2,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1],
                    },
                },
                vision_config={
                    "depth": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_heads": 4,
                    "out_hidden_size": 64,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 16,
                },
                image_token_id=120,
                video_token_id=121,
                vision_start_token_id=118,
                vision_end_token_id=119,
            )
            model = Qwen3_5ForConditionalGeneration(cfg).eval()
            backbone = VLMBackbone(model, "qwen3_5")
            for name, n in (("where", 1), ("box", 5)):
                torch.save(_WhereXAttnHead(64, 64, n_out=n).state_dict(), root / name)
            Image.new("RGB", (112, 112), "red").save(root / "photo.png")
            row = {
                "image": "photo.png",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "bboxes": [[0, 0, 0.2, 0.2], [0.8, 0.8, 1, 1]],
                "phrase": "red | color",
                "qtype": "relpos",
                "conversations": [{"value": "What color"}, {"value": "red"}],
            }
            (root / "data.json").write_text(json.dumps([row] * 3))
            args = [
                "probe",
                "--model_path",
                tmp,
                "--device",
                "cpu",
                "--where_layer",
                "1",
                "--lr_tok",
                "16",
                "--where_head_pt",
                str(root / "where"),
                "--box_head_pt",
                str(root / "box"),
                "--train_json",
                str(root / "data.json"),
                "--image_root",
                tmp,
                "--max_train",
                "1",
                "--held_from_train",
                "2",
                "--steps",
                "0",
                "--cfgs",
                "crop",
                "--train_cfg",
                "crop",
                "--cerr_only",
                "--intrinsic",
                "--intrinsic_pairs",
                "--out",
                str(root / "report.json"),
            ]
            # Only replace the CUDA-only checkpoint loader. Vision, attention, heads and scoring run on CPU.
            with (
                patch("ldat_eval.backbone.load_backbone", return_value=backbone),
                patch.object(sys, "argv", args),
            ):
                offset_feat_train.main()
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["layers"], [0, 1])
            self.assertEqual(len(report["rows"]), 2)
            (paired,) = [e["pair"] for e in report["rows"] if e.get("pair")]
            self.assertEqual(paired["centre"]["choice"], 0.5)
            self.assertEqual(paired["centre"]["both"], 0.0)
            for name in ("attn0_text", "rel0_text", "rel1_last", "centernet", "where_head", "sim1"):
                self.assertIn(name, paired)
                self.assertIn(name, report["rows"][0]["intr"])
