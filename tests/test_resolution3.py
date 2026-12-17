"""Matched predicted crops, exact E2 anchors, and disjoint input paths for E3."""

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import resolution_probe as probe
from scripts import resolution_views as views
from scripts.resolution_locators import Locators, decode


def test_equal_peak_sizes_and_native_centernet_union():
    where = torch.zeros(20, 24)
    cn = torch.zeros(20, 24, 5)
    rel = torch.zeros_like(where)
    where[0, 0] = 1
    rel[-1, -1] = 1
    cn[..., 0] = -10
    cn[3, 6] = torch.tensor([5, 0, 0, 0.5, 0.5])
    cn[3, 7, 0] = 4.9  # suppressed
    cn[5, 15] = torch.tensor([4, 0, 0, 0.5, 0.5])
    cn[18, 19, 0] = 3  # below relative threshold
    wins = decode(where, cn, rel)
    assert set(wins) == set(views.PREDICTED)
    assert wins["cn_union"] == pytest.approx([6 / 24, 3 / 20, 16 / 24, 6 / 20])
    for name in ("where", "centernet", "rel11"):
        l, t, r, b = wins[name]
        assert 0 <= l < r <= 1 and 0 <= t < b <= 1
        assert (r - l, b - t) == pytest.approx((8 / 24, 8 / 20))
    assert wins["where"][:2] == pytest.approx([0, 0])
    assert wins["rel11"][2:] == pytest.approx([1, 1])
    cn[0, 1, 2] = float("nan")
    with pytest.raises(ValueError):
        decode(where, cn, rel)


def test_source_controls_include_actual_lr_and_cap_at_native():
    sizes = views.source_sizes((4096, 2048), (1120, 576), 32)
    assert list(sizes) == ["160", "320", "640", "1280", "2560", "native"]
    assert sizes["640"] == (1120, 576)
    for level in ("160", "320", "1280", "2560"):
        w, h = sizes[level]
        assert w * h == pytest.approx(int(level) * 32**2, rel=0.006)
        assert w / h == pytest.approx(2, rel=0.005)
    sizes = views.source_sizes((780, 550), (768, 544), 32)
    assert sizes["1280"] == sizes["2560"] == sizes["native"] == (780, 550)
    assert not views.strict_ladder(sizes)
    assert views.strict_ladder(views.source_sizes((4096, 2048), (1120, 576), 32))


def test_scoring_uses_full_vocab_and_option_margin_separately():
    score = probe.answer_score(torch.tensor([[12.0, 1.0, 3.0]]), torch.tensor([1]), [1, 2])
    assert not score["correct"] and score["ce"] > 10
    assert score["margin"] == -2
    assert score["option_ce"] == pytest.approx(2.126928, abs=1e-5)


def test_localization_penalty_is_a_paired_difference_of_gains():
    from scripts.ablation.check_resolution3 import detail_gap

    rows = [
        {
            "image": "one",
            "scores": {
                "gt-640": {"ce": 3.0, "correct": False},
                "gt-native": {"ce": 1.0, "correct": True},
                "cn_union-640": {"ce": 4.0, "correct": False},
                "cn_union-native": {"ce": 3.5, "correct": False},
            },
        }
    ]
    assert detail_gap(rows, "cn_union", "ce")["mean"] == 1.5
    assert detail_gap(rows, "cn_union", "correct")["mean"] == 100


def test_real_qwen_locators_and_resolution_sweep(tmp_path):
    from test_resolution_probe import tiny_backbone

    from llava.model.where_dat import _WhereXAttnHead

    backbone, processor = tiny_backbone(tmp_path)
    for name, n in (("where", 1), ("cn", 5)):
        head = _WhereXAttnHead(64, 64, d=16, layers=1, heads=2, n_out=n)
        torch.save(head.state_dict(), tmp_path / name)
        (tmp_path / (name + ".json")).write_text(json.dumps({"d": 16, "layers": 1, "heads": 2}))
    loc = Locators(backbone, processor, tmp_path / "where", tmp_path / "cn", where_layer=1, rel_layer=1)
    for mismatch in ({"loss": "fcos"}, {"size_scale": 1}):
        (tmp_path / "cn.json").write_text(json.dumps({"d": 16, "layers": 1, "heads": 2, **mismatch}))
        with pytest.raises(ValueError, match="CenterNet"):
            Locators(backbone, processor, tmp_path / "where", tmp_path / "cn", where_layer=1, rel_layer=1)
    path = tmp_path / "test.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (280, 420, 3), dtype=np.uint8)).save(path)
    row = {"path": str(path), "q": "What color", "a": "red color", "boxes": [[0.3, 0.1, 0.7, 0.5]]}
    e2 = probe.evaluate(backbone, processor, row, "viscot", grid=2)
    layer = backbone.language_model.layers[1].self_attn
    before = len(layer._forward_pre_hooks)
    calls = []

    def predict(lr, question):
        calls.append((lr.size, question))
        return loc(lr, question)

    with patch.object(backbone, "forward", wraps=backbone.forward) as forward:
        e3 = probe.evaluate(backbone, processor, row, "viscot", grid=2, locators=predict)
    assert calls == [(e2["lr_size"], row["q"])]
    assert len(layer._forward_pre_hooks) == before
    assert e3["scores"]["gt-640"] == e2["scores"]["LR-Crop"]
    assert e3["scores"]["gt-native"] == e2["scores"]["HR-Crop"]
    assert e3["scores"]["LR-only"] == e2["scores"]["LR-only"]
    assert set(e3["scores"]) == set(views.sweep_keys())
    assert e3["scores"]["cn_union-2560"] == e3["scores"]["cn_union-native"]
    inputs = [c.kwargs for c in forward.call_args_list if "inputs_embeds" in c.kwargs][1:]
    for x in inputs:
        assert x["mm_token_type_ids"].sum() == 4 + e3["lr_tokens"]
        torch.testing.assert_close(x["position_ids"], inputs[0]["position_ids"])
    other = dict(row, a="color", boxes=[[0.1, 0.1, 0.3, 0.3]])
    changed = probe.evaluate(backbone, processor, other, "viscot", grid=2, locators=loc)
    assert changed["predicted"] == e3["predicted"]
    assert changed["target"] != e3["target"]
