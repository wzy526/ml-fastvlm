"""Experiment 2 controls, including a real offline Qwen prefill on CPU."""

import json
import random
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import resolution_probe as probe
from scripts.resolution_views import make_views, windows


def test_exact_sources_union_and_grid():
    # Different colours make accidental use of the HR source in LR-Crop observable.
    hr = Image.new("RGB", (240, 120), "red")
    lr = Image.new("RGB", (48, 24), "blue")
    boxes = [(0.1, 0.1, 0.2, 0.3), (0.2, 0.3, 0.4, 0.5)]
    target, wrong = windows(boxes)
    assert target == (0.1, 0.1, 0.4, 0.5)
    assert wrong[2] - wrong[0] == pytest.approx(0.3)
    assert wrong[3] - wrong[1] == pytest.approx(0.4)
    assert wrong[0] >= 0.4 or wrong[1] >= 0.5
    views = make_views(lr, hr, target, wrong, 640)
    assert set(views) == {"LR-Global", "LR-Crop", "HR-Global", "HR-Crop", "HR-Wrong"}
    for name, view in views.items():
        assert view.size == (640, 640)
        assert view.getpixel((40, 40)) == ((0, 0, 255) if name.startswith("LR") else (255, 0, 0))


def test_wrong_window_uses_individual_targets_and_never_falls_back_to_overlap():
    target, wrong = windows([(0, 0, 0.1, 0.1), (0.48, 0.48, 0.6, 0.6)])
    assert wrong is None
    im = Image.new("RGB", (96, 96))
    assert "HR-Wrong" not in make_views(im, im, target, wrong, 28)
    with pytest.raises(ValueError):
        windows([(0.4, 0, 0.3, 1)])


def test_clips_partial_detector_boxes_without_moving_the_other_edges():
    assert windows([(-0.001, 0.4, 0.2, 1.001)]) == windows([(0, 0.4, 0.2, 1)])
    for bad in [(-0.2, 0, -0.1, 0.5), (0, 0, float("inf"), 1), (float("nan"), 0, 1, 1)]:
        with pytest.raises(ValueError):
            windows([bad])


def test_fractional_crop_same_field_of_view_and_full_frame_identity():
    img = Image.fromarray(np.tile(np.arange(240, dtype=np.uint8)[None, :, None], (96, 1, 3)))
    lr = img.resize((60, 24), Image.BICUBIC)
    views = make_views(lr, img, (0.203, 0.4, 0.507, 0.6), None, 56)
    for source in ("LR", "HR"):
        mid = views[f"{source}-Crop"].getpixel((28, 28))[0]
        assert abs(mid - 85) <= 2
    views = make_views(lr, img, (0, 0, 1, 1), None, 56)
    for source in ("LR", "HR"):
        assert views[f"{source}-Global"].tobytes() == views[f"{source}-Crop"].tobytes()


def test_e1_order_filtering_and_option_count(tmp_path):
    rows = [
        {
            "image": f"{i}.png",
            "bbox": [0, 0, 1, 1],
            "mc": True,
            "qtype": "relpos",
            "conversations": [{"value": "<image>\nWhat?\n(A) left\n(B) right"}, {"value": "B"}],
        }
        for i in range(12)
    ]
    rows.append({})
    data = tmp_path / "data.json"
    data.write_text(json.dumps(rows))
    random.Random(0).shuffle(rows)
    held = probe.held_rows(data, tmp_path, "sa1b_hd", 8)
    assert [r["path"] for r in held] == [str(tmp_path / r["image"]) for r in rows if r][1:9]
    assert "(B)" in held[0]["q"]
    with pytest.raises(ValueError):
        probe.held_rows(data, tmp_path, "viscot", 11)


def test_choice_uses_only_listed_options_at_first_position():
    tok = Mock()
    tok.encode.side_effect = lambda x, **kw: [{"A": 1, "B": 2, "C": 3}[x]]
    choices = probe.option_ids(tok, "What?\n(A) cat\n(B) dog", "B")
    assert choices == [1, 2]
    logits = torch.tensor([[1.0, 0.0, 3.0, 9.0]])
    score = probe.answer_score(logits, torch.tensor([2]), choices)
    assert score["correct"] is True  # token 3 wins globally but isn't listed
    assert score["ce"] == pytest.approx(-logits.log_softmax(-1)[0, 2].item())
    with pytest.raises(ValueError):
        probe.option_ids(tok, "What?\n(A) cat\n(B) dog", "C")


def test_oversized_lr_grid_fails_before_inference(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100)).save(path)
    backbone = Mock(merge_size=2, patch_size=16)
    processor = Mock()
    processor.image_processor.return_value = {"image_grid_thw": torch.tensor([[1, 52, 52]])}
    with pytest.raises(ValueError, match="LR grid"):
        probe.evaluate(backbone, processor, {"path": path}, "viscot")
    backbone.visual_tokens.assert_not_called()


def tiny_backbone(tmp_path):
    from test_ldat_pipeline import save_tiny_model
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    from ldat_eval.backbone import VLMBackbone

    _, processor = save_tiny_model(tmp_path)
    config = Qwen3_5Config(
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
    backbone = VLMBackbone(Qwen3_5ForConditionalGeneration(config).eval(), "qwen3_5")
    return backbone, processor


def test_real_qwen_matched_positions_and_answer_only_ce(tmp_path):
    backbone, processor = tiny_backbone(tmp_path)
    path = tmp_path / "sample.png"
    Image.fromarray(np.random.default_rng(4).integers(0, 255, (56, 84, 3), dtype=np.uint8)).save(path)
    row = {"path": str(path), "q": "What color", "a": "red color", "boxes": [[0.1, 0.1, 0.4, 0.4]]}
    calls = []
    forward = backbone.forward

    def capture(**kw):
        out = forward(**kw)
        calls.append((kw, out.logits))
        return out

    with patch.object(backbone, "forward", side_effect=capture):
        result = probe.evaluate(backbone, processor, row, "viscot", grid=2)
    assert result["answer_tokens"] == 2
    assert result["lr_tokens"] == 6
    assert len(calls) == len(result["scores"]) == 6
    first, logits = calls[0]
    assert first["mm_token_type_ids"].sum() == 6
    assert logits.shape == (1, 2, 128)
    # The input ends with the first answer token. The loss predicts red, color, excluding EOS.
    embed = backbone.model.get_input_embeddings()
    torch.testing.assert_close(first["inputs_embeds"][0, -1], embed(torch.tensor(9)))
    expected = torch.nn.functional.cross_entropy(logits[0], torch.tensor([9, 8]))
    assert result["scores"]["LR-only"]["ce"] == pytest.approx(expected.item())
    for args, _ in calls[1:]:
        assert args["mm_token_type_ids"].sum() == 10
        torch.testing.assert_close(args["position_ids"], calls[1][0]["position_ids"])
        non_image = args["mm_token_type_ids"] == 0
        torch.testing.assert_close(args["inputs_embeds"][non_image], calls[1][0]["inputs_embeds"][non_image])
    # Without any downsampling both sources have exactly the same pixels.
    for kind in ("Global", "Crop"):
        assert result["scores"][f"LR-{kind}"] == result["scores"][f"HR-{kind}"]
