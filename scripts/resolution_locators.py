"""Frozen LR-only locators for experiment 3. No labels, boxes, or native pixels as inputs."""

import math

import torch

from ldat_eval.backbone import where_prefix
from ldat_eval.checkpoints import load_head
from llava.model.where_dat import _WhereXAttnHead
from scripts.intrinsic_probe import NEUTRAL, image_attention, relative_map
from scripts.offset_feat_train import _place, nms_peaks
from scripts.resolution_views import PEAK_CELLS, UNION_K, UNION_TAU


def cn_boxes(cn):
    """Keep the individual E3 boxes in descending peak order, before union."""
    return _decode_peaks(cn, UNION_TAU)[0]


def _decode_peaks(cn, tau):
    h, w, channels = cn.shape
    if channels != 5 or not torch.isfinite(cn).all():
        raise ValueError("Invalid CenterNet output")
    boxes = []
    peaks = nms_peaks(cn[..., 0], UNION_K, 2, tau)
    for y, x in peaks:
        o = cn[y, x]
        width, height = (math.exp(float(v)) for v in o[1:3].clamp(-5, 6))
        box = _place((x + float(o[3])) / w, (y + float(o[4])) / h, width / w, height / h)
        boxes.append(tuple(min(1.0, max(0.0, v)) for v in box))
    return boxes, peaks


def cn_peaks(cn):
    """E7 fixed four and the E3 thresholded prefix from a single heatmap."""
    boxes, peaks = _decode_peaks(cn, 0.0)
    p = cn[..., 0].float().flatten().softmax(0).reshape(cn.shape[:2])
    probs = [float(p[y, x]) for y, x in peaks]
    return boxes, probs, sum(v >= UNION_TAU * probs[0] for v in probs)


def decode(where, cn, relative):
    """Three matched peak windows and the project's CenterNet box decoder without a native floor."""
    h, w = where.shape
    if cn.shape != (h, w, 5) or relative.shape != (h, w):
        raise ValueError("Misaligned locator grids")
    if not all(torch.isfinite(x).all() for x in (where, cn, relative)):
        raise ValueError("Non-finite locator output")

    def place(cx, cy, width, height):
        window = _place(cx / w, cy / h, width / w, height / h)
        return tuple(min(1.0, max(0.0, x)) for x in window)

    def fixed(logits):
        y, x = divmod(int(logits.flatten().argmax()), w)
        return place(x + 0.5, y + 0.5, PEAK_CELLS, PEAK_CELLS)

    left, top, right, bottom = zip(*cn_boxes(cn))
    return {
        "where": fixed(where),
        "centernet": fixed(cn[..., 0]),
        "rel11": fixed(relative),
        "cn_union": (min(left), min(top), max(right), max(bottom)),
    }


class Locators:
    """Use E1's layer-8 hidden states and zero-based layer-11 relative text attention."""

    def __init__(self, backbone, processor, where_path, cn_path, where_layer=8, rel_layer=11):
        self.backbone = backbone
        self.processor = processor
        self.where_layer = where_layer
        backbone.validate_layer(where_layer)
        self.attention = backbone.language_model.layers[rel_layer].self_attn

        def frozen(path, outputs):
            state, meta = load_head(path, backbone, kind="where", where_layer=where_layer)
            # The E1 HD head regresses 2x object sizes. Use these directly as
            # windows. FCOS and peak-window weights also have five channels.
            if outputs == 5 and (
                meta.get("loss", "sm_centernet") != "sm_centernet" or meta.get("size_scale", 2) != 2
            ):
                raise ValueError(f"{path}: expected E1 HD CenterNet with sm_centernet and size_scale=2")
            hidden = backbone.hidden_size
            head = _WhereXAttnHead(
                hidden,
                hidden,
                d=meta.get("d", 384),
                layers=meta.get("layers", 2),
                heads=meta.get("heads", 6),
                max_hw=512,
                n_out=outputs,
            )
            head.load_state_dict(state)
            return head.float().to(backbone.model.device).eval().requires_grad_(False)

        self.where = frozen(where_path, 1)
        self.cn = frozen(cn_path, 5)

    def _read(self, lr, question, heads, cn_only=False, decoder=cn_boxes):
        backbone = self.backbone
        text = where_prefix(self.processor, lr, question, "train")
        enc = self.processor(text=[text], images=[lr], return_tensors="pt")
        inp = {k: v.to(backbone.model.device) for k, v in enc.items() if torch.is_tensor(v)}
        inp["pixel_values"] = inp["pixel_values"].to(backbone.visual.dtype)
        captured = []

        def grab(mod, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            rope = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            captured.append((hidden, rope))

        hook = None if cn_only else self.attention.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            out = backbone.forward(
                **inp, output_hidden_states=heads, return_dict=True, use_cache=False, logits_to_keep=1
            )
        finally:
            if hook is not None:
                hook.remove()
        ids = inp["input_ids"][0]
        img = (ids == backbone.model.config.image_token_id).nonzero().flatten()
        txt = torch.arange(int(img[-1]) + 1, ids.numel(), device=ids.device)
        h, w = lr.height // backbone.factor, lr.width // backbone.factor
        if img.numel() != h * w or (not cn_only and len(captured) != 1):
            raise ValueError("Invalid LR token grid or missing full attention")
        if cn_only:
            states = out.hidden_states[self.where_layer][0]
            return decoder(self.cn(states[img].reshape(h, w, -1), states[txt]))
        attn = image_attention(self.attention, *captured[0], img, txt).mean((0, 1)).reshape(h, w)
        if not heads:
            return attn
        states = out.hidden_states[self.where_layer][0]
        cells, text_states = states[img].reshape(h, w, -1), states[txt]
        return attn, self.where(cells, text_states), self.cn(cells, text_states)

    @torch.inference_mode()
    def boxes(self, lr, question):
        """One actual locator pass. No neutral prompt or unrelated attention maps."""
        return self._read(lr, question, True, cn_only=True)

    @torch.inference_mode()
    def peaks(self, lr, question):
        return self._read(lr, question, True, cn_only=True, decoder=cn_peaks)

    @torch.inference_mode()
    def __call__(self, lr, question):
        attn, where, cn = self._read(lr, question, True)
        neutral = self._read(lr, NEUTRAL, False)
        return decode(where, cn, relative_map(attn, neutral))
