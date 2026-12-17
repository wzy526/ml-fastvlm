"""Controls for reading question-dependent localization from a frozen Qwen3.5."""

from itertools import combinations

import torch

NEUTRAL = "Describe the image."


def full_layers(layers):
    # Transformers versions differ on layer_type vs block_type. Only the
    # softmax blocks of Qwen3.5 have self_attn (GatedDeltaNet has linear_attn).
    indices = [i for i, block in enumerate(layers) if getattr(block, "self_attn", None) is not None]
    if not indices:
        raise ValueError("No full-attention blocks found in the language model")
    return indices


def image_attention(attn, h, rope, img, txt):
    """[heads, text, image] from one unpadded causal prefill, without storing N x N attention."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    hd, n = attn.head_dim, h.shape[1]
    # The second half of each head's projection is a gate, not a query.
    q = attn.q_norm(attn.q_proj(h).view(1, n, -1, hd * 2)[..., :hd]).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(h).view(1, n, -1, hd)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = q[0, :, txt].float() @ k[0].float().transpose(-1, -2)
    scores *= getattr(attn, "scaling", hd**-0.5)
    scores.masked_fill_(torch.arange(n, device=h.device)[None, :] > txt[:, None], -torch.inf)
    return torch.softmax(scores, -1)[..., img]


def relative_map(question, neutral):
    """Divide spatial probabilities after pooling heads. Floor at 1e-6 of uniform mass."""
    q, b = question.float(), neutral.float()
    q, b = q / q.sum(), b / b.sum()
    ratio = q / b.clamp_min(1e-6 / b.numel())
    result = ratio / ratio.sum()
    if not torch.isfinite(result).all():
        raise ValueError("Invalid question or neutral attention mass")
    return result


def pair_indices(rows):
    """Group possible noun swaps at one row per image, before sharding across ranks."""
    pairs, owner = {}, {}
    for i, row in enumerate(rows):
        if row.get("qtype") not in ("relpos", "pick"):
            continue
        labels = [s.strip() for s in (row.get("phrase") or "").split("|")]
        boxes = row["boxes"]
        if len(labels) != len(boxes):
            continue
        for (a, x), (b, y) in combinations(zip(labels, boxes), 2):
            if not a or not b or a.casefold() == b.casefold():
                continue
            if min(x[2], y[2]) > max(x[0], y[0]) and min(x[3], y[3]) > max(x[1], y[1]):
                continue
            index = owner.setdefault(row["path"], i)
            pairs.setdefault(index, []).append(((a, x), (b, y)))
    return pairs


def _pair_masks(boxes, h, w, device):
    y = torch.arange(h, device=device)[:, None]
    x = torch.arange(w, device=device)[None, :]
    a, b = [(x + 1 > l * w) & (x < r * w) & (y + 1 > t * h) & (y < d * h) for l, t, r, d in boxes]
    if not (a.any() and b.any()) or (a & b).any():
        return None
    return a, b


def select_pair(candidates, h, w):
    """Choose using only the actual grid and annotations, before scoring either query."""
    for pair in candidates:
        if _pair_masks([box for _, box in pair], h, w, "cpu") is not None:
            return pair
    return None


def pair_metrics(first, second, boxes):
    """Two noun-only changes on the same image. Reject overlapping LR supports.

    choice: mean two-way object accuracy, using per-cell mean to avoid an area bonus.
    both: correct strict preference on BOTH prompts. match: correct two-by-two
    assignment by summed score. peak_both: both top cells overlap their own target.
    Ties count as half for choice/match, never a successful strict switch.
    """
    names = list(first)
    m = torch.stack([torch.stack([maps[name] for name in names]) for maps in (first, second)]).float()
    h, w = m.shape[-2:]
    masks = _pair_masks(boxes, h, w, m.device)
    if masks is None:
        return None
    a, b = masks
    m = m / m.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    if not torch.isfinite(m).all():
        raise ValueError("Non-finite localization map")
    diff = m[..., a].mean(-1) - m[..., b].mean(-1)
    d1, d2 = diff[0], -diff[1]
    peak = m.flatten(-2).argmax(-1)
    hits = a.flatten()[peak[0]] & b.flatten()[peak[1]]

    def vote(d):
        return (d.sign() + 1) / 2

    values = torch.stack([(vote(d1) + vote(d2)) / 2, (d1 > 0) & (d2 > 0), vote(d1 + d2), hits], -1).tolist()
    keys = ("choice", "both", "match", "peak_both")
    return {name: dict(zip(keys, v)) for name, v in zip(names, values)}
