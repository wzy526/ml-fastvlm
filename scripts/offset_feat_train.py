#!/usr/bin/env python3
"""Coarse-to-fine DAT on HR ViT tokens: question only in the coarse stage, a plain
(text-free) DAT offset head inside each window, sampling on the HR feature map.

  LR image + question -> LM layer 8 -> where-head map -> K windows (NMS peaks, default 4)
  whole image (<= --hr_full_cap tokens) -> frozen ViT -> HR map; X_k = the map under window k
  (--hr_source window: each window's pixels through the ViT on their own instead)
  offset head (shared over windows, one offset group, all C channels, no FiLM):
      X_k -> dwconv kxk -> LayerNorm -> GELU -> adaptive pool to (gh, gw) -> 1x1 (no bias,
      zero init) -> tanh * max_off            (offsets in reference-cell units)
  P_k = R_k + 2 * off / (gw, gh)   (R_k = cell centres of a uniform gh x gw grid, window-local
      [-1, 1] coords, clamped to the window)  ->  Z_k = grid_sample(X_k, P_k)  (gh*gw, C)
  Z_1..Z_K replace the image tokens of K second images in [LR, q, hint, img_1..img_K, q];
  --pe global: their M-RoPE h / w come from the sample points mapped back to full-image
  coordinates (global_positions); loss = CE over the GT answer tokens; only the head trains.

Budget: --crop_tok total, split evenly over the K windows (each window's grid keeps its
aspect, crop_geometry), or --grid N for N x N per window.

Held-out (training) and accuracy (--eval_dataset) both score the same windows four ways:
  crop   window pixels resized to gh x gw tokens -> ViT (the current pixel path)
  fpool  X_k average-pooled to gh x gw
  fzero  X_k bilinearly sampled at R_k (the head at step 0)
  net    X_k sampled at R_k + learned offsets
Pixel-space configs (--cfgs crop,dat,pwarp; no HR feature map is computed then):
  dat    analytic DAT warp of the window pixels (_where_dat_image on the crop's gh x gw grid) -> ViT
  pwarp  offsets predicted from the crop's tokens, upsampled to a pixel grid, grid_sample of the
         window (resized to --src_scale x the output, capped at native) -> ViT, gradients through it
  ldat   learned DAT: density over the window = softmax(log where-head p + LDatHead(window tokens,
         log p)); its x / y marginals -> the analytic DAT's inverse-CDF warp (differentiable) of the
         window pixels -> ViT. Window = analytic DAT's adaptive one (--ldat_win dat), so step 0 ~= dat;
         trained with answer CE + --box_w x KL(box target || density) when the row has a box.
         --ldat_sample feat: the same points read from the window's native ViT map, no second ViT.
Accuracy uses option-letter scoring (argmax over the option letters' logits at the first
answer position), the same for all four.

    torchrun --nproc_per_node 8 scripts/offset_feat_train.py \
        --model_path $E/checkpoint-1000 --where_head_pt $E/loc/where_lm8_ce20.pt \
        --train_json $OSS_DATA/extra_0916/viscot_bbox.train.json --held_from_train 3000 \
        --crop_tok 400 --n_win 1 --min_win_ratio 2 --steps 400 --save $E/loc/offset_feat.pt
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from offset_conv_train import ChannelNorm, load_rows, sign_p


class OffsetHead(nn.Module):
    """[LN] -> [1x1 C->d] -> [pool] -> dwconv kxk -> norm -> GELU -> [pool] -> 1x1 d->2.
    pool 'before': the dwconv runs on the gh x gw reference grid (k reference cells of
    context); 'after': on the HR tokens (k HR tokens, ~1-2 reference cells at 3-6x down).
    max_off <= 0: unconstrained offsets (the window clamp in sample_tokens still applies)."""

    def __init__(self, c, k=7, max_off=2.0, d=0, pool="after", norm="ln", in_ln=False,
                 conv_bias=True, pw_std=0.0):
        """conv_bias False: no bias on the 1x1 projection / dwconv (the norm follows).
        pw_std 0: last 1x1 zero-initialised (step 0 = the reference grid); > 0: N(0, pw_std)."""
        super().__init__()
        self.max_off, self.pool = max_off, pool
        self.in_ln = ChannelNorm(c) if in_ln else nn.Identity()
        if d > 0 and d != c:
            self.proj = nn.Conv2d(c, d, 1, bias=conv_bias)
        else:
            self.proj, d = nn.Identity(), c
        self.dw = nn.Conv2d(d, d, k, padding=k // 2, groups=d, bias=conv_bias)
        self.norm = ChannelNorm(d) if norm == "ln" else nn.InstanceNorm2d(d, affine=True)
        self.act = nn.GELU()
        self.pw = nn.Conv2d(d, 2, 1, bias=False)
        if pw_std > 0:
            nn.init.normal_(self.pw.weight, std=pw_std)
        else:
            nn.init.zeros_(self.pw.weight)

    def forward(self, x, gh, gw):
        """x (1, C, Hh, Wh) HR window tokens -> (1, 2, gh, gw) offsets in reference cells."""
        x = self.proj(self.in_ln(x))
        if self.pool == "before":
            x = F.adaptive_avg_pool2d(x, (gh, gw))
        h = self.act(self.norm(self.dw(x)))
        if self.pool == "after":
            h = F.adaptive_avg_pool2d(h, (gh, gw))
        o = self.pw(h)
        return torch.tanh(o) * self.max_off if self.max_off > 0 else o


class LDatHead(nn.Module):
    """Learned DAT density: window features (h x w) + the where-head's log p on the same cells (one
    extra channel, window-centred; the question reaches the head only through p) -> a residual
    logit map added to log p. Last conv zero-init, so step 0 is the analytic DAT density."""

    def __init__(self, c, d=256):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d))
        self.conv = nn.Sequential(nn.Conv2d(d + 1, d, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(d, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, f, lp):
        """f (1, C, h, w) window cells, lp (h, w) log where-head p -> (h, w) residual logits."""
        h, w = f.shape[-2:]
        x = self.inp(f.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(1, -1, h, w)
        x = torch.cat([x, (lp - lp.mean())[None, None]], 1)
        return self.out(self.conv(x))[0, 0]


class WinScaleHead(nn.Module):
    """Learned window scale on top of the analytic DAT window. Reads the whole where-head
    probability map (resized to n x n, two conv layers), so a tight peak and a spread-out
    map are distinguishable, and outputs one multiplier in [0.6, 1.8]. The last layer is
    near-zero init, so step 0 stays at 1.2, i.e. the analytic window."""

    def __init__(self, n=8, d=16):
        super().__init__()
        self.n = n
        self.conv = nn.Sequential(nn.Conv2d(1, d, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        self.out = nn.Linear(d, 1)
        nn.init.uniform_(self.out.weight, -1e-3, 1e-3)   # small, not zero: tanh at exactly 0 has no gradient
        nn.init.zeros_(self.out.bias)

    def forward(self, logits):
        p = torch.softmax(logits.float().flatten(), 0).reshape(1, 1, *logits.shape[-2:])
        x = F.interpolate(p, size=(self.n, self.n), mode="bilinear", align_corners=False)
        h = self.conv(x).mean(dim=(-2, -1))
        return 1.2 + 0.6 * torch.tanh(self.out(h)[0, 0])             # (0.6, 1.8), 1.2 at init


def _ste_clamp(v, lo=None, hi=None):
    """Clamp in the forward pass, but pass the gradient through unchanged: a window already
    sitting on the image border would otherwise get zero gradient and the scale could not move."""
    c = v
    if lo is not None:
        c = torch.clamp(c, min=lo)
    if hi is not None:
        c = torch.clamp(c, max=hi)
    return v + (c - v).detach()


def scale_window(box, win, sigma):
    """`win` resized by `sigma` about the head's top box centre, clamped to the image."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w2, h2 = (win[2] - win[0]) / 2 * sigma, (win[3] - win[1]) / 2 * sigma
    w2, h2 = _ste_clamp(w2, hi=0.5), _ste_clamp(h2, hi=0.5)
    x0 = _ste_clamp(cx - w2, lo=0.0)
    y0 = _ste_clamp(cy - h2, lo=0.0)
    x0 = torch.where(x0 + 2 * w2 > 1, 1 - 2 * w2, x0)
    y0 = torch.where(y0 + 2 * h2 > 1, 1 - 2 * h2, y0)
    return x0, y0, x0 + 2 * w2, y0 + 2 * h2


def inv_cdf(d, u):
    """d (G,) positive bin densities on [0, 1], u (N,) in [0, 1] -> F^-1(u) in [0, 1],
    piecewise linear, differentiable in d."""
    G = d.shape[0]
    c = torch.cat([d.new_zeros(1), torch.cumsum(d, 0)])
    c = c / c[-1]
    idx = (torch.searchsorted(c.detach(), u.contiguous(), right=True) - 1).clamp(0, G - 1)
    c0, c1 = c[idx], c[idx + 1]
    return (idx.to(d.dtype) + ((u - c0) / (c1 - c0).clamp_min(1e-8)).clamp(0, 1)) / G


def sample_feat_map(fmap, dx, dy, gh, gw, s=1):
    """fmap (1, C, h, w) ViT tokens of the window, dx / dy its axis densities -> (gh*gw, C)
    tokens bilinearly read at the inverse-CDF grid; s > 1 reads s x s points per cell and
    averages them, so a stretched cell still covers its area. Differentiable in dx / dy."""
    ux = (torch.arange(gw * s, device=fmap.device, dtype=dx.dtype) + 0.5) / (gw * s)
    uy = (torch.arange(gh * s, device=fmap.device, dtype=dy.dtype) + 0.5) / (gh * s)
    sy, sx = torch.meshgrid(inv_cdf(dy, uy) * 2 - 1, inv_cdf(dx, ux) * 2 - 1, indexing="ij")
    z = F.grid_sample(fmap, torch.stack([sx, sy], -1)[None].to(fmap.dtype), mode="bilinear",
                      padding_mode="border", align_corners=False)
    if s > 1:
        z = F.avg_pool2d(z, s)
    return z[0].flatten(1).t()


LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
DAT_VARIANT = re.compile(r"(dr|ob)([0-9.]+)(?:a([0-9.]+))?")   # dr8 / ob8a0.9: DAT, ratio 8 (alpha 0.9), where-head / GT-box density
# gb2: crop of 2 x the GT box, >= native tokens; gb2u: no floor (upsampled). Box errors, drawn once per
# question (shared by all cfgs): p centre = the where-head's top cell; nS centre + N(0, S) LR cells;
# sS size x exp(N(0, S)). gb2upn1s0.4: top cell + 1-cell noise, size noise 0.4, no floor.
ORACLE_RECT = re.compile(r"gb([0-9.]+)(u?)(p?)(?:n([0-9.]+))?(?:s([0-9.]+))?")
GLOBAL_WARP = re.compile(r"g([wp])([0-9.]+)")   # gw0.8 / gp0.8: whole-image warp, alpha 0.8, GT-box / where-head density


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + ((x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()).to(y.dtype) * self.scale


def add_lora(model, r, alpha):
    """Wrap the LM's attention / MLP projections (never the ViT or the where-head) -> {name: LoRALinear}."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.split(".")[-1] in LORA_TARGETS
             and "visual" not in n and "where_head" not in n]
    out = {}
    for n in names:
        parent, leaf = n.rsplit(".", 1)
        p = model.get_submodule(parent)
        out[n] = LoRALinear(getattr(p, leaf), r, alpha)
        setattr(p, leaf, out[n])
    return out


def ref_grid(gh, gw, dev):
    xs = (torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) / gw * 2 - 1
    ys = (torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) / gh * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1)


def sample_tokens(src, off, sbox=(0.0, 0.0, 1.0, 1.0)):
    """src (1, C, Hs, Ws) feature map, sbox = the window inside src as [0, 1] fractions,
    off (1, 2, gh, gw) -> tokens (gh*gw, C), window-local points (gh, gw, 2) in [-1, 1]."""
    gh, gw = off.shape[-2:]
    shift = torch.stack([2 * off[0, 0] / gw, 2 * off[0, 1] / gh], -1)
    P = (ref_grid(gh, gw, src.device) + shift).clamp(-1, 1)
    x0, y0, x1, y1 = sbox
    G = torch.stack([(x0 + (P[..., 0] + 1) / 2 * (x1 - x0)) * 2 - 1,
                     (y0 + (P[..., 1] + 1) / 2 * (y1 - y0)) * 2 - 1], -1)
    z = F.grid_sample(src, G[None], mode="bilinear", padding_mode="border", align_corners=False)
    return z[0].flatten(1).t(), P


def global_positions(pos3d, blocks, wins, pts):
    """M-RoPE (t, h, w) of each window's tokens from where its points sit in the full image:
    h / w = start + the point's coordinate on a full-image grid at that window's reference
    spacing (zero offsets on a window at the image origin = the stock grid). Later positions
    shift so text keeps following the image's largest position."""
    pos = pos3d.clone().float()
    for (a, b), w, P in zip(blocks, wins, pts):
        s = float(pos[0, 0, a])
        px0, py0, px1, py1 = w["px"]
        P = P.detach().float()
        xg = px0 / (px1 - px0) * w["gw"] + (P[..., 0] + 1) / 2 * w["gw"] - 0.5
        yg = py0 / (py1 - py0) * w["gh"] + (P[..., 1] + 1) / 2 * w["gh"] - 0.5
        old_max = float(pos[:, 0, a:b].max())
        pos[1, 0, a:b] = s + yg.flatten()
        pos[2, 0, a:b] = s + xg.flatten()
        pos[:, 0, b:] += float(pos[:, 0, a:b].max()) - old_max
    return pos


def nms_peaks(logits, k, dist_cells, tau):
    """Up to k (row, col) peaks of the head map, >= dist_cells apart (Chebyshev); a later
    peak needs >= tau x the top cell's probability."""
    p = torch.softmax(logits.float().reshape(-1), -1).reshape(logits.shape)
    H, W = p.shape
    q = p.clone()
    out, top = [], float(p.max())
    for _ in range(k):
        v, i = q.reshape(-1).max(0)
        if out and float(v) < tau * top:
            break
        cy, cx = divmod(int(i), W)
        out.append((cy, cx))
        q[max(0, cy - dist_cells + 1):cy + dist_cells, max(0, cx - dist_cells + 1):cx + dist_cells] = -1
    return out


def _place(cx, cy, w, h):
    """xyxy window of w x h (fractions, capped at 1) centred at (cx, cy), shifted inside the image."""
    w, h = min(w, 1.0), min(h, 1.0)
    cx, cy = min(max(cx, w / 2), 1 - w / 2), min(max(cy, h / 2), 1 - h / 2)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _floor(win, a):
    """`win` grown about its centre (aspect kept) to area fraction >= a, as ldat_eval's native floor."""
    w, h = win[2] - win[0], win[3] - win[1]
    if w * h >= a:
        return win
    s = math.sqrt(a / (w * h))
    w, h = w * s, h * s
    if w > 1:
        w, h = 1.0, a
    elif h > 1:
        w, h = a, 1.0
    return _place((win[0] + win[2]) / 2, (win[1] + win[3]) / 2, w, h)


def _iou(a, b):
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-12)


def centre_error(gts, logits, bout, gh, gw, floor_a, c=2.0, tau=0.25, k=4, size_scale=1.0):
    """Localisation error vs the GT boxes of one question (one per target, xyxy fractions);
    distances in LR cells, to the nearest target. n: targets; side: the longest target side.
    Where-head top cell: in some box, overlapping some box, distance.
    CenterNet (bout (H, W, 5), else None): top-cell centre = cell + offset, in some box / distance /
    IoU of its regressed box with the nearest target; the union peaks (tau, k): count, share of
    targets found (a peak in the box or <= 1 cell from its centre), all found; the cn_union window
    (union of c x the peaks' boxes, native floor): share of target centres inside, all targets
    fully inside, area (image fraction). size_scale: the head regresses this x the object box
    (where_head.py --size_scale); boxes here are object boxes, the window c x them."""
    cs = [((g[0] + g[2]) / 2, (g[1] + g[3]) / 2) for g in gts]
    inb = lambda x, y, g: g[0] <= x <= g[2] and g[1] <= y <= g[3]
    dists = lambda x, y: [math.hypot((x - gx) * gw, (y - gy) * gh) for gx, gy in cs]
    ty, tx = divmod(int(logits.argmax()), gw)
    ux, uy = (tx + 0.5) / gw, (ty + 0.5) / gh
    cell = (tx / gw, ty / gh, (tx + 1) / gw, (ty + 1) / gh)
    e = dict(n=len(gts), side=max(max((g[2] - g[0]) * gw, (g[3] - g[1]) * gh) for g in gts),
             w_in=float(any(inb(ux, uy, g) for g in gts)), w_dist=min(dists(ux, uy)),
             w_cell=float(any(_iou(cell, g) > 0 for g in gts)))
    if bout is None:
        return e
    bout = bout.float()

    def box(by, bx):
        o = bout[by, bx]
        bw, bh = (math.exp(float(v)) / size_scale for v in o[1:3].clamp(-5, 6))
        return (bx + float(o[3])) / gw, (by + float(o[4])) / gh, bw / gw, bh / gh

    ty, tx = divmod(int(bout[..., 0].argmax()), gw)
    cx, cy, bw, bh = box(ty, tx)
    peaks = [box(r, q) for r, q in nms_peaks(bout[..., 0], k, 2, tau)]
    win = [_place(px, py, c * pw, ph * c) for px, py, pw, ph in peaks]
    win = _floor((min(b[0] for b in win), min(b[1] for b in win),
                  max(b[2] for b in win), max(b[3] for b in win)), floor_a)
    d = dists(cx, cy)
    near = gts[int(np.argmin(d))]
    found = [any(inb(px, py, g) or dists(px, py)[i] <= 1 for px, py, _, _ in peaks)
             for i, g in enumerate(gts)]
    e.update(c_in=float(any(inb(cx, cy, g) for g in gts)), c_dist=min(d),
             c_iou=_iou((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), near),
             c_np=float(len(peaks)), c_rec=float(np.mean(found)), c_all=float(all(found)),
             c_win=float(np.mean([win[0] <= gx <= win[2] and win[1] <= gy <= win[3] for gx, gy in cs])),
             c_cover=float(all(win[0] <= g[0] and win[1] <= g[1] and win[2] >= g[2] and win[3] >= g[3]
                               for g in gts)),
             c_area=(win[2] - win[0]) * (win[3] - win[1]))
    # recall after NMS, every peak its own box (c x its object box, no union): per (k, tau), the
    # share of targets fully inside some box and whether all are, without / with the native floor
    sm = torch.softmax(bout[..., 0].reshape(-1), 0).reshape(gh, gw)
    pk = nms_peaks(bout[..., 0], max(k for k, _ in RECALL_SETS), 2, 0.0)
    pv = [float(sm[r, q]) for r, q in pk]
    bx = [box(r, q) for r, q in pk]
    inside = lambda w, g: w[0] <= g[0] and w[1] <= g[1] and w[2] >= g[2] and w[3] >= g[3]
    for kk, tt in RECALL_SETS:
        sel = [b for b, v in zip(bx, pv) if v >= tt * pv[0]][:kk]
        ws = [_place(px, py, c * pw, c * ph) for px, py, pw, ph in sel]
        for fl, wl in (("", ws), ("f", [_floor(w, floor_a) for w in ws])):
            cov = [any(inside(w, g) for w in wl) for g in gts]
            e[f"r{fl}_{kk}_{tt:g}"], e[f"a{fl}_{kk}_{tt:g}"] = float(np.mean(cov)), float(all(cov))
        e[f"n_{kk}_{tt:g}"] = float(len(sel))
        e[f"area_{kk}_{tt:g}"] = float(sum((w[2] - w[0]) * (w[3] - w[1]) for w in ws))

    def nearest(px, py):
        return int(np.argmin([(px - gx) ** 2 * gw * gw + (py - gy) ** 2 * gh * gh for gx, gy in cs]))

    def cell_of(x, y):
        # the cell centernet_targets supervises: int(centre x grid), clamped
        return min(gh - 1, max(0, int(y * gh))), min(gw - 1, max(0, int(x * gw)))

    def wh(g):
        return max(g[2] - g[0], 1e-6), max(g[3] - g[1], 1e-6)

    px, py, pw, ph = bx[0]
    gw_, gh_ = wh(gts[nearest(px, py)])
    e["sz_top"] = math.sqrt((pw * ph) / (gw_ * gh_))
    e["sz_top_w"], e["sz_top_h"] = pw / gw_, ph / gh_
    cell_s, cell_w, cell_h, cell_box = [], [], [], []
    for g in gts:
        cy, cx = cell_of((g[0] + g[2]) / 2, (g[1] + g[3]) / 2)
        _, _, sw, sh = box(cy, cx)
        gw_, gh_ = wh(g)
        cell_s.append(math.sqrt((sw * sh) / (gw_ * gh_)))
        cell_w.append(sw / gw_)
        cell_h.append(sh / gh_)
        cell_box.append((sw, sh))
    e["sz_cell"], e["sz_cell_w"], e["sz_cell_h"] = cell_s, cell_w, cell_h
    area_of = lambda w: (w[2] - w[0]) * (w[3] - w[1])
    for kk in MARG_K:
        sel = bx[:kk]
        for c in MARG_C:
            tag = f"{c:g}_{kk}"
            ws = [_place(qx, qy, c * qw, c * qh) for qx, qy, qw, qh in sel]
            cov = [any(inside(w, g) for w in ws) for g in gts]
            e[f"mp_{tag}"], e[f"ma_{tag}"] = float(np.mean(cov)), float(all(cov))
            e[f"mr_{tag}"] = float(sum(map(area_of, ws)))
            wf = [_floor(w, floor_a) for w in ws]
            cov = [any(inside(w, g) for w in wf) for g in gts]
            e[f"mf_{tag}"], e[f"mfa_{tag}"] = float(np.mean(cov)), float(all(cov))
            gs = []
            for qx, qy, _, _ in sel:
                gw_, gh_ = wh(gts[nearest(qx, qy)])
                gs.append(_place(qx, qy, c * gw_, c * gh_))
            cov = [any(inside(w, g) for w in gs) for g in gts]
            e[f"ms_{tag}"], e[f"msa_{tag}"] = float(np.mean(cov)), float(all(cov))
            e[f"msr_{tag}"] = float(sum(map(area_of, gs)))
    for c in MARG_C:
        own, ws = [], []
        for g, (sw, sh) in zip(gts, cell_box):
            w = _place((g[0] + g[2]) / 2, (g[1] + g[3]) / 2, c * sw, c * sh)
            ws.append(w)
            own.append(inside(w, g))
        cov = [any(inside(w, g) for w in ws) for g in gts]
        e[f"mco_{c:g}"], e[f"mc_{c:g}"] = float(np.mean(own)), float(np.mean(cov))
        e[f"mca_{c:g}"] = float(all(cov))
        e[f"mcr_{c:g}"] = float(sum(map(area_of, ws)))
        e[f"mcs_{c:g}"] = float(np.mean([c * rw >= 1 and c * rh >= 1 for rw, rh in zip(cell_w, cell_h)]))
    return e


RECALL_SETS = ((1, 0.0), (2, 0.0), (4, 0.0), (8, 0.0), (16, 0.0), (4, 0.25), (8, 0.1), (16, 0.05))
# Is a miss a small predicted box or an off centre? Same NMS peaks, no score threshold.
# c x the object box (c = 2 is the window the head was trained to emit). Two oracles swap in
# the GT size or the GT centre; the GT-centre one is one box per target, read at that cell.
MARG_C = (1.0, 2.0, 3.0, 4.0, 6.0)
MARG_K = (1, 4, 8, 16)


def recall_lines(errs):
    """centre_error's per-box recall after NMS, all questions and 3+ targets."""
    out = []
    for name, g in (("all", errs), ("3+ targets", [e for e in errs if e["n"] >= 3])):
        if not g or "n_1_0" not in g[0]:
            continue
        m = lambda key: np.mean([e[key] for e in g])
        for kk, tt in RECALL_SETS:
            s = f"{kk}_{tt:g}"
            out.append(f"{name} n={len(g)} k {kk} tau {tt:g}: boxes {m('n_' + s):.2f} (area sum {m('area_' + s):.3f}); "
                       f"2x box: target recall {m('r_' + s):.3f}, all {m('a_' + s):.3f}; "
                       f"+640 floor: target recall {m('rf_' + s):.3f}, all {m('af_' + s):.3f}")
    return out


def map_error(gts, m, gh, gw, k=4):
    """One location map (gh, gw) vs the GT boxes, in LR cells: its top cell in some box, its distance
    to the nearest target centre (<= 1 cell counts as near), targets found by its k NMS peaks (a peak
    in the box or <= 1 cell from its centre), and the map's mass on cells overlapping a GT box."""
    m = m.detach().float().clamp_min(0)
    m = m / m.sum().clamp_min(1e-12)
    cs = [((g[0] + g[2]) / 2, (g[1] + g[3]) / 2) for g in gts]
    inb = lambda x, y, g: g[0] <= x <= g[2] and g[1] <= y <= g[3]
    dists = lambda x, y: [math.hypot((x - gx) * gw, (y - gy) * gh) for gx, gy in cs]
    ty, tx = divmod(int(m.argmax()), gw)
    ux, uy = (tx + 0.5) / gw, (ty + 0.5) / gh
    d = min(dists(ux, uy))
    peaks = [((q + 0.5) / gw, (r + 0.5) / gh) for r, q in nms_peaks(m.clamp_min(1e-12).log(), k, 2, 0.0)]
    found = [any(inb(px, py, g) or dists(px, py)[i] <= 1 for px, py in peaks) for i, g in enumerate(gts)]
    ys = torch.arange(gh, device=m.device, dtype=torch.float32)[:, None]
    xs = torch.arange(gw, device=m.device, dtype=torch.float32)[None, :]
    hit = torch.zeros(gh, gw, dtype=torch.bool, device=m.device)
    for g in gts:
        hit |= (xs + 1 > g[0] * gw) & (xs < g[2] * gw) & (ys + 1 > g[1] * gh) & (ys < g[3] * gh)
    return dict(top_in=float(any(inb(ux, uy, g) for g in gts)), dist=d, near=float(d <= 1),
                found=float(np.mean(found)), all=float(all(found)), mass=float(m[hit].sum()))


def intrinsic_lines(errs):
    """map_error per map, all questions / one target / 3+ targets; the trained heads come last."""
    if not errs or "intr" not in errs[0]:
        return []
    out = []
    names = list(errs[0]["intr"])
    names = [n for n in names if n not in ("where_head", "centernet")] + \
        [n for n in ("where_head", "centernet") if n in names]
    for group, g in (("all", errs), ("1 target", [e for e in errs if e["n"] == 1]),
                     ("3+ targets", [e for e in errs if e["n"] >= 3])):
        if not g:
            continue
        for name in names:
            v = lambda key: [e["intr"][name][key] for e in g]
            out.append(f"{group} n={len(g)} {name}: top cell in box {np.mean(v('top_in')):.3f} "
                       f"near (<=1 cell) {np.mean(v('near')):.3f} dist med {np.median(v('dist')):.2f}; "
                       f"4 peaks: targets found {np.mean(v('found')):.3f} all {np.mean(v('all')):.3f}; "
                       f"mass on GT cells {np.mean(v('mass')):.3f}")
    return out


def _flat(errs, key):
    out = []
    for e in errs:
        v = e[key]
        out.extend(v if isinstance(v, list) else [v])
    return out


def margin_lines(errs):
    """Predicted size vs GT, and recall when the centre or the size is replaced by GT.
    c is the window over the object box; floor is the 640-px native floor."""
    if not errs or "sz_top" not in errs[0]:
        return []
    out = []
    for name, g in (("all", errs), ("3+ targets", [e for e in errs if e["n"] >= 3])):
        if not g:
            continue
        def spread(key):
            v = np.array(_flat(g, key), dtype=float)
            return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)),
                    float(np.mean(v < 1)))
        med, p25, p75, lt = spread("sz_top")
        wm, _, _, _ = spread("sz_top_w")
        hm, _, _, _ = spread("sz_top_h")
        cm, c25, c75, clt = spread("sz_cell")
        cwm, _, _, _ = spread("sz_cell_w")
        chm, _, _, _ = spread("sz_cell_h")
        out.append(f"{name} n={len(g)} size ratio pred/gt: top peak vs nearest target side med {med:.2f} "
                   f"(p25 {p25:.2f} p75 {p75:.2f}, w {wm:.2f} h {hm:.2f}, pred<gt {lt:.2f}); "
                   f"at the gt-centre cell side med {cm:.2f} (p25 {c25:.2f} p75 {c75:.2f}, "
                   f"w {cwm:.2f} h {chm:.2f}, pred<gt {clt:.2f})")
        m = lambda key: float(np.mean([e[key] for e in g]))
        for kk in MARG_K:
            bits = [f"c{c:g} rec {m(f'mp_{c:g}_{kk}'):.3f} (floor {m(f'mf_{c:g}_{kk}'):.3f}) "
                    f"all {m(f'ma_{c:g}_{kk}'):.3f} (floor {m(f'mfa_{c:g}_{kk}'):.3f}) area {m(f'mr_{c:g}_{kk}'):.3f}"
                    for c in MARG_C]
            out.append(f"{name} n={len(g)} k {kk} pred centre, pred size: " + "; ".join(bits))
            bits = [f"c{c:g} rec {m(f'ms_{c:g}_{kk}'):.3f} all {m(f'msa_{c:g}_{kk}'):.3f} area {m(f'msr_{c:g}_{kk}'):.3f}"
                    for c in MARG_C]
            out.append(f"{name} n={len(g)} k {kk} pred centre, gt size: " + "; ".join(bits))
        bits = [f"c{c:g} own {m(f'mco_{c:g}'):.3f} rec {m(f'mc_{c:g}'):.3f} all {m(f'mca_{c:g}'):.3f} "
                f"size-enough {m(f'mcs_{c:g}'):.3f} area {m(f'mcr_{c:g}'):.3f}" for c in MARG_C]
        out.append(f"{name} n={len(g)} gt centre, pred size (one box per target): " + "; ".join(bits))
    return out


def centre_error_lines(errs):
    """Summary of centre_error dicts: all, then by target count (1, 2, 3+)."""
    out = []
    for name, lo, hi in (("all", 0, 99), ("1 target", 1, 2), ("2 targets", 2, 3), ("3+ targets", 3, 99)):
        g = [e for e in errs if lo <= e["n"] < hi]
        if not g:
            continue
        m = lambda key: np.mean([e[key] for e in g])
        d = np.array([e["w_dist"] for e in g])
        s = (f"{name} n={len(g)} (side med {np.median([e['side'] for e in g]):.2f}): where-head top cell "
             f"in box {m('w_in'):.3f} overlaps box {m('w_cell'):.3f} dist med {np.median(d):.2f} "
             f"(<=1 {np.mean(d <= 1):.2f}, >3 {np.mean(d > 3):.2f})")
        if "c_in" in g[0]:
            d = np.array([e["c_dist"] for e in g])
            s += (f" | CenterNet centre in box {m('c_in'):.3f} dist med {np.median(d):.2f} "
                  f"(<=1 {np.mean(d <= 1):.2f}, >3 {np.mean(d > 3):.2f}) box IoU {m('c_iou'):.3f}; "
                  f"union peaks {m('c_np'):.2f}, targets found {m('c_rec'):.3f}, all found {m('c_all'):.3f}; "
                  f"union window holds centres {m('c_win'):.3f} covers all {m('c_cover'):.3f} "
                  f"area {m('c_area'):.3f}")
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--model_family", choices=["auto", "qwen2_5_vl", "qwen3_5"], default="auto")
    ap.add_argument("--where_layer", type=int, default=8)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--where_head_pt", required=True)
    ap.add_argument("--box_head_pt", default="",
                    help="5-output CenterNet where-head: held-out eval also prints its centre / box / window "
                         "error vs GT (diagnostic only, windows still come from --where_head_pt)")
    ap.add_argument("--intrinsic", action="store_true",
                    help="with --cerr_only: also score untrained location maps read from the LM itself "
                         "(attention of the text to the image in each full-attention layer, hidden-state "
                         "similarity), next to the trained where-head / CenterNet head")
    ap.add_argument("--intrinsic_pairs", action="store_true",
                    help="also change just the named target on SA-1B relpos/pick images (one pair per image)")
    ap.add_argument("--cerr_only", action="store_true",
                    help="held-out eval prints centre / recall / margin only: skip the window ViT and the answer loss")
    ap.add_argument("--train_json", default=None)
    ap.add_argument("--held_from_train", type=int, default=3000)
    ap.add_argument("--image_root", default="~/sft_data/train_split")
    ap.add_argument("--max_train", type=int, default=20000)
    ap.add_argument("--eval_dataset", default=None, choices=["vstar", "hrbench4k", "hrbench8k"],
                    help="accuracy mode: crop / fpool / fzero (/ net with --load), psp-style json to --out")
    ap.add_argument("--load", default=None)
    ap.add_argument("--vstar_root", default="~/data/vstar_bench")
    ap.add_argument("--hrbench_parquet", default=None)
    ap.add_argument("--max_samples", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--crop_tok", type=int, default=400, help="total sampled tokens, split over the windows")
    ap.add_argument("--grid", type=int, default=0, help=">0: N x N tokens per window instead of the budget split")
    ap.add_argument("--n_win", type=int, default=4)
    ap.add_argument("--peak_dist", type=int, default=4, help="NMS distance between window centres, LR cells")
    ap.add_argument("--peak_tau", type=float, default=0.0, help="window k>1 needs >= tau x top cell probability")
    ap.add_argument("--hr_source", choices=["full", "window"], default="full",
                    help="full: one ViT pass on the whole image (<= --hr_full_cap tokens), windows cut from that "
                         "map; window: each window's pixels through the ViT on their own (<= --hr_cap tokens)")
    ap.add_argument("--hr_full_cap", type=int, default=16384)
    ap.add_argument("--hr_cap", type=int, default=4096, help="max HR tokens per window for --hr_source window")
    ap.add_argument("--pe", choices=["global", "local"], default="global",
                    help="global: window tokens' M-RoPE h/w from their sample points in full-image coordinates; "
                         "local: each window its own stock grid")
    ap.add_argument("--min_win_ratio", type=float, default=0.0,
                    help="skip samples whose window holds < ratio x its sampled tokens natively")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--max_off", type=float, default=2.0, help="tanh bound in reference cells; <= 0: unconstrained")
    ap.add_argument("--d", type=int, default=0, help="1x1 projection C -> d before the dwconv; 0: none (all C)")
    ap.add_argument("--pool", choices=["before", "after"], default="after",
                    help="pool the HR tokens to the reference grid before or after the dwconv")
    ap.add_argument("--norm", choices=["ln", "in"], default="ln", help="per-position LayerNorm or InstanceNorm")
    ap.add_argument("--in_ln", action="store_true", help="LayerNorm the ViT tokens before the head")
    ap.add_argument("--no_conv_bias", action="store_true", help="no bias on the 1x1 projection / dwconv")
    ap.add_argument("--pw_std", type=float, default=0.0,
                    help="init std of the last 1x1 (offset) conv; 0 = zero init (step 0 = reference grid)")
    ap.add_argument("--lora_r", type=int, default=0, help=">0: LoRA on the LM projections, trained with the head")
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--lora_lr", type=float, default=1e-4)
    ap.add_argument("--train_cfg", choices=["net", "fzero", "crop", "dat", "pwarp", "ldat"], default="net",
                    help="what the second image is during training: learned feature offsets / zero offsets / "
                         "pixel crop / analytic pixel DAT / learned pixel warp")
    ap.add_argument("--cfgs", default="crop,fpool,fzero,net",
                    help="configs scored in held-out eval and accuracy mode (pixel run: crop,dat,pwarp); "
                         "zS = the crop window scaled by S about its centre, same tokens (z0.5 = 2x zoom in); "
                         "drR[aA] / obR[aA] = analytic DAT with ratio R (0: no floor), alpha A, density from the "
                         "where-head / from the GT box (oracle; held-out rows need a box); "
                         "gbC[u] = crop of C x the GT box at the grid's aspect, grown to the grid's native "
                         "pixels (u: not grown, upsampled); gwA / gpA = no window, the whole image warped "
                         "with alpha A of the GT-box / where-head density")
    ap.add_argument("--supersample", type=int, default=2,
                    help="pwarp / ldat: sample at this x the output resolution, then bicubic anti-aliased downsample")
    ap.add_argument("--ldat_in", choices=["crop", "native", "lr"], default="crop",
                    help="ldat density-head input: the window resized to the gh x gw output grid -> ViT / the "
                         "window at native resolution -> ViT (<= --hr_cap tokens; density on that grid) / "
                         "LM layer-8 LR cells")
    ap.add_argument("--ldat_sample", choices=["pixel", "feat"], default="pixel",
                    help="ldat tokens: pixel = inverse-CDF warp of the window pixels -> ViT; feat = the same "
                         "points read from the window's native ViT map (needs --ldat_in native, no 2nd ViT)")
    ap.add_argument("--ldat_win", choices=["dat", "crop"], default="dat",
                    help="ldat window: analytic DAT's adaptive window (--dat_k; zero residual ~= dat) / the crop's")
    ap.add_argument("--ldat_n", type=int, default=16, help="ldat --ldat_in lr: window cells per side")
    ap.add_argument("--ldat_d", type=int, default=256)
    ap.add_argument("--win_scale", action="store_true",
                    help="ldat: learn the window's scale factor (0.6-1.8 around the analytic window); "
                         "zero-init, so step 0 is the analytic window")
    ap.add_argument("--win_w", type=float, default=0.0,
                    help="weight of the window loss: L1 between each window edge and the GT-box edge, "
                         "so the scale is pulled toward the box size from both sides")
    ap.add_argument("--box_w", type=float, default=1.0, help="ldat: weight of the box KL on the density map")
    ap.add_argument("--tr_w", type=float, default=0.0,
                    help="ldat: weight of KL(learned density || analytic where-head density) on the window cells "
                         "(trust region around the finalized DAT)")
    ap.add_argument("--save_best", action="store_true",
                    help="--save only when the held-out loss of --train_cfg improves (step 0 counts)")
    ap.add_argument("--tok_ratio", type=float, default=0.0,
                    help=">0: tokens per window = this x the window's native tokens (w x h / 32^2), "
                         "clamped to [--tok_min, --tok_max]; replaces --crop_tok / --n_win")
    ap.add_argument("--tok_min", type=int, default=100)
    ap.add_argument("--tok_max", type=int, default=1600)
    ap.add_argument("--ans_w", type=float, default=1.0,
                    help="weight of the answer CE in training; 0: logged only (ldat trains on the box KL alone)")
    ap.add_argument("--box_lambda", type=float, default=0.8,
                    help="ldat: box target = (1 - lambda) uniform + lambda uniform-in-box over the window cells")
    ap.add_argument("--hinge_w", type=float, default=0.0,
                    help="ldat: weight of the box hinge on the sample points (0 inside the GT box, L1 outside)")
    ap.add_argument("--ctr_w", type=float, default=0.0,
                    help="ldat: weight of the L2 of every sample point to the GT-box centre")
    ap.add_argument("--src_scale", type=float, default=2.0,
                    help="pwarp: the window is resized to this x the output resolution (capped at native) "
                         "and grid-sampled from there")
    ap.add_argument("--dat_alpha", type=float, default=0.5)
    ap.add_argument("--dat_ratio", type=float, default=1.5)
    ap.add_argument("--dat_k", type=float, default=0.6, help="adaptive window mass; <= 0: keep the window")
    ap.add_argument("--composite", type=int, default=0,
                    help=">0: paste each training image at native resolution into a 16:9 canvas this wide, "
                         "tiled with other training images (HR-Bench-8K-style); box remapped")
    ap.add_argument("--comp_max_frac", type=float, default=0.4,
                    help="composite: downscale the pasted image if a side exceeds this fraction of the canvas")
    ap.add_argument("--comp_bg", choices=["tiles", "blur", "grey"], default="tiles",
                    help="composite background: other training images / the same at 1/32 resolution "
                         "(colour blobs, nothing to confuse the question with) / flat grey")
    ap.add_argument("--held_eval_n", type=int, default=0, help=">0: held-out eval on the first N held-out rows")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_tok", type=int, default=640)
    ap.add_argument("--max_ans_tok", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--dump_pts", action="store_true",
                    help="accuracy mode: also store each config's sample points (normalised image xy per window)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.intrinsic_pairs and not args.intrinsic:
        ap.error("--intrinsic_pairs requires --intrinsic")
    if args.intrinsic and (not args.cerr_only or args.steps or args.eval_dataset or args.composite):
        ap.error("--intrinsic requires --cerr_only --steps 0 on unmodified held-out images")
    if args.save_best and args.held_from_train <= 0 and not args.eval_dataset:
        raise ValueError("--save_best requires --held_from_train > 0")
    if not args.eval_dataset and not args.train_json:
        raise SystemExit("training needs --train_json (or --eval_dataset)")
    if args.ldat_sample == "feat" and args.ldat_in != "native":
        raise SystemExit("--ldat_sample feat reads the native window map: pass --ldat_in native")
    cfgs = [c for c in args.cfgs.split(",") if c]
    if not args.eval_dataset and args.train_cfg not in cfgs:
        raise SystemExit(f"--train_cfg {args.train_cfg} must be one of --cfgs {cfgs}")
    if sum(c in cfgs for c in ("net", "pwarp", "ldat")) > 1:
        raise SystemExit("--cfgs: at most one learned config (net / pwarp / ldat)")
    learned = next((c for c in ("ldat", "pwarp", "net") if c in cfgs), None)
    need_hr = any(c in cfgs for c in ("fpool", "fzero", "net"))

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        torch.cuda.set_device(local)
    elif ddp:
        raise ValueError("CPU smoke mode supports one process")
    dev = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    torch.manual_seed(args.seed)          # same head / LoRA init on every rank; per-rank seed set after

    def say(*a):
        if rank == 0:
            print(*a, flush=True)

    from transformers import AutoProcessor
    import llava.model.where_dat as dat_mod
    from ldat_eval.backbone import load_backbone, where_prefix
    from patch_sample_probe import crop_geometry

    backbone = load_backbone(args.model_path, args.model_family, device=dev, dtype=dtype, attn=args.attn)
    backbone.validate_layer(args.where_layer)
    model = backbone.model
    factor = backbone.factor
    for p in model.parameters():
        p.requires_grad_(False)
    from ldat_eval.checkpoints import load_head, save_head
    sd, where_meta = load_head(args.where_head_pt, backbone, kind="where", where_layer=args.where_layer,
                              head_prefix="train" if backbone.family == "qwen2_5_vl" else None)
    sd = {k[len("where_head."):] if k.startswith("where_head.") else k: v for k, v in sd.items()}
    if not hasattr(model, "where_head"):
        hidden = backbone.hidden_size
        model.where_head = dat_mod._WhereXAttnHead(
            hidden, hidden, d=where_meta.get("d", 384), layers=where_meta.get("layers", 2),
            heads=where_meta.get("heads", 6), max_hw=512).to(dev)
        say("[oft] checkpoint has no where-head module; attached one")
    model.where_head.load_state_dict(sd)
    model.where_head.float().eval()
    for p in model.where_head.parameters():
        p.requires_grad_(False)
    box_head, box_scale = None, 1.0
    if args.box_head_pt:
        bsd, bmeta = load_head(args.box_head_pt, backbone, kind="where", where_layer=args.where_layer)
        if int(bsd["out.3.weight"].shape[0]) != 5:
            raise ValueError(f"{args.box_head_pt}: box head needs 5 outputs (CenterNet)")
        box_head = dat_mod._WhereXAttnHead(
            backbone.hidden_size, backbone.hidden_size, d=bmeta.get("d", 384), layers=bmeta.get("layers", 2),
            heads=bmeta.get("heads", 6), max_hw=512, n_out=5)
        box_head.load_state_dict(bsd)
        box_head.float().to(dev).eval().requires_grad_(False)
        box_scale = float(bmeta.get("size_scale", 1.0))
    attn_layers, cap = [], {}
    if args.intrinsic:
        if backbone.family != "qwen3_5":
            raise SystemExit("--intrinsic reads Qwen3.5's gated full attention")
        import intrinsic_probe as probe
        attn_layers = probe.full_layers(backbone.language_model.layers)
        for i in attn_layers:
            layer = backbone.language_model.layers[i]

            def grab(mod, a, kw, i=i):
                if cap.get("on"):
                    cap[i] = (a[0] if a else kw["hidden_states"],
                              kw["position_embeddings"] if "position_embeddings" in kw else a[1])
            layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True)
        say(f"[oft] intrinsic maps from the full-attention layers {attn_layers}")

    def intrinsic_maps(out, ids, is_img, gh, gw):
        """Untrained location maps over the LR cells, each (gh, gw), non-negative.
        attn<i>_last / attn<i>_text: layer i's softmax attention from the prompt's last token (the end
        of WHERE_HINT) / from every text token after the image, mass on each image token, mean over
        heads (recomputed from the layer's own q / k, as its forward does). sim<i>: cosine of the mean
        text hidden state with each cell's, input of layer i (shifted to >= 0). centre: the image
        centre, a prior baseline."""
        img = torch.nonzero(is_img).flatten()
        txt = torch.arange(int(img[-1]) + 1, ids.shape[0], device=ids.device)
        maps = {}
        for i in attn_layers:
            h, rope = cap.pop(i)
            p = probe.image_attention(backbone.language_model.layers[i].self_attn, h, rope, img, txt)
            maps[f"attn{i}_last"] = p[:, -1].mean(0).reshape(gh, gw)
            maps[f"attn{i}_text"] = p.mean((0, 1)).reshape(gh, gw)
        for i in sorted(set(attn_layers) | {args.where_layer}):
            hs_ = out.hidden_states[i][0].float()
            c = F.cosine_similarity(hs_[img], hs_[txt].mean(0, keepdim=True), dim=-1)
            maps[f"sim{i}"] = (c - c.min()).reshape(gh, gw)
        yy, xx = torch.meshgrid(torch.arange(gh, device=ids.device), torch.arange(gw, device=ids.device),
                                indexing="ij")
        maps["centre"] = 1.0 / (1.0 + (yy + 0.5 - gh / 2) ** 2 + (xx + 0.5 - gw / 2) ** 2)
        return maps

    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=factor ** 2, max_pixels=args.lr_tok * factor ** 2)
    hr_processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=factor ** 2, max_pixels=100_000_000)
    tok = hr_processor.tokenizer
    ip = hr_processor.image_processor
    ps, tps, ms = ip.patch_size, ip.temporal_patch_size, ip.merge_size
    mean = torch.tensor(ip.image_mean, device=dev).view(3, 1, 1)
    std = torch.tensor(ip.image_std, device=dev).view(3, 1, 1)
    image_id = model.config.image_token_id
    C = backbone.hidden_size
    embed = model.get_input_embeddings()

    if learned == "ldat":
        head = LDatHead(C, d=args.ldat_d).to(dev)
    else:
        head = OffsetHead(C, k=args.k, max_off=args.max_off, d=args.d, pool=args.pool, norm=args.norm,
                          in_ln=args.in_ln, conv_bias=not args.no_conv_bias, pw_std=args.pw_std).to(dev)
    win_head = WinScaleHead().to(dev) if args.win_scale else None
    loras = add_lora(model, args.lora_r, args.lora_alpha) if args.lora_r > 0 else {}
    lora_params = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]

    def set_lora(on):
        for m in loras.values():
            m.enabled = on

    groups = [{"params": lora_params, "lr": args.lora_lr}] if lora_params else []
    if args.train_cfg in ("net", "pwarp", "ldat"):
        groups.append({"params": list(head.parameters()), "lr": args.lr})
    if win_head is not None and args.train_cfg == "ldat":
        groups.append({"params": list(win_head.parameters()), "lr": args.lr})
    trainable = [p for g in groups for p in g["params"]]
    if ddp:
        with torch.no_grad():
            for p in list(head.parameters()) + lora_params + (list(win_head.parameters()) if win_head is not None else []):
                dist.broadcast(p.data, 0)
    torch.manual_seed(args.seed + rank)
    opt = torch.optim.AdamW(groups, weight_decay=0.0) if groups else None
    skips = {"small": 0, "other": 0}
    say(f"[oft] offset head {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M params, "
        f"LoRA r={args.lora_r} on {len(loras)} LM projections ({sum(p.numel() for p in lora_params) / 1e6:.2f}M), "
        f"train_cfg {args.train_cfg}, world {world}, {args.n_win} window(s), {args.crop_tok} tokens")

    def patchify(x):
        _, H, W = x.shape
        x = ((x - mean) / std)[None].repeat(tps, 1, 1, 1)
        gh, gw = H // ps, W // ps
        x = x.reshape(1, tps, 3, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return x.reshape(gh * gw, 3 * tps * ps * ps)

    def vit_pv(pv, thw):
        return backbone.visual_tokens(pv, thw)

    def vit_image(pil):
        """PIL (sides multiples of 32) -> merged tokens (h, w, C)."""
        x = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).to(dev)
        h, w = x.shape[1] // ps, x.shape[2] // ps
        e = vit_pv(patchify(x), torch.tensor([[1, h, w]], device=dev))
        return e.reshape(h // ms, w // ms, -1)

    def box_marginals(gt, win, alpha, ratio, G=64):
        """Oracle DAT marginals: the GT box's overlap with each of G bins per axis instead of the
        where-head p, then the same alpha mix / ratio floor as _wdat_marginals (ratio <= 1: none)."""
        def axis(b0, b1, a0, a1):
            v = [max(0.0, min(b1, a0 + (k + 1) / G * (a1 - a0)) - max(b0, a0 + k / G * (a1 - a0))) for k in range(G)]
            tot = sum(v)
            d = [(1.0 - alpha) / G + (alpha * x / tot if tot > 0 else alpha / G) for x in v]
            if ratio and ratio > 1:
                fl = max(d) / ratio
                d = [max(x, fl) for x in d]
            return d
        return axis(gt[0], gt[2], win[0], win[2]), axis(gt[1], gt[3], win[1], win[3])

    def dat_window(image, win, box, logits, px, gh, gw, ratio=None, alpha=None, gt=None):
        """Analytic DAT (= _where_dat_image, on this window's gh x gw grid) -> (merged tokens
        (gh*gw, C), cell centres (gh, gw, 2) in the crop window's [-1, 1] coords).
        ratio / alpha override --dat_ratio / --dat_alpha; gt (normalised box): oracle density, same window."""
        ratio = args.dat_ratio if ratio is None else ratio
        alpha = args.dat_alpha if alpha is None else alpha
        p = dat_mod._wdat_softmax(logits.float().tolist())
        if args.dat_k > 0:
            win = dat_mod._wdat_adaptive_window(p, box, win, args.dat_k)[0]
        W, H = image.size
        x0, y0 = int(win[0] * W), int(win[1] * H)
        x1 = min(max(int(math.ceil(win[2] * W)), x0 + 1), W)
        y1 = min(max(int(math.ceil(win[3] * H)), y0 + 1), H)
        nwin = (x0 / W, y0 / H, x1 / W, y1 / H)
        dx, dy = box_marginals(gt, nwin, alpha, ratio) if gt is not None else \
            dat_mod._wdat_marginals(p, nwin, alpha, ratio)
        return warp_tokens(image, (x0, y0, x1, y1), dx, dy, px, gh, gw)

    def warp_tokens(image, region, dx, dy, px, gh, gw):
        """Inverse-CDF warp of the pixel region (x0, y0, x1, y1) by the axis densities dx / dy onto a
        gh x gw grid -> (merged tokens (gh*gw, C), cell centres (gh, gw, 2) in px's [-1, 1] coords)."""
        W, H = image.size
        x0, y0, x1, y1 = region
        cw, ch = x1 - x0, y1 - y0
        xe = [x0 + e * cw for e in dat_mod._wdat_inv_cdf_edges(dx, gw)]
        ye = [y0 + e * ch for e in dat_mod._wdat_inv_cdf_edges(dy, gh)]
        out = Image.new("RGB", (gw * factor, gh * factor))
        for i in range(gh):
            for j in range(gw):
                bx0, by0 = int(math.floor(xe[j])), int(math.floor(ye[i]))
                bx1 = max(int(math.ceil(min(xe[j + 1], W))), bx0 + 1)
                by1 = max(int(math.ceil(min(ye[i + 1], H))), by0 + 1)
                out.paste(image.crop((bx0, by0, bx1, by1)).resize((factor, factor), Image.BICUBIC), (j * factor, i * factor))
        cx = torch.tensor([(xe[j] + xe[j + 1]) / 2 for j in range(gw)], device=dev)
        cy = torch.tensor([(ye[i] + ye[i + 1]) / 2 for i in range(gh)], device=dev)
        gy, gx = torch.meshgrid((cy - px[1]) / (px[3] - px[1]) * 2 - 1, (cx - px[0]) / (px[2] - px[0]) * 2 - 1,
                                indexing="ij")
        return vit_image(out).reshape(gh * gw, -1), torch.stack([gx, gy], -1).float()

    def rect_window(image, gt, c, floor, px, gh, gw):
        """Oracle region crop (gbC / gbCu): the smallest rectangle of the grid's aspect holding c x
        the GT box, centred on it; floor: grown until it holds gh x gw tokens natively (no upsampling).
        -> (tokens (gh*gw, C), cell centres (gh, gw, 2) in px's [-1, 1] coords)."""
        W, H = image.size
        a = gw / gh
        w = max(c * (gt[2] - gt[0]) * W, a * c * (gt[3] - gt[1]) * H, 1.0)
        h = w / a
        if floor:
            w, h = (v * max(1.0, math.sqrt(gh * gw * factor * factor / (w * h))) for v in (w, h))
        w, h = min(w, W), min(h, H)
        mx, my = (gt[0] + gt[2]) / 2 * W, (gt[1] + gt[3]) / 2 * H
        x0, y0 = min(max(mx - w / 2, 0.0), W - w), min(max(my - h / 2, 0.0), H - h)
        x1, y1 = x0 + w, y0 + h
        crop = image.crop((int(x0), int(y0), max(int(math.ceil(x1)), int(x0) + 1),
                           max(int(math.ceil(y1)), int(y0) + 1)))
        z = vit_image(crop.resize((gw * factor, gh * factor), Image.BICUBIC)).reshape(gh * gw, -1)
        ux = x0 + (torch.arange(gw, device=dev) + 0.5) / gw * w
        uy = y0 + (torch.arange(gh, device=dev) + 0.5) / gh * h
        gy, gx = torch.meshgrid((uy - px[1]) / (px[3] - px[1]) * 2 - 1, (ux - px[0]) / (px[2] - px[0]) * 2 - 1,
                                indexing="ij")
        return z, torch.stack([gx, gy], -1).float()

    def global_warp(image, logits, gt, alpha, px, gh, gw, G=256):
        """No window (gwA / gpA): the whole image inverse-CDF warped onto the gh x gw grid, axis densities
        (1 - alpha) uniform + alpha from the GT box (gt) or from the where-head softmax (gt None)."""
        W, H = image.size
        full = (0.0, 0.0, 1.0, 1.0)
        if gt is not None:
            dx, dy = box_marginals(gt, full, alpha, 0, G)
        else:
            dx, dy = dat_mod._wdat_marginals(dat_mod._wdat_softmax(logits.float().tolist()), full, alpha, 0, G)
        return warp_tokens(image, (0, 0, W, H), dx, dy, px, gh, gw)

    def aa_down(img, Ho, Wo):
        """(1, 3, Ho*s, Wo*s) supersampled -> (3, Ho, Wo): bicubic anti-aliased, like PIL's resize
        (a 2x2 average is a box filter and visibly blurrier on small text)."""
        if img.shape[-2:] == (Ho, Wo):
            return img[0]
        return F.interpolate(img, size=(Ho, Wo), mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)

    def pwarp_tokens(w):
        """Learned pixel warp: offsets (cells) from the crop's tokens, upsampled to pixels, grid-sample
        the window source image, ViT (frozen, differentiable) -> tokens, sample points, mean |off|."""
        gh, gw = w["gh"], w["gw"]
        off = head(w["crop"].t().reshape(1, -1, gh, gw).float(), gh, gw)
        Ho, Wo, s = gh * factor, gw * factor, max(args.supersample, 1)
        offp = F.interpolate(off, size=(Ho * s, Wo * s), mode="bilinear", align_corners=False)[0]
        g = ref_grid(Ho * s, Wo * s, dev)
        G = torch.stack([g[..., 0] + 2 * offp[0] / gw, g[..., 1] + 2 * offp[1] / gh], -1).clamp(-1, 1)
        img = F.grid_sample(w["psrc"][None], G[None], mode="bilinear", padding_mode="border", align_corners=False)
        img = aa_down(img, Ho, Wo)
        z = vit_pv(patchify(img), torch.tensor([[1, Ho // ps, Wo // ps]], device=dev)).reshape(gh * gw, -1)
        shift = torch.stack([2 * off[0, 0] / gw, 2 * off[0, 1] / gh], -1)
        return z, (ref_grid(gh, gw, dev) + shift).clamp(-1, 1), float(off.detach().abs().mean())

    def axis_density(m, G=64):
        """n-cell marginal -> G-bin DAT density: (1 - alpha) uniform + alpha m, neighbour ratio <= ratio."""
        m = F.interpolate(m[None, None], size=G, mode="linear", align_corners=False)[0, 0].clamp_min(0)
        d = (1 - args.dat_alpha) / G + args.dat_alpha * m / m.sum().clamp_min(1e-8)
        if args.dat_ratio > 1:
            d = torch.maximum(d, d.max() / args.dat_ratio)
        return d / d.sum()

    def ldat_tokens(pr, w, kl_only=False):
        """Learned DAT: density q over the window cells = softmax(log p_head + head(features, question)),
        its x / y marginals -> inverse-CDF warp of the window pixels (supersampled) -> ViT.
        --ldat_in crop: features = the window crop's ViT tokens (gh x gw); lr: LM layer-8 LR cells
        resampled to ldat_n x ldat_n. Returns tokens, cell-centre points, box KL (tensor, or None
        without a box); kl_only: (None, None, box KL), no image / ViT."""
        x0, y0, x1, y1 = w["lnbox"]
        gh, gw, s = w["gh"], w["gw"], max(args.supersample, 1)
        nh, nw = {"crop": (gh, gw), "native": tuple(w.get("lmap", w["crop"]).shape[-2:]),
                  "lr": (args.ldat_n, args.ldat_n)}[args.ldat_in]
        uh = (torch.arange(nh, device=dev) + 0.5) / nh
        uw = (torch.arange(nw, device=dev) + 0.5) / nw
        gy, gx = torch.meshgrid((y0 + uh * (y1 - y0)) * 2 - 1, (x0 + uw * (x1 - x0)) * 2 - 1, indexing="ij")
        Gc = torch.stack([gx, gy], -1)[None]
        if args.ldat_in == "crop":
            f = w["lfeat"].t().reshape(1, -1, gh, gw).float()
        elif args.ldat_in == "native":
            f = w["lmap"]
        else:
            f = F.grid_sample(pr["lr_map"], Gc, mode="bilinear", padding_mode="border", align_corners=False)
        pw = F.grid_sample(pr["head_p"][None, None], Gc, mode="bilinear", padding_mode="border",
                           align_corners=False)[0, 0].clamp_min(1e-8)
        lp = pw.log()
        q = torch.softmax((lp + head(f, lp)).flatten(), 0).reshape(nh, nw)
        q0 = pw / pw.sum()
        aux["tr_last"] = (q * (q.clamp_min(1e-12).log() - q0.log())).sum()
        kl = None
        if pr["box"] is not None:
            b = pr["box"]
            bx0, bx1 = (b[0] - x0) / (x1 - x0), (b[2] - x0) / (x1 - x0)
            by0, by1 = (b[1] - y0) / (y1 - y0), (b[3] - y0) / (y1 - y0)
            ew = torch.arange(nw + 1, device=dev, dtype=torch.float32) / nw
            eh = torch.arange(nh + 1, device=dev, dtype=torch.float32) / nh
            ox = (ew[1:].clamp(max=bx1) - ew[:-1].clamp(min=bx0)).clamp_min(0)
            oy = (eh[1:].clamp(max=by1) - eh[:-1].clamp(min=by0)).clamp_min(0)
            ov = oy[:, None] * ox[None, :]
            if float(ov.sum()) > 0:
                t = (1 - args.box_lambda) / (nh * nw) + args.box_lambda * ov / ov.sum()
                kl = (t * (t.log() - q.clamp_min(1e-12).log())).sum()
        if kl_only:
            return None, None, kl
        dx, dy = axis_density(q.sum(0)), axis_density(q.sum(1))
        if args.ldat_sample == "feat":
            z = sample_feat_map(w["lmap"], dx, dy, gh, gw, s)
        else:
            ux = (torch.arange(gw * factor * s, device=dev) + 0.5) / (gw * factor * s)
            uy = (torch.arange(gh * factor * s, device=dev) + 0.5) / (gh * factor * s)
            sy, sx = torch.meshgrid(inv_cdf(dy, uy) * 2 - 1, inv_cdf(dx, ux) * 2 - 1, indexing="ij")
            img = F.grid_sample(w["psrc"][None], torch.stack([sx, sy], -1)[None], mode="bilinear",
                                padding_mode="border", align_corners=False)
            img = aa_down(img, gh * factor, gw * factor)
            z = vit_pv(patchify(img), torch.tensor([[1, gh * factor // ps, gw * factor // ps]], device=dev)).reshape(gh * gw, -1)
        (lx0, ly0, lx1, ly1), (cx0, cy0, cx1, cy1) = w["lpx"], w["px"]   # ldat window -> crop-window coords
        cy = (ly0 + inv_cdf(dy, (torch.arange(gh, device=dev) + 0.5) / gh) * (ly1 - ly0) - cy0) / (cy1 - cy0) * 2 - 1
        cx = (lx0 + inv_cdf(dx, (torch.arange(gw, device=dev) + 0.5) / gw) * (lx1 - lx0) - cx0) / (cx1 - cx0) * 2 - 1
        py, px_ = torch.meshgrid(cy, cx, indexing="ij")
        return z, torch.stack([px_, py], -1).float(), kl

    pool = []                             # image paths for composite backgrounds (filled with the train rows)

    def composite(row, image):
        r = random.Random(f"{row['path']}|{args.seed}")
        Wc = args.composite
        Hc = Wc * 9 // 16
        W, H = image.size
        s = min(1.0, args.comp_max_frac * Wc / W, args.comp_max_frac * Hc / H)
        if s < 1:
            image = image.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BICUBIC)
            W, H = image.size
        canvas = Image.new("RGB", (Wc, Hc), (128, 128, 128))
        nx, ny = 4, 3
        tw, th = Wc // nx, Hc // ny
        for i in range(ny if args.comp_bg != "grey" else 0):
            for j in range(nx):
                try:
                    d = Image.open(r.choice(pool))
                    d.draft("RGB", (tw, th))
                    d = d.convert("RGB")
                    if args.comp_bg == "blur":
                        d = d.resize((max(1, tw // factor), max(1, th // factor)), Image.BILINEAR)
                    canvas.paste(d.resize((tw, th), Image.BILINEAR), (j * tw, i * th))
                except Exception:
                    pass
        ox, oy = r.randint(0, Wc - W), r.randint(0, Hc - H)
        canvas.paste(image, (ox, oy))
        b = row.get("box")
        box = [(ox + b[0] * W) / Wc, (oy + b[1] * H) / Hc, (ox + b[2] * W) / Wc, (oy + b[3] * H) / Hc] if b else None
        return canvas, box

    def read_prefix(lr_img, q, gh_l, gw_l, has_box):
        text = where_prefix(processor, lr_img, q, "train")
        inp = processor(text=[text], images=[lr_img], return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items() if torch.is_tensor(v)}
        inp["pixel_values"] = inp["pixel_values"].to(dtype)
        set_lora(False)                       # the where-head was trained on the stock LM's layer 8
        cap["on"] = bool(attn_layers) and args.cerr_only
        try:
            opts = {"logits_to_keep": 1} if args.intrinsic else {}
            out = backbone.forward(**inp, output_hidden_states=True, return_dict=True, use_cache=False, **opts)
        finally:
            set_lora(True)
            cap["on"] = False
        ids = inp["input_ids"][0]
        is_img = ids == image_id
        hs = out.hidden_states[args.where_layer][0]
        cells = hs[is_img]
        if cells.shape[0] != gh_l * gw_l:
            if args.intrinsic:
                raise ValueError("image tokens do not match the LR grid")
            return None
        logits = model.where_head(cells.reshape(gh_l, gw_l, -1), hs[int(torch.nonzero(is_img)[-1]) + 1:])
        bout = None
        if box_head is not None and has_box:
            bout = box_head(cells.reshape(gh_l, gw_l, -1).float(), hs[int(torch.nonzero(is_img)[-1]) + 1:].float())
        maps = {}
        if args.intrinsic:
            maps = intrinsic_maps(out, ids, is_img, gh_l, gw_l)
            maps["where_head"] = torch.softmax(logits.float().flatten(), 0).reshape(gh_l, gw_l)
            if bout is not None:
                maps["centernet"] = torch.softmax(bout[..., 0].float().flatten(), 0).reshape(gh_l, gw_l)
        return cells, logits, bout, maps

    @torch.no_grad()
    def prepare(row):
        image = row["image"] if row.get("image") is not None else Image.open(row["path"])
        W, H = image.size
        per_win = args.grid * args.grid if args.grid else args.crop_tok // args.n_win
        if args.min_win_ratio and W * H * 0.25 / (factor ** 2) < args.min_win_ratio * per_win:
            skips["small"] += 1
            return None
        image = image.convert("RGB")
        row_box = row.get("box")
        if args.composite and pool and row.get("path"):
            image, row_box = composite(row, image)
            W, H = image.size
        thw = processor.image_processor(images=[image], return_tensors="pt")["image_grid_thw"][0]
        lr_img = image.resize((int(thw[2]) * ps, int(thw[1]) * ps), Image.BICUBIC)
        q = row["q"]
        gh_l, gw_l = int(thw[1]) // ms, int(thw[2]) // ms
        prefix = read_prefix(lr_img, q, gh_l, gw_l, row_box is not None)
        if prefix is None:
            return None
        cells, logits, bout, maps = prefix
        if args.cerr_only:
            if row_box is None:
                return None
            gts = [row_box] if args.composite else (row.get("boxes") or [row_box])
            e = centre_error(gts, logits, bout, gh_l, gw_l,
                             min(args.crop_tok * factor ** 2 / float(W * H), 1.0), size_scale=box_scale)
            if args.intrinsic:
                # The same image and hint are used throughout. No answer or coordinates enter the prompt.
                neutral = read_prefix(lr_img, probe.NEUTRAL, gh_l, gw_l, True)[3]

                def with_relative(raw):
                    rel = {"rel" + k[4:]: probe.relative_map(raw[k], v)
                           for k, v in neutral.items() if k.startswith("attn")}
                    return {**raw, **rel}

                maps = with_relative(maps)
                e["intr"] = {k: map_error(gts, v, gh_l, gw_l) for k, v in maps.items()}
                e["qtype"] = row.get("qtype")
                e["index"] = row["probe_index"]
                pair = probe.select_pair(row["probe_pairs"], gh_l, gw_l)
                if pair is not None:
                    names, boxes = zip(*pair)
                    two = [with_relative(read_prefix(lr_img, f"Where is the {name}?", gh_l, gw_l, True)[3])
                           for name in names]
                    e["pair"] = probe.pair_metrics(*two, boxes)
            return {"cerr": e}
        hd_w, hd_h = dat_mod._where_hd_size(image, thw, 3, 5017600, patch_size=ps, merge_size=ms)
        full = None
        if need_hr and args.hr_source == "full":
            sc = math.sqrt(min(args.hr_full_cap * (factor ** 2), W * H) / float(W * H))
            Wf, Hf = max(factor, int(W * sc) // factor * factor), max(factor, int(H * sc) // factor * factor)
            full = vit_image(image.resize((Wf, Hf), Image.BICUBIC)).permute(2, 0, 1)[None].float()

        noise = np.random.default_rng(zlib.crc32(f"{row.get('path')}|{q}".encode())).standard_normal(3)
        wins = []
        for cy, cx in nms_peaks(logits, args.n_win, args.peak_dist, args.peak_tau):
            box = ((cx + 0.5 - 2) / gw_l, (cy + 0.5 - 2) / gh_l, (cx + 0.5 + 2) / gw_l, (cy + 0.5 + 2) / gh_l)
            win = dat_mod._where_pad_window(box, 2.0, 20, hd_w, hd_h, factor=factor)
            px0, py0, px1, py1, gh, gw = crop_geometry(image, win, per_win, factor=factor)
            if args.tok_ratio > 0:
                n_tok = round(args.tok_ratio * (px1 - px0) * (py1 - py0) / (factor ** 2))
                px0, py0, px1, py1, gh, gw = crop_geometry(image, win, min(max(n_tok, args.tok_min), args.tok_max), factor=factor)
            if args.grid:
                gh = gw = args.grid
            cw, ch = px1 - px0, py1 - py0
            if args.min_win_ratio and cw * ch / (factor ** 2) < args.min_win_ratio * gh * gw:
                skips["small"] += 1
                return None
            crop = image.crop((px0, py0, px1, py1))
            ext = {}
            for c in cfgs:
                if not re.fullmatch(r"z[0-9.]+", c):
                    continue
                s = float(c[1:])
                mx, my, hw_, hh_ = (px0 + px1) / 2, (py0 + py1) / 2, cw * s / 2, ch * s / 2
                hw_, hh_ = min(hw_, W / 2), min(hh_, H / 2)
                zx0, zy0 = min(max(mx - hw_, 0.0), W - 2 * hw_), min(max(my - hh_, 0.0), H - 2 * hh_)
                zx1, zy1 = zx0 + 2 * hw_, zy0 + 2 * hh_
                zc = image.crop((int(zx0), int(zy0), max(int(math.ceil(zx1)), int(zx0) + 1),
                                 max(int(math.ceil(zy1)), int(zy0) + 1)))
                ext[c] = vit_image(zc.resize((gw * factor, gh * factor), Image.BICUBIC)).reshape(gh * gw, -1)
                ux = zx0 + (torch.arange(gw, device=dev) + 0.5) / gw * (zx1 - zx0)
                uy = zy0 + (torch.arange(gh, device=dev) + 0.5) / gh * (zy1 - zy0)
                gy, gx = torch.meshgrid((uy - py0) / ch * 2 - 1, (ux - px0) / cw * 2 - 1, indexing="ij")
                ext[c + "_pts"] = torch.stack([gx, gy], -1).float()
            if "half" in cfgs:
                half = crop.resize((gw * factor // 2, gh * factor // 2), Image.BICUBIC).resize((gw * factor, gh * factor), Image.BICUBIC)
                ext["half"] = vit_image(half).reshape(gh * gw, -1)
            if "dat" in cfgs:
                ext["dat"], ext["dat_pts"] = dat_window(image, win, box, logits, (px0, py0, px1, py1), gh, gw)
            for c in cfgs:
                m = DAT_VARIANT.fullmatch(c)
                if not m:
                    continue
                if m[1] == "ob" and row_box is None:
                    return None
                ext[c], ext[c + "_pts"] = dat_window(image, win, box, logits, (px0, py0, px1, py1), gh, gw,
                                                     ratio=float(m[2]), alpha=float(m[3]) if m[3] else None,
                                                     gt=row_box if m[1] == "ob" else None)
            for c in cfgs:
                m, g = ORACLE_RECT.fullmatch(c), GLOBAL_WARP.fullmatch(c)
                if (m or (g and g[1] == "w")) and row_box is None:
                    return None
                if m:
                    bw, bh = row_box[2] - row_box[0], row_box[3] - row_box[1]
                    mx, my = ((cx + 0.5) / gw_l, (cy + 0.5) / gh_l) if m[3] else \
                        ((row_box[0] + row_box[2]) / 2, (row_box[1] + row_box[3]) / 2)
                    if m[4]:
                        mx, my = mx + float(m[4]) * noise[0] / gw_l, my + float(m[4]) * noise[1] / gh_l
                    if m[5]:
                        bw, bh = (v * math.exp(float(m[5]) * noise[2]) for v in (bw, bh))
                    ext[c], ext[c + "_pts"] = rect_window(image, (mx - bw / 2, my - bh / 2, mx + bw / 2, my + bh / 2),
                                                          float(m[1]), not m[2], (px0, py0, px1, py1), gh, gw)
                elif g:
                    ext[c], ext[c + "_pts"] = global_warp(image, logits, row_box if g[1] == "w" else None,
                                                          float(g[2]), (px0, py0, px1, py1), gh, gw)
            if "pwarp" in cfgs or "ldat" in cfgs:
                lpx, lcrop = (px0, py0, px1, py1), crop
                if "ldat" in cfgs and args.ldat_win == "dat":
                    lw = win
                    if args.dat_k > 0:
                        lw = dat_mod._wdat_adaptive_window(dat_mod._wdat_softmax(logits.float().tolist()),
                                                           box, win, args.dat_k)[0]
                    if win_head is not None:
                        with torch.enable_grad():       # prepare() is no_grad; the scale head still needs a graph
                            sg = win_head(logits.detach())
                            sx0, sy0, sx1, sy1 = scale_window(box, lw, sg / sg.detach() * float(sg))
                            if row_box is not None:
                                bx = [torch.as_tensor(float(v), dtype=sx0.dtype, device=sx0.device) for v in row_box]
                                aux["win_h"] = ((sx0 - bx[0]).abs() + (sx1 - bx[2]).abs()
                                                + (sy0 - bx[1]).abs() + (sy1 - bx[3]).abs())
                        lw = (float(sx0), float(sy0), float(sx1), float(sy1))
                        aux["sigma"] = float(sg.detach())
                    lx0, ly0 = int(lw[0] * W), int(lw[1] * H)
                    lpx = (lx0, ly0, min(max(int(math.ceil(lw[2] * W)), lx0 + 1), W),
                           min(max(int(math.ceil(lw[3] * H)), ly0 + 1), H))
                    lcrop = image.crop(lpx)
                    ext["lfeat"] = vit_image(lcrop.resize((gw * factor, gh * factor), Image.BICUBIC)).reshape(gh * gw, -1)
                lcw, lch = lcrop.size
                if "ldat" in cfgs and args.ldat_in == "native":
                    sc = math.sqrt(min(args.hr_cap * (factor ** 2), lcw * lch) / float(lcw * lch))
                    nW, nH = max(factor, int(lcw * sc) // factor * factor), max(factor, int(lch * sc) // factor * factor)
                    ext["lmap"] = vit_image(lcrop.resize((nW, nH), Image.BICUBIC)).permute(2, 0, 1)[None].float()
                if "pwarp" in cfgs or args.ldat_sample == "pixel":
                    sw, sh = min(lcw, round(args.src_scale * gw * factor)), min(lch, round(args.src_scale * gh * factor))
                    ext["psrc"] = torch.from_numpy(np.asarray(lcrop.resize((sw, sh), Image.BICUBIC), dtype=np.float32)
                                                   / 255.0).permute(2, 0, 1).to(dev)
                ext["lpx"], ext["lnbox"] = lpx, (lpx[0] / W, lpx[1] / H, lpx[2] / W, lpx[3] / H)
            if not need_hr:
                hr = src = sbox = None
            elif full is not None:
                Hg, Wg = full.shape[-2:]
                ty0, tx0 = min(int(py0 / H * Hg), Hg - 1), min(int(px0 / W * Wg), Wg - 1)
                ty1, tx1 = max(ty0 + 1, math.ceil(py1 / H * Hg)), max(tx0 + 1, math.ceil(px1 / W * Wg))
                hr, src, sbox = full[..., ty0:ty1, tx0:tx1], full, (px0 / W, py0 / H, px1 / W, py1 / H)
            else:
                sc = math.sqrt(min(args.hr_cap * (factor ** 2), cw * ch) / float(cw * ch))
                hw_, hh_ = max(factor, int(cw * sc) // factor * factor), max(factor, int(ch * sc) // factor * factor)
                hr = vit_image(crop.resize((hw_, hh_), Image.BICUBIC)).permute(2, 0, 1)[None].float()
                src, sbox = hr, (0.0, 0.0, 1.0, 1.0)
            lo = vit_image(crop.resize((gw * factor, gh * factor), Image.BICUBIC)).reshape(gh * gw, -1)
            ext.setdefault("lfeat", lo)
            wins.append(dict(px=(px0, py0, px1, py1), nbox=(px0 / W, py0 / H, px1 / W, py1 / H), gh=gh, gw=gw,
                             hr=hr, src=src, sbox=sbox, crop=lo, **ext))

        dummies = [Image.new("RGB", (w["gw"] * factor, w["gh"] * factor)) for w in wins]
        qd = {"type": "text", "text": q}
        content = [{"type": "image", "image": lr_img}, qd, {"type": "text", "text": dat_mod.WHERE_HINT}] + \
            [{"type": "image", "image": d} for d in dummies] + [dict(qd)]
        msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": content}]
        text = hr_processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = hr_processor(text=[text], images=[lr_img] + dummies, return_tensors="pt")
        thw2 = enc["image_grid_thw"].to(dev)
        for k, w in enumerate(wins):
            if tuple(thw2[1 + k].tolist()) != (1, ms * w["gh"], ms * w["gw"]):
                return None
        a_ids = tok.encode(row["a"], add_special_tokens=False)[: args.max_ans_tok] + \
            tok.encode("<|im_end|>", add_special_tokens=False) if row["a"] else []
        P = int(enc["input_ids"].shape[1])
        ids = torch.cat([enc["input_ids"][0], torch.tensor(a_ids, dtype=torch.long)]).to(dev)[None]
        mm = torch.zeros_like(ids)
        mm[ids == image_id] = 1
        pos3d, rope_deltas = backbone.rope_index(ids, mm, thw2)
        n_lr = int(torch.prod(thw2[0]))
        lr_emb = vit_pv(enc["pixel_values"][:n_lr].to(dev), thw2[:1])
        img_pos = torch.nonzero(ids[0] == image_id).flatten()
        if img_pos.numel() != lr_emb.shape[0] + sum(w["gh"] * w["gw"] for w in wins):
            return None
        blocks = dat_mod._where_token_runs(ids[0], image_id)[1:]
        if len(blocks) != len(wins) or any(b - a != w["gh"] * w["gw"] for (a, b), w in zip(blocks, wins)):
            return None
        extra = {}
        if row_box is not None:
            gts = [row_box] if args.composite else (row.get("boxes") or [row_box])
            extra["cerr"] = centre_error(gts, logits, bout, gh_l, gw_l,
                                         min(args.crop_tok * factor ** 2 / float(W * H), 1.0), size_scale=box_scale)
        if "ldat" in cfgs:
            extra.update(lr_map=cells.reshape(gh_l, gw_l, -1).permute(2, 0, 1)[None].float(),
                         head_p=torch.softmax(logits.float().flatten(), 0).reshape(logits.shape))
        return dict(wins=wins, ids=ids, mm=mm, pos3d=pos3d, rope_deltas=rope_deltas, P=P, blocks=blocks,
                    emb=embed(ids), lr_emb=lr_emb, img_pos=img_pos, W=W, H=H, box=row_box, **extra)

    def run_lm(pr, feats, pts, prompt_only=False):
        e = pr["emb"].clone()
        e[0, pr["img_pos"]] = torch.cat([pr["lr_emb"]] + list(feats), 0).to(e.dtype)
        n = pr["P"] if prompt_only else e.shape[1]
        pos = global_positions(pr["pos3d"], pr["blocks"], pr["wins"], pts) if args.pe == "global" else pr["pos3d"]
        model.model.rope_deltas = pr["rope_deltas"]
        o = backbone.forward(inputs_embeds=e[:, :n], position_ids=pos[..., :n], mm_token_type_ids=pr["mm"][:, :n],
                  use_cache=False, return_dict=True, logits_to_keep=1 if prompt_only else 0)
        return o.logits

    def answer_loss(pr, feats, pts):
        lg = run_lm(pr, feats, pts)[0, pr["P"] - 1:-1].float()
        return F.cross_entropy(lg, pr["ids"][0, pr["P"]:])

    aux = {"kl": None, "tr": 0.0, "tr_last": 0.0, "win_h": None, "sigma": 0.0}   # ldat's box KL / trust-region KL / window hinge

    def feats_for(pr, cfg):
        """-> (list of (gh*gw, C) token blocks, list of window-local points, mean |off|).
        crop / fpool sit on the reference grid."""
        if cfg in ("crop", "fpool"):
            pts = [ref_grid(w["gh"], w["gw"], dev) for w in pr["wins"]]
            if cfg == "crop":
                return [w["crop"] for w in pr["wins"]], pts, 0.0
            return [F.adaptive_avg_pool2d(w["hr"], (w["gh"], w["gw"]))[0].flatten(1).t() for w in pr["wins"]], pts, 0.0
        if cfg == "dat":
            return [w["dat"] for w in pr["wins"]], [w["dat_pts"] for w in pr["wins"]], 0.0
        if cfg == "half":
            return [w["half"] for w in pr["wins"]], [ref_grid(w["gh"], w["gw"], dev) for w in pr["wins"]], 0.0
        if re.fullmatch(r"z[0-9.]+", cfg) or DAT_VARIANT.fullmatch(cfg) or ORACLE_RECT.fullmatch(cfg) \
                or GLOBAL_WARP.fullmatch(cfg):
            return [w[cfg] for w in pr["wins"]], [w[cfg + "_pts"] for w in pr["wins"]], 0.0
        zs, ps_, mo = [], [], 0.0
        if cfg == "ldat":
            aux["kl"] = None
            aux["tr"] = 0.0
            for w in pr["wins"]:
                z, P, kl = ldat_tokens(pr, w)
                zs.append(z)
                ps_.append(P)
                aux["tr"] = aux["tr"] + aux["tr_last"] / len(pr["wins"])
                if kl is not None:
                    aux["kl"] = kl / len(pr["wins"]) if aux["kl"] is None else aux["kl"] + kl / len(pr["wins"])
            return zs, ps_, float(aux["kl"]) if aux["kl"] is not None else 0.0
        for w in pr["wins"]:
            if cfg == "pwarp":
                z, P, m = pwarp_tokens(w)
                zs.append(z)
                ps_.append(P)
                mo += m / len(pr["wins"])
                continue
            if cfg == "net":
                off = head(w["hr"], w["gh"], w["gw"])
            else:
                off = torch.zeros(1, 2, w["gh"], w["gw"], device=dev)
            z, P = sample_tokens(w["src"], off, w["sbox"])
            zs.append(z)
            ps_.append(P)
            mo += float(off.detach().abs().mean()) / len(pr["wins"])
        return zs, ps_, mo

    def point_box(pr, pts):
        """(hinge, centre L2) over the sample points, in crop-window-widths, differentiable.
        hinge: 0 inside the GT box, L1 distance outside it; centre L2: squared distance of every point
        to the box centre. (None, None) without a box."""
        if pr["box"] is None or pts is None:
            return None, None
        b, W, H = pr["box"], pr["W"], pr["H"]
        hs, cs, tot = [], [], 0.0
        for w, P in zip(pr["wins"], pts):
            px0, py0, px1, py1 = w["px"]
            cw, ch = px1 - px0, py1 - py0
            u = px0 + (P[..., 0] + 1) / 2 * cw
            v = py0 + (P[..., 1] + 1) / 2 * ch
            hs.append((F.relu(b[0] * W - u) + F.relu(u - b[2] * W)) / cw
                      + (F.relu(b[1] * H - v) + F.relu(v - b[3] * H)) / ch)
            cs.append(((u - (b[0] + b[2]) / 2 * W) / cw) ** 2 + ((v - (b[1] + b[3]) / 2 * H) / ch) ** 2)
            tot += P[..., 0].numel()
        return torch.cat([h.flatten() for h in hs]).sum() / tot, torch.cat([c.flatten() for c in cs]).sum() / tot

    def points_norm(w, P, W, H):
        """Sample points -> normalised image coordinates [[x, y] ...] (the warp's real output)."""
        px0, py0, px1, py1 = w["px"]
        u = px0 + (P[..., 0] + 1) / 2 * (px1 - px0)
        v = py0 + (P[..., 1] + 1) / 2 * (py1 - py0)
        return [[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in zip(u.flatten(), v.flatten())]

    def inbox(pr, pts):
        if pr["box"] is None or pts is None:
            return 0.0
        b, W, H = pr["box"], pr["W"], pr["H"]
        hit = tot = 0.0
        for w, P in zip(pr["wins"], pts):
            px0, py0, px1, py1 = w["px"]
            u = px0 + (P[..., 0] + 1) / 2 * (px1 - px0)
            v = py0 + (P[..., 1] + 1) / 2 * (py1 - py0)
            m = (u >= b[0] * W) & (u <= b[2] * W) & (v >= b[1] * H) & (v <= b[3] * H)
            hit += float(m.float().sum())
            tot += m.numel()
        return hit / max(tot, 1.0)

    def save_ckpt(path):
        extra = {"win_head": win_head.state_dict()} if win_head is not None else {}
        save_head(path, head.state_dict(), metadata=dict(
            kind="ldat", model_family=backbone.family, hidden_size=C, factor=factor,
            where_layer=args.where_layer, ldat_in=args.ldat_in, ldat_win=args.ldat_win,
            ldat_sample=args.ldat_sample,
            pe=args.pe, ldat_d=args.ldat_d, dat_alpha=args.dat_alpha, dat_ratio=args.dat_ratio,
            dat_k=args.dat_k, src_scale=args.src_scale, supersample=args.supersample,
            hr_cap=args.hr_cap, lr_tok=args.lr_tok, crop_tok=args.crop_tok,
            n_win=args.n_win, grid=args.grid),
            train_cfg=args.train_cfg,
            lora={n: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for n, m in loras.items()}, **extra)

    def load_ckpt(path):
        sd = torch.load(path, map_location="cpu")
        if "head" not in sd:
            head.load_state_dict(sd)
            return
        head.load_state_dict(sd["head"])
        if sd.get("win_head") and win_head is not None:
            try:
                win_head.load_state_dict(sd["win_head"])
            except RuntimeError:
                print("[oft] checkpoint's window head is the old 2-number one, training it from scratch",
                      flush=True)
        if sd.get("lora"):
            if set(sd["lora"]) != set(loras):
                raise SystemExit(f"--load has LoRA on {len(sd['lora'])} modules, this run {len(loras)}: pass --lora_r")
            for n, (A, B) in sd["lora"].items():
                loras[n].lora_A.data.copy_(A)
                loras[n].lora_B.data.copy_(B)
        print(f"[oft] loaded head + LoRA ({len(sd.get('lora') or {})} modules), trained on {sd.get('train_cfg')}",
              flush=True)

    # ───────────────────────── accuracy mode ─────────────────────────
    if args.eval_dataset:
        from probe_whd_qwen35 import load_samples
        if args.load:
            load_ckpt(os.path.expanduser(args.load))
        head.eval()
        if win_head is not None:
            win_head.eval()
        samples = load_samples(argparse.Namespace(dataset=args.eval_dataset, vstar_root=args.vstar_root,
                                                  hrbench_parquet=args.hrbench_parquet, image_folder=None,
                                                  max_samples=args.max_samples))
        mine = [(i, s) for i, s in enumerate(samples) if i % args.shards == args.shard]
        if not args.load:
            cfgs = [c for c in cfgs if c != learned]
        out = {c: [] for c in cfgs}
        print(f"[oft-eval] {args.eval_dataset} shard {args.shard}/{args.shards}: {len(mine)} samples, configs {cfgs}",
              flush=True)
        for gi, s in mine:
            pr = prepare({"image": s["image"], "q": s["prompt"], "a": "", "box": None})
            if pr is None:
                print(f"[oft-eval] {gi}: skipped", flush=True)
                continue
            letters = re.findall(r"^([A-Z])\. ", s["prompt"], re.M) or list("ABCD")
            lid = torch.tensor([tok.encode(L, add_special_tokens=False)[0] for L in letters], device=dev)
            line = []
            with torch.no_grad():
                for c in cfgs:
                    feats, pts, mo = feats_for(pr, c)
                    lg = run_lm(pr, feats, pts, prompt_only=True)[0, -1].float()
                    pred = letters[int(lg[lid].argmax())]
                    ok = pred == s["gt"]
                    rec = {"i": gi, "pred": pred, "gt": s["gt"], "ok": bool(ok), "cat": s["category"],
                           "prompt": s["prompt"], "window": [list(w["px"]) for w in pr["wins"]],
                           "n_tokens": int(pr["P"]), "stats": {"off": mo}}
                    if args.dump_pts and pts is not None:
                        rec["pts"] = [points_norm(w, P, pr["W"], pr["H"]) for w, P in zip(pr["wins"], pts)]
                    out[c].append(rec)
                    line.append(f"{c}={pred}{'+' if ok else '-'}")
            print(f"[oft-eval] {gi} gt={s['gt']} " + " ".join(line), flush=True)
        if args.out:
            os.makedirs(os.path.dirname(os.path.expanduser(args.out)) or ".", exist_ok=True)
            json.dump(out, open(os.path.expanduser(args.out), "w"))
        for c in cfgs:
            print(f"[oft-eval] {c}: {sum(r['ok'] for r in out[c])}/{len(out[c])}", flush=True)
        return

    # ───────────────────────── training ─────────────────────────
    rows = load_rows(args.train_json, args.image_root, args.max_train + args.held_from_train, args.seed)
    train, held = (rows[:-args.held_from_train], rows[-args.held_from_train:]) if args.held_from_train else (rows, [])
    if not train:
        raise ValueError("No training rows remain after --held_from_train")
    if opt is None and args.steps > 0:
        raise SystemExit("nothing to train: --train_cfg fzero / crop / dat needs --lora_r > 0 (or --steps 0)")
    if args.intrinsic_pairs and args.held_eval_n > 0:
        # Exercise the pair path even in a short smoke run. Full runs keep the original split/order.
        candidates = probe.pair_indices(held)
        preferred = set(list(candidates)[:args.held_eval_n // 2])
        held = [held[i] for i in sorted(preferred)] + [r for i, r in enumerate(held) if i not in preferred]
    if args.held_eval_n > 0:
        held = held[:args.held_eval_n]
    if args.intrinsic:
        pairs = probe.pair_indices(held) if args.intrinsic_pairs else {}
        if args.intrinsic_pairs and not pairs:
            raise ValueError("No named SA-1B pairs. Check relpos/pick phrase and bboxes in the eval JSON.")
        for i, row in enumerate(held):
            row.update(probe_index=i, probe_pairs=pairs.get(i, ()))
        say(f"[oft] intrinsic neutral={probe.NEUTRAL!r} pair candidates={len(pairs)}")
    pool.extend(r["path"] for r in train)
    say(f"[oft] train {len(train)}  held-out {len(held)}" + (f"  composite {args.composite}px" if args.composite else ""))
    mine_held = held[rank::world]
    cache = {}                          # zero-shot losses; only valid while the LM is frozen

    key = args.train_cfg
    others = [c for c in cfgs if c != key]
    qtypes = sorted({r.get("qtype") or "-" for r in held})

    def evaluate(step):
        head.eval()
        if win_head is not None:
            win_head.eval()
        # n, loss per cfg, (key better, key worse) vs each other cfg, inbox(key), |off|(key)
        acc = torch.zeros(1 + len(cfgs) + 2 * len(others) + 2, device=dev)
        ibs = torch.zeros(len(cfgs), device=dev)                 # inbox per cfg
        qacc = torch.zeros(len(qtypes), 1 + 2 * len(cfgs), device=dev)   # per question type: n, loss, inbox per cfg
        cerrs = []
        for hi, row in enumerate(mine_held):
            try:
                pr = prepare(row)
            except Exception as exc:
                raise RuntimeError(f"Failed to prepare held-out image {row.get('path')}") from exc
            if pr is None:
                continue
            if "cerr" in pr:
                cerrs.append(pr["cerr"])
            if args.intrinsic and (hi == 0 or (hi + 1) % 25 == 0 or hi + 1 == len(mine_held)):
                say(f"[oft] intrinsic progress rank0 {hi+1}/{len(mine_held)}")
            if args.cerr_only:
                continue
            L, IB, mo = {}, {}, 0.0
            with torch.no_grad():
                for c in cfgs:
                    if (hi, c) in cache:
                        L[c], IB[c] = cache[(hi, c)]
                        continue
                    f, P, m = feats_for(pr, c)
                    L[c], IB[c] = float(answer_loss(pr, f, P)), inbox(pr, P)
                    if c == key:
                        mo = m
                    if not loras and c != learned:
                        cache[(hi, c)] = (L[c], IB[c])
            v = [1.0] + [L[c] for c in cfgs]
            for c in others:
                v += [float(L[key] < L[c] - 1e-4), float(L[key] > L[c] + 1e-4)]
            acc += torch.tensor(v + [IB[key], mo], device=dev)
            ibs += torch.tensor([IB[c] for c in cfgs], device=dev)
            qacc[qtypes.index(row.get("qtype") or "-")] += torch.tensor(
                [1.0] + [L[c] for c in cfgs] + [IB[c] for c in cfgs], device=dev)
        if ddp:
            dist.all_reduce(acc)
            dist.all_reduce(ibs)
            dist.all_reduce(qacc)
            parts = [None] * world
            dist.all_gather_object(parts, cerrs)
            cerrs = [e for p in parts for e in p]
        if args.intrinsic:
            cerrs.sort(key=lambda e: e["index"])
            if not cerrs or [e["index"] for e in cerrs] != list(range(len(held))):
                raise ValueError("Incomplete intrinsic probe after gathering ranks")
            valid = sum(bool(e.get("pair")) for e in cerrs)
            say(f"[oft] intrinsic valid pairs={valid}/{len(pairs)} (shared LR cells excluded)")
            if args.intrinsic_pairs and not valid:
                raise ValueError("No spatially distinguishable SA-1B pairs")
            if rank == 0 and args.out:
                records = [{k: e[k] for k in ("index", "qtype", "n", "intr", "pair") if k in e} for e in cerrs]
                report = dict(layers=attn_layers, neutral=probe.NEUTRAL, rows=records,
                              seed=args.seed, lr_tok=args.lr_tok, where_layer=args.where_layer,
                              pair_candidates=len(pairs), held=len(held))
                with open(args.out + ".tmp", "w") as f:
                    json.dump(report, f, allow_nan=False)
                os.replace(args.out + ".tmp", args.out)
        if cerrs:
            d = np.array([e["w_dist"] for e in cerrs])
            say(f"[oft] where-head top cell vs GT: in box {np.mean([e['w_in'] for e in cerrs]):.3f}  centre distance "
                f"(LR cells) p25 {np.percentile(d, 25):.2f}  median {np.median(d):.2f}  p75 {np.percentile(d, 75):.2f}  "
                f"mean {d.mean():.2f}")
            for line in centre_error_lines(cerrs):
                say(f"[oft] centre error {line}")
            for line in recall_lines(cerrs):
                say(f"[oft] recall {line}")
            for line in margin_lines(cerrs):
                say(f"[oft] margin {line}")
            for line in intrinsic_lines(cerrs):
                say(f"[oft] intrinsic {line}")
        if args.cerr_only:
            return 0.0
        n = max(float(acc[0]), 1.0)
        say("[oft] inbox per cfg: " + "  ".join(f"{c} {float(ibs[i]) / n:.3f}" for i, c in enumerate(cfgs)))
        if len(qtypes) > 1:
            for qi, qt in enumerate(qtypes):
                nq = max(float(qacc[qi, 0]), 1.0)
                say(f"[oft] qtype {qt} n={int(qacc[qi, 0])}: " + "  ".join(
                    f"{c} {float(qacc[qi, 1 + i]) / nq:.4f} (in {float(qacc[qi, 1 + len(cfgs) + i]) / nq:.2f})"
                    for i, c in enumerate(cfgs)))
        msg = "  ".join(f"{c} {acc[1 + i] / n:.4f}" for i, c in enumerate(cfgs))
        cmp = "  ".join(f"{key} vs {c} {int(acc[1 + len(cfgs) + 2 * j])}/{int(acc[2 + len(cfgs) + 2 * j])} "
                        f"p={sign_p(int(acc[1 + len(cfgs) + 2 * j]), int(acc[2 + len(cfgs) + 2 * j])):.3f}"
                        for j, c in enumerate(others))
        last = "box KL" if key == "ldat" else "|off| (cells)"
        say(f"[oft] EVAL step {step}: n={int(acc[0])}  loss {msg}  |  {cmp}  inbox {key} {acc[-2] / n:.3f}  "
            f"{last} {acc[-1] / n:.3f}")
        head.train()
        if win_head is not None:
            win_head.train()
        return float(acc[1 + cfgs.index(key)] / n) if key in cfgs else 0.0

    if args.load:
        load_ckpt(os.path.expanduser(args.load))
    best = evaluate(0)
    if rank == 0 and args.save and args.save_best:
        save_ckpt(os.path.expanduser(args.save))
    rng = random.Random(args.seed + 17 * rank)
    t0 = time.time()
    run = torch.zeros(12, device=dev)     # n, loss, ref loss, box KL sum, n with a box, trust-region KL sum,
                                          # hinge sum, centre-L2 sum, n with a point-box loss,
                                          # window-hinge sum, n with a window hinge, scale sum
    head_gn = 0.0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        n_ok = 0
        sc = torch.zeros(2, device=dev)                  # scale sum, count, this step only
        for _ in range(args.accum):
            pr = None
            for _try in range(40):
                row = train[rng.randrange(len(train))]
                try:
                    pr = prepare(row)
                except (FileNotFoundError, OSError) as exc:
                    skips["other"] += 1
                    say(f"[oft] unreadable image {row.get('path')}: {exc}")
                    pr = None
                if pr is not None:
                    break
            if pr is None:
                continue
            if (args.train_cfg == "ldat" and args.ans_w == 0
                    and not (args.tr_w or args.hinge_w or args.ctr_w or args.win_w)):
                kls = [k for k in (ldat_tokens(pr, w, kl_only=True)[2] for w in pr["wins"]) if k is not None]
                kl = torch.stack(kls).mean() if kls else None
                if kl is not None:
                    (args.box_w * kl / args.accum).backward()
                run[3] += float(kl) if kl is not None else 0.0
                run[4] += float(kl is not None)
                run[0] += 1.0
                n_ok += 1
                continue
            fz, pz, _ = feats_for(pr, args.train_cfg)
            kl = aux["kl"] if args.train_cfg == "ldat" else None
            tr = aux["tr"] if args.train_cfg == "ldat" else 0.0
            run[5] += float(tr)
            hinge, ctr = point_box(pr, pz) if args.train_cfg == "ldat" and (args.hinge_w or args.ctr_w) else (None, None)
            wh = aux["win_h"] if args.train_cfg == "ldat" else None
            pt = ((args.hinge_w * hinge if hinge is not None else 0.0)
                  + (args.ctr_w * ctr if ctr is not None else 0.0)
                  + (args.win_w * wh if wh is not None else 0.0))
            if args.ans_w > 0:
                loss = answer_loss(pr, fz, pz)
                total = args.ans_w * loss + (args.box_w * kl if kl is not None else 0.0) + args.tr_w * tr + pt
            else:
                with torch.no_grad():
                    loss = answer_loss(pr, [z.detach() for z in fz], pz)
                total = (args.box_w * kl if kl is not None else 0.0) + args.tr_w * tr + pt
            if torch.is_tensor(total) and total.requires_grad:
                (total / args.accum).backward()
            run[3] += float(kl) if kl is not None else 0.0
            run[4] += float(kl is not None)
            if hinge is not None:
                run[6] += float(hinge.detach())
                run[7] += float(ctr.detach())
                run[8] += 1.0
            if wh is not None:
                run[9] += float(wh.detach())
                run[10] += 1.0
                run[11] += aux["sigma"]
                sc[0] += aux["sigma"]
                sc[1] += 1.0
            with torch.no_grad():
                if loras:                                  # reference: the same input on the stock LM
                    set_lora(False)
                    l0 = answer_loss(pr, *feats_for(pr, args.train_cfg)[:2])
                    set_lora(True)
                else:
                    l0 = answer_loss(pr, *feats_for(pr, "fzero" if need_hr else "crop")[:2])
            run[:3] += torch.tensor([1.0, float(loss), float(l0)], device=dev)
            n_ok += 1
        cnt = torch.tensor([float(n_ok)], device=dev)
        if ddp:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            dist.all_reduce(cnt)
        if float(cnt) > 0:
            for p in trainable:
                if p.grad is not None:
                    p.grad /= max(float(cnt) / args.accum, 1.0)
            hg = [p.grad for p in head.parameters() if p.grad is not None]
            head_gn = float(torch.norm(torch.stack([g.norm() for g in hg]))) if hg else 0.0
            win_params = list(win_head.parameters()) if win_head is not None else []
            win_ids = {id(p) for p in win_params}
            torch.nn.utils.clip_grad_norm_([p for p in trainable if id(p) not in win_ids], 1.0)
            if win_params:
                torch.nn.utils.clip_grad_norm_(win_params, 1.0)
            opt.step()
        if win_head is not None:
            if ddp:
                dist.all_reduce(sc)
            if float(sc[1]) > 0:
                say(f"[oft] step {step}: scale {float(sc[0]) / float(sc[1]):.6f}")
        if step % 10 == 0:
            r = run.clone()
            if ddp:
                dist.all_reduce(r)
            n = max(float(r[0]), 1.0)
            ref = "stock LM" if loras else ("fzero" if need_hr else "crop")
            say(f"[oft] step {step}: train loss {args.train_cfg} {r[1] / n:.4f} {ref} {r[2] / n:.4f} "
                f"(delta {(r[1] - r[2]) / n:+.4f})" + (f"  box KL {r[3] / max(float(r[4]), 1.0):.4f}" if r[4] > 0 else "") +
                (f"  TR KL {r[5] / n:.4f}" if args.train_cfg == "ldat" else "") +
                (f"  hinge {r[6] / max(float(r[8]), 1.0):.4f}  ctrL2 {r[7] / max(float(r[8]), 1.0):.4f}" if r[8] > 0 else "") +
                (f"  winH {r[9] / max(float(r[10]), 1.0):.4f}  scale {r[11] / max(float(r[10]), 1.0):.3f}" if r[10] > 0 else "") +
                f"  head grad {head_gn:.2e}  {(time.time() - t0) / step:.2f} s/step  "
                f"skipped small-window {skips['small']} (rank 0)")
            run.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            hl = evaluate(step)
            improved = hl < best
            best = min(best, hl)
            if rank == 0 and args.save and (improved or not args.save_best):
                save_ckpt(os.path.expanduser(args.save))
                if args.save_best:
                    say(f"[oft] saved best (held-out {key} {hl:.4f}) at step {step}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
