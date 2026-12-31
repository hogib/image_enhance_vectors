"""Temporal stability of enhanced video: the flow warping error of Lai et al. (ECCV 2018, eqs. 5-6).

    E(V_t, V_t+1) = sum_i M_i ||V_t(i) - warp(V_t+1)(i)||^2 / sum_i M_i,   E(V) = mean over consecutive pairs

V is RGB in [0, 1]; warp(V_t+1) is frame t+1 resampled at the positions the forward flow t -> t+1 gives, and M marks
pixels that are not occluded. Flow and mask come from the *raw* frames, once, and every method is scored with the
same ones, so an enhancer cannot change the correspondences it is judged by. The mask drops pixels whose forward and
backward flows disagree (|f + b|^2 > 0.01 (|f|^2 + |b|^2) + 0.5, b sampled at x + f) or whose flow leaves the frame.

The raw video already has a warping error (sensor noise, compression, flow errors), and any enhancer that raises
contrast amplifies that residual too, so a method's error is reported beside raw's, and the comparison that isolates
flicker is between two methods that differ only in their temporal behaviour (eeye against eeye-still).

Vendored unchanged, apart from this paragraph, from uie_bench `src/uie_bench/quality.py` at 9967cf1 (MIT, same
author; sha256 e3ea6c42...4d3e of the original file). The reference to Lai et al. is uie_bench's.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Correspondence:
    """Flow t -> t+1 for one pair of raw frames, as remap maps, and its non-occlusion mask."""
    map_x: np.ndarray
    map_y: np.ndarray
    mask: np.ndarray  # bool


def _flow(dis: cv2.DISOpticalFlow, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return dis.calc(a, b, None)


def correspondences(raw: Sequence[np.ndarray]) -> list[Correspondence]:
    """For each consecutive pair of raw BGR frames, the flow t -> t+1 and where it can be trusted."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in raw]
    h, w = grey[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = []
    for a, b in zip(grey, grey[1:]):
        fwd = _flow(dis, a, b)
        bwd = _flow(dis, b, a)
        mx, my = gx + fwd[..., 0], gy + fwd[..., 1]
        bwd_at = cv2.remap(bwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        diff = ((fwd + bwd_at) ** 2).sum(axis=2)
        mag = (fwd ** 2).sum(axis=2) + (bwd_at ** 2).sum(axis=2)
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        out.append(Correspondence(mx, my, inside & (diff <= 0.01 * mag + 0.5)))
    return out


def pair_errors(frames: Sequence[np.ndarray], corr: Sequence[Correspondence]) -> np.ndarray:
    """E(V_t, V_t+1) for each consecutive pair of BGR uint8 frames, with the raw video's correspondences."""
    if len(frames) != len(corr) + 1:
        raise ValueError(f"{len(frames)} frames but {len(corr)} correspondences")
    errs = np.empty(len(corr))
    for t, c in enumerate(corr):
        cur = frames[t].astype(np.float32) / 255.0
        nxt = cv2.remap(frames[t + 1], c.map_x, c.map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255.0
        n = int(c.mask.sum())
        errs[t] = float((((cur - nxt) ** 2).sum(axis=2))[c.mask].sum() / n) if n else np.nan
    return errs


def mask_fraction(corr: Sequence[Correspondence]) -> float:
    """Mean share of pixels the score is computed over."""
    return float(np.mean([c.mask.mean() for c in corr]))
