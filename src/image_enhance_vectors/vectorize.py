"""Step 4 of the pipeline: a low-resolution edge map as chains of control points in full-resolution coordinates.

trace_chains: thin the map, cut it at junctions, and walk every remaining piece in order (a path or a loop).
control_points: a traced chain scaled to full resolution, smoothed (a 1/s chain is a staircase in steps of s px),
and resampled every k px, with unit normals. Coordinates as everywhere: pixel (i, j) is centred at (j + 0.5, i + 0.5),
and low-res pixel j covers full-res [j s, (j + 1) s).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import thin

_NEIGHBOURS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))  # 4-neighbours first


def trace_chains(edges: np.ndarray, min_pixels: int = 3) -> list[np.ndarray]:
    """Ordered chains of pixel centres (x, y), one per piece of the thinned map between junctions."""
    m = thin(edges)
    count = cv2.filter2D(m.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    m = m & ~(m & (count - 1 >= 3))  # drop junction pixels: what is left are paths and loops
    n_labels, labels = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    ij = np.argwhere(m)
    lab = labels[ij[:, 0], ij[:, 1]]
    order = np.argsort(lab, kind="stable")
    ij, lab = ij[order], lab[order]
    starts = np.searchsorted(lab, np.arange(1, n_labels + 1))
    chains = []
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < min_pixels:
            continue
        pix = {(int(i), int(j)) for i, j in ij[a:b]}

        def degree(p):
            return sum((p[0] + di, p[1] + dj) in pix for di, dj in _NEIGHBOURS)

        start = min(pix, key=lambda p: (degree(p) > 1, p))  # an end if there is one, else any pixel of a loop
        path, seen, cur = [start], {start}, start
        while True:
            nxt = next(((cur[0] + di, cur[1] + dj) for di, dj in _NEIGHBOURS
                        if (cur[0] + di, cur[1] + dj) in pix and (cur[0] + di, cur[1] + dj) not in seen), None)
            if nxt is None:
                break
            path.append(nxt)
            seen.add(nxt)
            cur = nxt
        if len(path) >= min_pixels:
            p = np.array(path, np.float64)
            chains.append(np.column_stack([p[:, 1] + 0.5, p[:, 0] + 0.5]))
    return chains


@dataclass
class Chains:
    """Control points of all chains, concatenated; chain c owns points offsets[c]:offsets[c + 1]."""
    xy: np.ndarray       # (N, 2) full-res
    normal: np.ndarray   # (N, 2) unit
    offsets: np.ndarray  # (C + 1,)

    def __len__(self) -> int:
        return len(self.offsets) - 1


def control_points(chains: list[np.ndarray], s: int, spacing: float = 2.0, smooth: float = 1.5,
                   min_points: int = 3) -> Chains:
    """Chains traced at 1/s as control points every `spacing` full-res px along the smoothed chain."""
    xys, normals, offsets = [], [], [0]
    for c in chains:
        p = c * s
        if smooth > 0 and len(p) >= 3:
            p = gaussian_filter1d(p, smooth, axis=0, mode="nearest")
        seg = np.hypot(*np.diff(p, axis=0).T)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        n = int(arc[-1] // spacing) + 1
        if n < min_points:
            continue
        at = np.linspace(0.0, arc[-1], n)
        q = np.column_stack([np.interp(at, arc, p[:, 0]), np.interp(at, arc, p[:, 1])])
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        xys.append(q)
        normals.append(np.column_stack([-t[:, 1], t[:, 0]]))
        offsets.append(offsets[-1] + n)
    if not xys:
        return Chains(np.zeros((0, 2)), np.zeros((0, 2)), np.array([0]))
    return Chains(np.concatenate(xys), np.concatenate(normals), np.array(offsets))
