"""Redrawing a picture sharper along edges, and the lines that drive it (plan, section 11, stages 5, 6 and 8).

The redraw is a grid warp: pixels near an edge are moved toward it, so a soft transition becomes a steep one, and
values are only moved, never changed. The displacement is the one of Krylov, Nasonova and Nasonov, "Grid warping for
image sharpening using one-dimensional approach" (ICSP 2014; read in full 2026-12-31), their equation (3): a point
at distance x from the edge goes to x~ with  x~ - x = A G'_sigma(x~),  G_sigma a Gaussian of the edge's blur
sigma, A < 1 / max G''_sigma. Here it is applied backwards, which needs no scattered interpolation: the output at
distance d takes the input at  d - A G'_sigma(d) = d + strength * (e^1.5 / 2) * d * exp(-d^2 / (2 sigma^2)),
strength = A max G''_sigma (theirs: 0.99). Differences from the paper: sigma is given, not estimated from the edges;
the direction is from the nearest edge point to the pixel, not the image gradient at that point; the edge set may be
sub-pixel lines (drawn on a finer grid) and each edge point may carry a weight that scales the displacement.

What drives the warp is the comparison this module exists for: raw edge pixels (the paper's Canny map, `edge_mask`
in, per frame) against fitted lines (`lines_from_probability`: crests of a network's probability with hysteresis,
a least-squares smoothing spline through each chain weighted by the probability, and bridges between ends that face
each other across a short gap where the probability supports it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import splev, splprep

from . import detect, vectorize

PEAK = float(np.exp(1.5) / 2)  # 1 / (sigma^2 max G''): the displacement's slope at the edge for strength 1


def unsharp(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Unsharp masking: (1 + amount) img - amount (img * G_sigma), clipped."""
    f = img.astype(np.float32)
    return np.clip(f + amount * (f - cv2.GaussianBlur(f, (0, 0), sigma)), 0, 255).astype(np.uint8)


def displacement(d: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """How much farther from the edge the output at distance d reads the input."""
    return strength * PEAK * d * np.exp(-d * d / (2 * sigma * sigma))


def warp_to_edges(img: np.ndarray, canvas: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """`img` warped toward the edge points marked in `canvas`.

    `canvas` is uint8 on a grid `ss` times finer than the picture (ss = canvas height / picture height, an odd
    integer): 0 where there is no edge, otherwise the weight of that edge point in 1..255 (255 = full strength).
    """
    h, w = img.shape[:2]
    ss = canvas.shape[0] // h
    if canvas.shape != (h * ss, w * ss) or ss % 2 != 1:
        raise ValueError(f"canvas {canvas.shape} is not an odd multiple of the picture {h}x{w}")
    if not canvas.any() or strength <= 0:
        return img.copy()
    dist, lab = cv2.distanceTransformWithLabels((canvas == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ey, ex = np.nonzero(canvas)
    lut = np.zeros((int(lab.max()) + 1, 3), np.float32)
    lut[lab[ey, ex]] = np.stack([ex, ey, canvas[ey, ex] / 255.0], axis=1)
    centre = (slice(ss // 2, None, ss), slice(ss // 2, None, ss))
    d = dist[centre] / ss
    near = lut[lab[centre]]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    nx, ny = gx - (near[..., 0] - ss // 2) / ss, gy - (near[..., 1] - ss // 2) / ss
    norm = np.maximum(np.hypot(nx, ny), 1e-6)
    shift = (displacement(d, sigma, strength) * near[..., 2]).astype(np.float32)
    shift[d > 3 * sigma] = 0
    return cv2.remap(img, gx + nx / norm * shift, gy + ny / norm * shift, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def mask_canvas(edge_mask: np.ndarray) -> np.ndarray:
    """The canvas of raw edge pixels at the picture's own resolution, full weight."""
    return (edge_mask > 0).astype(np.uint8) * 255


@dataclass
class Lines:
    """Fitted lines: polylines of (x, y) with pixel (i, j) centred at (j + 0.5, i + 0.5), and bridges between them."""
    lines: list[np.ndarray] = field(default_factory=list)
    bridges: list[np.ndarray] = field(default_factory=list)

    def canvas(self, w: int, h: int, ss: int = 3, bridge_weight: float = 0.5) -> np.ndarray:
        out = np.zeros((h * ss, w * ss), np.uint8)
        for polylines, value in ((self.bridges, int(round(255 * bridge_weight))), (self.lines, 255)):
            pts = [np.round((p * ss - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2) for p in polylines if len(p) >= 2]
            if pts and value > 0:
                cv2.polylines(out, pts, False, value, 1, cv2.LINE_8, shift=4)
        return out


@dataclass(frozen=True)
class LineParams:
    high: float = 0.25       # a crest piece is kept if some of it reaches this probability
    low: float = 0.10        # and it extends through crest pixels down to this
    min_pixels: int = 8      # shorter chains are dropped (at the detector's scale)
    smooth: float = 0.6      # the spline may leave the chain by this many detector pixels (rms), at weight 1
    gap: float = 16.0        # longest bridge, full-resolution pixels
    angle: float = 35.0      # each end's direction and the bridge may differ by this many degrees
    bridge_p: float = 0.05   # least probability anywhere along a bridge, its two ends aside
    finder: str = "hysteresis"   # which crest pixels become lines: "hysteresis" (high and low, above), "single"
                             # (one threshold), "dynamic" (one threshold per frame: a multiple of the mean crest
                             # probability, after AddCanny's replacement for hysteresis, Antón-Canalís et al. 2006,
                             # read in full 2026-12-31: a line then does not hang on single pixels above `high`)
    single: float = 0.15     # the threshold of "single"
    dynamic: float = 1.0     # "dynamic": times the mean probability of the crest pixels above `floor`
    floor: float = 0.03      # crest pixels below this are never lines
    border: float = 6.0      # the probability this close to the picture's border is ignored, full-resolution
                             # pixels: the networks mark the frame itself as an edge


def _sample(p: np.ndarray, xy: np.ndarray) -> np.ndarray:
    j = np.clip(np.floor(xy[:, 0]).astype(int), 0, p.shape[1] - 1)
    i = np.clip(np.floor(xy[:, 1]).astype(int), 0, p.shape[0] - 1)
    return p[i, j]


def fit_chain(chain: np.ndarray, weight: np.ndarray, smooth: float) -> np.ndarray:
    """A least-squares smoothing spline through a chain of points, each weighted; same number of points back."""
    if len(chain) < 6 or smooth <= 0:
        return chain.astype(np.float64)
    try:
        tck, _ = splprep([chain[:, 0], chain[:, 1]], w=weight, s=len(chain) * smooth * smooth, k=3)
    except (ValueError, TypeError):
        return chain.astype(np.float64)
    return np.stack(splev(np.linspace(0, 1, len(chain)), tck), axis=1)


def link(lines: list[np.ndarray], p: np.ndarray, s: int, lp: LineParams) -> list[np.ndarray]:
    """Straight bridges between line ends that face each other; `p` is the probability at 1/s, lines full-res."""
    ends = []
    for i, c in enumerate(lines):
        if len(c) < 5:
            continue
        for a, b in ((0, 4), (-1, -5)):
            t = c[a] - c[b]
            ends.append((i, c[a], t / (np.hypot(*t) + 1e-9)))
    cosmin = np.cos(np.deg2rad(lp.angle))
    cand = []
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            (i, pa, ta), (j, pb, tb) = ends[x], ends[y]
            v = pb - pa
            g = float(np.hypot(*v))
            if g < 1.5 or g > lp.gap:
                continue
            if i == j and np.hypot(*np.diff(lines[i], axis=0).T).sum() < 3 * g:
                continue  # a short line is not closed into a loop
            v = v / g
            if ta @ v < cosmin or tb @ -v < cosmin:
                continue
            q = pa + np.linspace(0, 1, int(g) + 2)[:, None] * (pb - pa)
            if _sample(p, q[1:-1] / s).min() < lp.bridge_p:  # the ends sit on the lines: not evidence
                continue
            cand.append((g * (2.2 - ta @ v - tb @ -v), x, y, q))
    used: set[int] = set()
    bridges = []
    for _, x, y, q in sorted(cand, key=lambda z: z[0]):
        if x in used or y in used:
            continue
        used |= {x, y}
        bridges.append(q)
    return bridges


def lines_from_probability(p: np.ndarray, s: int = 1, lp: LineParams = LineParams()) -> Lines:
    """Fitted, linked lines at full resolution from an edge probability map at 1/s."""
    b = int(np.ceil(lp.border / s))
    if b > 0:
        p = p.copy()
        p[:b], p[-b:], p[:, :b], p[:, -b:] = 0, 0, 0, 0
    if lp.finder == "hysteresis":
        weak = detect.ridge(p, lp.low) > 0
        strong = weak & (p >= lp.high)
        n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[np.unique(lab[strong])] = True
        keep[0] = False
        mask = keep[lab]
    elif lp.finder == "single":
        mask = detect.ridge(p, lp.single) > 0
    elif lp.finder == "dynamic":
        crest = detect.ridge(p, lp.floor) > 0
        mask = crest & (p >= lp.dynamic * float(p[crest].mean())) if crest.any() else crest
    else:
        raise ValueError(f"unknown line finder '{lp.finder}'")
    lines = []
    for c in vectorize.trace_chains(mask, min_pixels=lp.min_pixels):
        centres = c.astype(np.float64)
        w = np.clip(_sample(p, centres), 0.05, 1.0) / 0.5
        lines.append(fit_chain(centres, w, lp.smooth) * s)
    return Lines(lines, link(lines, p, s, lp))
