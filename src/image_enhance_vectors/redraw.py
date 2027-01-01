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

from . import detect, native, vectorize
from .frames import from_yuv422, to_yuv422

PEAK = float(np.exp(1.5) / 2)  # 1 / (sigma^2 max G''): the displacement's slope at the edge for strength 1


def luma(frame: np.ndarray) -> np.ndarray:
    """The luma plane of a BGR frame as eeye holds it (full-range Y of YUV 4:2:2): what the tracker reads when the
    frame path works on eeye's planes and not on a BGR picture."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def warp_luma(frame: np.ndarray, lines: list[np.ndarray], values: list[np.ndarray], sigma: float, strength: float,
              impl: str | None = None) -> np.ndarray:
    """`warp_to_lines` on the luma plane alone, the chroma planes left as they are: the BGR frame is taken to
    eeye's planar YUV 4:2:2, its Y plane warped, and the result brought back to BGR. This is what a frame path
    working on eeye's planes puts out, seen as BGR. (A corrected frame comes from those planes, so the way there
    and back changes it by rounding only.)"""
    h, w = frame.shape[:2]
    yuv = np.frombuffer(to_yuv422(frame), np.uint8)
    y = warp_to_lines(yuv[:w * h].reshape(h, w), lines, values, sigma, strength, impl)
    return from_yuv422(np.concatenate([y.ravel(), yuv[w * h:]]), w, h)


def unsharp(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Unsharp masking: (1 + amount) img - amount (img * G_sigma), clipped."""
    f = img.astype(np.float32)
    return np.clip(f + amount * (f - cv2.GaussianBlur(f, (0, 0), sigma)), 0, 255).astype(np.uint8)


def displacement(d: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """How much farther from the edge the output at distance d reads the input."""
    return strength * PEAK * d * np.exp(-d * d / (2 * sigma * sigma))


def _rects(active: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Rectangles (row0, row1, col0, col1) that cover the True cells exactly: runs along each row, carried down
    the rows for as long as the same run repeats."""
    out, running = [], {}
    rows = active.shape[0]
    for r in range(rows + 1):
        runs = set()
        if r < rows:
            e = np.flatnonzero(np.diff(np.concatenate([[0], active[r].astype(np.int8), [0]])))
            runs = set(zip(e[::2].tolist(), e[1::2].tolist()))
        for key in [k for k in running if k not in runs]:
            out.append((running.pop(key), r, *key))
        for key in runs:
            running.setdefault(key, r)
    return out


def warp_to_edges(img: np.ndarray, canvas: np.ndarray, sigma: float, strength: float, tile: int = 32) -> np.ndarray:
    """`img` warped toward the edge points marked in `canvas`.

    `canvas` is uint8 on a grid `ss` times finer than the picture (ss = canvas height / picture height, an odd
    integer): 0 where there is no edge, otherwise the weight of that edge point in 1..255 (255 = full strength).

    Only pixels within 3 sigma of an edge point move, so the work is done only near edge points and gives the same
    picture as `warp_to_edges_whole`, pixel for pixel: the picture is cut into tiles of `tile` pixels, the distance
    to the nearest edge point is computed on the rectangles of tiles that have an edge point within reach (each
    with a margin wide enough to hold every edge point that a pixel of the rectangle could be moved by), and the
    moved pixels alone are resampled.
    """
    h, w = img.shape[:2]
    ss = canvas.shape[0] // h
    if canvas.shape != (h * ss, w * ss) or ss % 2 != 1:
        raise ValueError(f"canvas {canvas.shape} is not an odd multiple of the picture {h}x{w}")
    found = cv2.findNonZero(canvas) if strength > 0 else None
    if found is None:
        return img.copy()
    ex, ey = found.reshape(-1, 2).T
    # the distance transform's chamfer distance is within 2% of the true one: 5% and 4 fine pixels are room to spare
    margin = int(np.ceil(1.05 * 3 * sigma * ss)) + 4
    tile = max(int(tile), -(-margin // ss))
    ts = tile * ss
    rows, cols = -(-h // tile), -(-w // tile)
    active = np.zeros((rows, cols), bool)
    for dy in (-margin, 0, margin):                  # margin <= ts: these reach every tile within the margin
        ty = np.clip((ey + dy) // ts, 0, rows - 1)
        for dx in (-margin, 0, margin):
            active[ty, np.clip((ex + dx) // ts, 0, cols - 1)] = True
    fh, fw = canvas.shape
    dist = np.full((h, w), np.inf, np.float32)       # fine-grid distance from each pixel's centre to its edge point
    src = np.zeros((h, w), np.int64)                 # and where on the fine grid that edge point is
    for r0, r1, c0, c1 in _rects(active):
        y0, y1, x0, x1 = r0 * tile, min(r1 * tile, h), c0 * tile, min(c1 * tile, w)
        fy0, fy1 = max(y0 * ss - margin, 0), min(y1 * ss + margin, fh)
        fx0, fx1 = max(x0 * ss - margin, 0), min(x1 * ss + margin, fw)
        crop = canvas[fy0:fy1, fx0:fx1]
        d, lab = cv2.distanceTransformWithLabels((crop == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        at = cv2.findNonZero(crop)
        cx, cy = at.reshape(-1, 2).T
        where = np.zeros(int(lab.max()) + 1, np.int64)
        where[lab[cy, cx]] = (cy.astype(np.int64) + fy0) * fw + (cx + fx0)
        centres = (slice(y0 * ss + ss // 2 - fy0, y1 * ss - fy0, ss), slice(x0 * ss + ss // 2 - fx0, x1 * ss - fx0, ss))
        dist[y0:y1, x0:x1] = d[centres]
        src[y0:y1, x0:x1] = where[lab[centres]]
    dpx = dist / ss
    iy, ix = np.nonzero(dpx <= 3 * sigma)
    if len(iy) == 0:
        return img.copy()
    d, at = dpx[iy, ix], src[iy, ix]
    gx, gy = ix.astype(np.float32), iy.astype(np.float32)
    nx = gx - ((at % fw).astype(np.float32) - ss // 2) / ss
    ny = gy - ((at // fw).astype(np.float32) - ss // 2) / ss
    norm = np.maximum(np.hypot(nx, ny), 1e-6)
    shift = (displacement(d, sigma, strength) * (canvas.reshape(-1)[at] / 255.0).astype(np.float32)).astype(np.float32)
    mx, my = gx + nx / norm * shift, gy + ny / norm * shift
    wide = 256                                       # the moved pixels alone, laid out as a picture 256 wide
    pad = -len(mx) % wide
    mx, my = (np.concatenate([m, np.zeros(pad, np.float32)]).reshape(-1, wide) for m in (mx, my))
    moved = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out = img.copy()
    out[iy, ix] = moved.reshape(-1, *img.shape[2:])[:len(iy)]
    return out


def warp_to_edges_whole(img: np.ndarray, canvas: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """`warp_to_edges` as first written: the distance to the nearest edge point over the whole fine grid. Kept as
    the reference the faster one is tested against, pixel for pixel."""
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


def warp_to_lines(img: np.ndarray, lines: list[np.ndarray], values: list[np.ndarray], sigma: float,
                  strength: float, impl: str | None = None) -> np.ndarray:
    """`img` warped toward polylines given as points, with no canvas drawn: what `warp_to_edges` does with
    `steady.Steady.canvas`, from the geometry itself.

    `lines`: polylines of (x, y), pixel (i, j) centred at (j + 0.5, i + 0.5); `values`: for each, the weight of
    every point in 0..1. A segment pulls with the larger weight of its two ends, rounded to 255 levels (as it is
    drawn on the canvas), and not at all if that is 0. For each pixel within 3 sigma, the nearest point on the
    segments is found exactly: a distance transform on the picture's own grid names the nearest line point, and
    the four segments around that point are tried. Differences from the canvas version: the distance and the
    direction are to the line itself, not to the nearest of its pixels on a grid 3 times finer under a chamfer
    distance; where two lines pass within a pixel or two of each other the one chosen may differ.

    `impl`: "python" (this function's own arithmetic, the reference), "native" (native/redraw.c: every segment
    within reach of a pixel is tried, not four, and the cubic resampling is its own, so single pixels can differ
    by a grey level or two), or None: native.choice().
    """
    h, w = img.shape[:2]
    keep = [k for k in range(len(lines)) if len(lines[k]) >= 2]
    if not keep or strength <= 0:
        return img.copy()
    pts = np.concatenate([lines[k] for k in keep]).astype(np.float32)
    val = np.round(255 * np.concatenate([values[k] for k in keep])) / 255
    n = len(pts)
    last = np.cumsum([len(lines[k]) for k in keep]) - 1          # each line's last point: no segment starts there
    seg = np.maximum(val, np.concatenate([val[1:], [0.0]]))      # segment j joins points j and j + 1
    seg[last] = 0
    seg = seg.astype(np.float32)
    if (impl or native.choice()) == "native":
        pulls = np.flatnonzero(seg > 0)
        if len(pulls) == 0:
            return img.copy()
        return native.warp_to_lines(img, pts[pulls], pts[pulls + 1], seg[pulls], sigma, strength)
    drawn = (seg > 0) | (np.concatenate([[0.0], seg[:-1]]) > 0)
    px, py = np.floor(pts[:, 0]).astype(int), np.floor(pts[:, 1]).astype(int)
    drawn &= (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if not drawn.any():
        return img.copy()
    free = np.ones((h, w), np.uint8)
    free[py[drawn], px[drawn]] = 0
    rough, lab = cv2.distanceTransformWithLabels(free, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    point_of = np.zeros(int(lab.max()) + 1, np.int64)
    point_of[lab[py[drawn], px[drawn]]] = np.flatnonzero(drawn)
    # the rough distance is to a line point's pixel under a chamfer distance, and the points are about 2 pixels
    # apart along the line: the band is taken wider here and cut to 3 sigma on the exact distance below
    iy, ix = np.nonzero(rough <= 1.05 * 3 * sigma + 2.5)
    near = point_of[lab[iy, ix]]
    cx, cy = ix.astype(np.float32) + np.float32(0.5), iy.astype(np.float32) + np.float32(0.5)
    ax, ay = pts[:, 0].copy(), pts[:, 1].copy()                  # per segment: its start, its extent, its pull
    abx, aby = np.append(ax[1:] - ax[:-1], np.float32(0)), np.append(ay[1:] - ay[:-1], np.float32(0))
    inv = 1 / np.maximum(abx * abx + aby * aby, np.float32(1e-12))
    best = np.full(len(near), np.inf, np.float32)
    bx, by, pull = np.zeros_like(cx), np.zeros_like(cx), np.zeros_like(cx)
    for step in (-2, -1, 0, 1):
        j = np.clip(near + step, 0, n - 1)
        v = seg[j]
        ux, uy, ex, ey = cx - ax[j], cy - ay[j], abx[j], aby[j]
        t = np.clip((ux * ex + uy * ey) * inv[j], 0, 1)
        ux -= t * ex                                             # from the nearest point of the segment to the pixel
        uy -= t * ey
        d2 = ux * ux + uy * uy
        closer = (d2 < best) & (v > 0)
        for into, value in ((best, d2), (bx, ux), (by, uy), (pull, v)):
            np.copyto(into, value, where=closer)
    ok = best <= np.float32(3 * sigma) ** 2
    if not ok.any():
        return img.copy()
    iy, ix, bx, by, pull = (m[ok] for m in (iy, ix, bx, by, pull))
    d = np.sqrt(best[ok])
    shift = (displacement(d, sigma, strength) * pull / np.maximum(d, np.float32(1e-6))).astype(np.float32)
    mx = ix.astype(np.float32) + bx * shift
    my = iy.astype(np.float32) + by * shift
    wide = 256
    pad = -len(mx) % wide
    mx, my = (np.concatenate([m, np.zeros(pad, np.float32)]).reshape(-1, wide) for m in (mx, my))
    moved = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out = img.copy()
    out[iy, ix] = moved.reshape(-1, *img.shape[2:])[:len(iy)]
    return out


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


def lines_from_probability(p: np.ndarray, s: int = 1, lp: LineParams = LineParams(), bridges: bool = True) -> Lines:
    """Fitted, linked lines at full resolution from an edge probability map at 1/s (bridges=False: lines only)."""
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
    return Lines(lines, link(lines, p, s, lp) if bridges else [])
