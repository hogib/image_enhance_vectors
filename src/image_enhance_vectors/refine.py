"""Step 5 of the pipeline: control points from a low-resolution edge map, placed on the full-resolution edge
(docs/PLAN.md, section 5, "Refine", revised 2026-12-21).

For every control point, the luma profile across the edge is read from the full-resolution picture (a few
neighbouring profiles averaged), and the edge's offset along the normal is measured from it in one of two ways:

- "model" (the candidate): a blurred step a + b Phi((t - m) / sigma) is fitted by least squares for every trial
  position m on a fine grid; a and b are linear, so each trial is a projection, and all points and trials are two
  matrix products. This gives the offset, the step's t-statistic (its height over its standard error), and the
  offset's variance (Cramer-Rao). Among the significant local maxima of |t|, the one nearest the predicted position
  is taken, so a neighbouring edge or the far side of a cable does not capture the point.
- "peak" (the baseline): the largest local maximum of the profile's gradient nearest the predicted position, if it
  stands out of the profile's own noise, with a parabola for the sub-pixel part; unit weight.
- "ridge": the step model and a line model side by side. A thin line (a cable, a rope) is not a step: its profile
  is a bump a + b exp(-(t - m)^2 / 2 w^2), the line's width blurred, and a step fitted to a bump leaves most of it
  in the residual, so the step is not significant and the chain is dropped. The bump is fitted the same way (a and b
  linear; m and a few widths w on a grid) and has its own calibrated threshold. Along a chain, each stretch is then
  one or the other: the model whose significant points add up to more over a few neighbouring points, each
  statistic counted in units of its own threshold (a coarse chain can run from a cable onto an object's edge). A
  line's points land on the centreline; the two chains a coarse detector puts on either side of a thin line land
  on the same centreline.

Then one penalised least-squares problem for all chains: offsets d minimise
    sum w_i (d_i - m_i)^2 + eps sum d_i^2 + lam sum rho_j (d_{j-1} - 2 d_j + d_{j+1})^2
with w = 1 / variance (scaled), second differences within each chain only, and rho a robust weight so that a real
corner is not rounded (IRLS). One sparse solve. Points with no significant measurement have w = 0 and are carried by
their neighbours; chains, and runs within chains, without support are dropped: a false edge from the coarse pass
finds no step at full resolution.

Only the offset along the normal is estimated. Along the edge, position is not observable locally.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr

from .vectorize import Chains


@dataclass(frozen=True)
class Params:
    radius: float = 3.0          # first pass: search band, px each side of the coarse position (about s + 1)
    radius2: float = 2.0         # later passes: band centred on the previous result
    passes: int = 3
    step: float = 0.5            # sampling step along the normal, px
    window: int = 2              # profiles averaged: 2 * window + 1, one px apart along the edge
    blur: float = 1.2            # sigma of the step model, px
    grid: float = 0.1            # trial positions, px
    t_min: float = 4.0           # floor of the significance threshold; the threshold itself is calibrated per
                                 # picture (null_threshold)
    t_floor: float = 4.0         # internal: the floor, kept while t_min carries the calibrated value
    t_line: float = 4.0          # internal: the calibrated threshold of the line model
    line_widths: tuple[float, ...] = (0.8, 1.2, 1.7)  # sigma of the line model's bump, px (line width and blur)
    line_window: int = 8         # line or step is decided from this many points each side along the chain
    line_margin: float = 2.5     # the line model's profile reaches this far beyond the trial positions, px: a bump
                                 # needs background on both sides (the step model has 1 px)
    null_samples: int = 3000     # random profiles for the calibration
    null_k: float = 4.0          # threshold = their median + null_k robust standard deviations
    lam: float = 2.0             # bending penalty
    eps: float = 0.02            # pull towards the predicted position (keeps unsupported points defined)
    corner: float = 0.5          # px of second difference at which the bending weight halves
    irls: int = 2
    support_gap: int = 2         # a point is supported if a significant one is within this many points
    min_points: int = 3          # shortest polyline kept
    min_support: float = 0.5     # share of a polyline's points that must be significant


@dataclass
class Refined:
    polylines: list[np.ndarray]  # each (n, 2), full-res sub-pixel
    xy: np.ndarray               # (N, 2) all control points after refinement
    offset: np.ndarray           # (N,) solved offset along the normal
    measured: np.ndarray         # (N,) measured offset (0 where not significant)
    significant: np.ndarray      # (N,) bool
    tstat: np.ndarray            # (N,) signed; sign is the step's polarity along the normal (a line's: bright or dark)
    kept: np.ndarray             # (N,) bool: in an output polyline
    line: np.ndarray             # (N,) bool: the point was fitted as part of a line, not a step


def linear_luma(bgr: np.ndarray) -> np.ndarray:
    """BT.601-weighted luma of the linearised picture, float32 in [0, 255]. Refinement reads linear light: a
    gamma-encoded step is bent towards one side, which biases a symmetric model."""
    lut = np.arange(256, dtype=np.float64) / 255
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32) * 255
    lin = lut[bgr]
    return 0.114 * lin[..., 0] + 0.587 * lin[..., 1] + 0.299 * lin[..., 2]


def sample_profiles(luma: np.ndarray, xy: np.ndarray, normal: np.ndarray, p: Params,
                    radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(N, T) profiles across the edge at each control point, averaged over the window along it; and t (T,)."""
    radius = p.radius if radius is None else radius
    ts = np.arange(-radius, radius + 1e-9, p.step)
    us = np.arange(-p.window, p.window + 1, dtype=np.float64)
    tangent = np.column_stack([normal[:, 1], -normal[:, 0]])
    pts = (xy[:, None, None, :] + us[None, :, None, None] * tangent[:, None, None, :]
           + ts[None, None, :, None] * normal[:, None, None, :])
    vals = map_coordinates(luma, [pts[..., 1].ravel() - 0.5, pts[..., 0].ravel() - 0.5], order=1, mode="nearest")
    return vals.reshape(len(xy), len(us), len(ts)).mean(axis=1), ts


def _nearest_peak(strength: np.ndarray, ok: np.ndarray, centre: int) -> np.ndarray:
    """Per row, the index of the local maximum of `strength` with `ok`, nearest to `centre`; -1 if none."""
    n, m = strength.shape
    left = np.concatenate([np.full((n, 1), -np.inf), strength[:, :-1]], axis=1)
    right = np.concatenate([strength[:, 1:], np.full((n, 1), -np.inf)], axis=1)
    peak = ok & (strength >= left) & (strength > right)
    dist = np.where(peak, np.abs(np.arange(m) - centre)[None, :], m + 1)
    idx = dist.argmin(axis=1)
    return np.where(peak[np.arange(n), idx], idx, -1)


def _parabola(y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sub-sample offset of the extremum of each row's y around idx (0 at the borders)."""
    n, m = y.shape
    i = np.clip(idx, 1, m - 2)
    rows = np.arange(n)
    a, b, c = y[rows, i - 1], y[rows, i], y[rows, i + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    return np.where((idx >= 1) & (idx <= m - 2), np.clip(off, -0.5, 0.5), 0.0)


def measure_model(profiles: np.ndarray, ts: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offset, its variance and the signed t-statistic of the best step for each profile (variance inf and t 0
    where no step is significant), and the largest |t| over all trial positions (for calibration)."""
    ms = np.arange(-(p.radius - 1.0), p.radius - 1.0 + 1e-9, p.grid)
    u = (ts[:, None] - ms[None, :]) / p.blur
    return _fit(profiles, ts, ms, ndtr(u), np.exp(-0.5 * u * u) / (p.blur * np.sqrt(2 * np.pi)), p.t_min, p.grid)


def measure_line(profiles: np.ndarray, ts: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """As measure_model for a thin line: a bump on a flat background, the best of a few widths. The offset is the
    centreline's; t is signed (a bright or a dark line). `ts` reaches line_margin beyond the trial positions, which
    cover the whole band: a coarse detector marks a thin line on both sides of its own blur, further from the
    centreline than it marks a step from the step."""
    ms = np.arange(-p.radius, p.radius + 1e-9, p.grid)
    best = None
    for width in p.line_widths:
        u = (ts[:, None] - ms[None, :]) / width
        bump = np.exp(-0.5 * u * u)
        m, var, t, strength = _fit(profiles, ts, ms, bump, u / width * bump, p.t_line, p.grid)
        if best is None:
            best = [m, var, t, strength]
            continue
        better = np.abs(t) > np.abs(best[2])
        best = [np.where(better, m, best[0]), np.where(better, var, best[1]), np.where(better, t, best[2]),
                np.maximum(strength, best[3])]
    assert best is not None
    return best[0], best[1], best[2], best[3]


def _fit(profiles: np.ndarray, ts: np.ndarray, ms: np.ndarray, phi: np.ndarray, dphi: np.ndarray, t_min: float,
         grid: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of a + b phi(t - m) for every trial position m (the columns of phi; dphi is its derivative
    in m): the significant local maximum of |t| nearest the centre, its variance and t, and the largest |t|."""
    phic = phi - phi.mean(axis=0)
    norm = np.linalg.norm(phic, axis=0)
    q = phic / norm
    yc = profiles - profiles.mean(axis=1, keepdims=True)
    proj = yc @ q                                                # (N, M): step height times norm
    sse = np.maximum((yc * yc).sum(axis=1, keepdims=True) - proj * proj, 1e-12)
    noise = sse / (len(ts) - 3)
    t = proj / np.sqrt(noise)
    idx = _nearest_peak(np.abs(t), np.abs(t) >= t_min, len(ms) // 2)
    found = idx >= 0
    j = np.where(found, idx, 0)
    rows = np.arange(len(profiles))
    m = ms[j] + _parabola(np.abs(t), j) * grid
    height = proj[rows, j] / norm[j]
    info = (dphi * dphi).sum(axis=0)[j] * height * height / noise[rows, j]
    var = np.where(found & (info > 0), 1.0 / np.maximum(info, 1e-12), np.inf)
    return np.where(found, m, 0.0), var, np.where(found, t[rows, j], 0.0), np.abs(t).max(axis=1)


def measure_peak(profiles: np.ndarray, ts: np.ndarray, p: Params, noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The baseline: nearest gradient peak that stands out of the picture's noise; unit variance. `noise` is the
    picture's noise sigma; a profile's gradient sample has about 0.7 / sqrt(profiles averaged) of it."""
    g = np.gradient(profiles, axis=1)
    z = g / (0.7 * noise / np.sqrt(2 * p.window + 1) + 0.05)
    inner = (np.abs(ts) <= p.radius - 1.0)[None, :]
    idx = _nearest_peak(np.abs(z), (np.abs(z) >= p.t_min) & inner, len(ts) // 2)
    found = idx >= 0
    j = np.where(found, idx, 0)
    m = ts[j] + _parabola(np.abs(g), j) * p.step
    rows = np.arange(len(profiles))
    return (np.where(found, m, 0.0), np.where(found, 1.0, np.inf), np.where(found, z[rows, j], 0.0),
            np.where(inner, np.abs(z), 0.0).max(axis=1))


def solve_offsets(measured: np.ndarray, weight: np.ndarray, offsets: np.ndarray, p: Params,
                  prior: np.ndarray | None = None) -> np.ndarray:
    """The penalised least-squares offsets for all chains at once. `prior`: per point, the weight of staying where
    it is (offset 0), in the units of `weight`: on video, what the previous frames know of the point's position."""
    n = len(measured)
    if n == 0:
        return measured
    rows, cols, vals = [], [], []
    r = 0
    for a, b in zip(offsets[:-1], offsets[1:]):
        k = b - a
        if k < 3:
            continue
        i = np.arange(a + 1, b - 1)
        rr = r + np.arange(k - 2)
        rows += [rr, rr, rr]
        cols += [i - 1, i, i + 1]
        vals += [np.ones(k - 2), -2 * np.ones(k - 2), np.ones(k - 2)]
        r += k - 2
    diag = weight + p.eps if prior is None else weight + p.eps + prior
    w = sparse.diags(diag)
    rhs = weight * measured
    if r == 0:
        return rhs / diag
    d2 = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, n))
    rho = np.ones(r)
    d = rhs / diag
    for _ in range(max(1, p.irls + 1)):
        a_mat = (w + p.lam * (d2.T @ sparse.diags(rho) @ d2)).tocsc()
        d = spsolve(a_mat, rhs)
        rho = 1.0 / (1.0 + (d2 @ d / p.corner) ** 2)
    return d


def estimate_noise(luma: np.ndarray) -> float:
    """The picture's noise standard deviation, from the median absolute response of a Laplacian-difference mask
    (insensitive to edges and smooth shading)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return float(1.4826 * np.median(np.abs(cv2.filter2D(luma, cv2.CV_32F, k))) / 6.0)


def _statistic(luma: np.ndarray, xy: np.ndarray, normal: np.ndarray, p: Params, kind: str,
               noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offset, variance, signed t and largest |t| at the given positions, for one kind of measurement: "model"
    (step), "peak" or "line". Each reads its own profiles: the line model needs a wider one."""
    if kind == "line":
        profiles, ts = sample_profiles(luma, xy, normal, p, p.radius + p.line_margin)
        return measure_line(profiles, ts, p)
    profiles, ts = sample_profiles(luma, xy, normal, p)
    return measure_model(profiles, ts, p) if kind == "model" else measure_peak(profiles, ts, p, noise)


def null_threshold(luma: np.ndarray, p: Params, measurement: str, noise: float) -> float:
    """The significance threshold for this picture: what the statistic reaches on profiles that are not edges.

    The t-statistic assumes independent noise; a camera's noise is correlated (blur, JPEG blocks) and the profile
    samples overlap, so chance steps reach far higher values than the nominal ones. Instead of modelling that, the
    same statistic is taken at random positions and orientations, which are almost all not on an edge, and the
    threshold is set above their bulk: median + null_k robust standard deviations (the median and MAD ignore the
    few samples that do land on edges), and never below t_min. `measurement` is "model", "peak" or "line"."""
    h, w = luma.shape
    margin = p.radius + p.window + 2 + (p.line_margin if measurement == "line" else 0)
    if w <= 2 * margin or h <= 2 * margin:
        return p.t_min
    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(margin, w - margin, p.null_samples), rng.uniform(margin, h - margin, p.null_samples)])
    ang = rng.uniform(0, 2 * np.pi, p.null_samples)
    strength = _statistic(luma, xy, np.column_stack([np.cos(ang), np.sin(ang)]), p, measurement, noise)[3]
    med = float(np.median(strength))
    mad = 1.4826 * float(np.median(np.abs(strength - med)))
    return max(p.t_min, med + p.null_k * mad)


def _calibrated(luma: np.ndarray, p: Params, measurement: str, noise: float) -> Params:
    """p with the thresholds of this picture and this band (p.t_floor is the floor of both)."""
    floor = replace(p, t_min=p.t_floor, t_line=p.t_floor)
    kind = "model" if measurement == "ridge" else measurement
    out = replace(p, t_min=null_threshold(luma, floor, kind, noise))
    if measurement == "ridge":
        out = replace(out, t_line=null_threshold(luma, floor, "line", noise))
    return out


def _measure(luma: np.ndarray, xy: np.ndarray, normal: np.ndarray, offsets: np.ndarray, p: Params,
             measurement: str, noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offsets, weights, t, significance and the line flag at the given positions; one polarity per chain, or per
    stretch of it under one model."""
    m, var, t, _ = _statistic(luma, xy, normal, p, "model" if measurement == "ridge" else measurement, noise)
    line = np.zeros(len(xy), bool)
    if measurement == "ridge":
        ml, varl, tl, _ = _statistic(luma, xy, normal, p, "line", noise)
        zs = np.where(np.isfinite(var), np.abs(t) / p.t_min, 0.0)
        zl = np.where(np.isfinite(varl), np.abs(tl) / p.t_line, 0.0)
        box = np.ones(2 * p.line_window + 1)
        for a, b in zip(offsets[:-1], offsets[1:]):
            # Line or step is decided along the chain, from the points around each one, each statistic in units of
            # its own threshold: a coarse chain can run from a cable onto an object's edge without a junction.
            k = p.line_window  # full convolution, cut to the chain: "same" returns the longer of the two lengths
            line[a:b] = np.convolve(zl[a:b], box)[k:k + b - a] > np.convolve(zs[a:b], box)[k:k + b - a]
        m, var, t = np.where(line, ml, m), np.where(line, varl, var), np.where(line, tl, t)
    sig = np.isfinite(var)
    # One polarity per piece (a chain, or a stretch of it under one model): the majority's, weighted by |t|; the
    # rest are not this edge.
    cuts = np.union1d(offsets, np.flatnonzero(np.diff(line.astype(np.int8))) + 1)
    for a, b in zip(cuts[:-1], cuts[1:]):
        s = np.sign(t[a:b][sig[a:b]].sum())
        sig[a:b] &= np.sign(t[a:b]) == s
    m = np.where(sig, m, 0.0)
    w = np.where(sig, 1.0 / np.where(sig, var, 1.0), 0.0)
    if sig.any():
        w = np.minimum(w / np.median(w[sig]), 10.0)
    return m, w, t, sig, line


def refine(luma: np.ndarray, chains: Chains, p: Params = Params(), measurement: str = "model", *,
           calibrated: tuple[Params, Params, float] | None = None, wanted=None) -> Refined:
    """Several passes: the first searches the whole band around the coarse chain; each later one measures again in a
    narrow band centred on the previous result, so the window becomes symmetric about the edge (a window centred off the
    edge biases the fit by a few hundredths of a pixel) and a neighbouring edge is out of it. `measurement` is
    "model" (step), "peak" (baseline) or "ridge" (step or line, per chain).

    `calibrated`: (p for the band, p for the narrow band, noise) of this picture, when the caller has them already
    (the calibration is a third of the cost). `wanted`: a function of the positions after the first pass giving,
    per point, whether the caller needs it; a chain with no wanted point is left after the first pass, its points
    not significant and not kept (on video: an edge that is tracked already)."""
    xy, normal = chains.xy, chains.normal
    if not len(xy):
        z = np.zeros(0)
        return Refined([], xy, z, z, z.astype(bool), z, z.astype(bool), z.astype(bool))
    if calibrated is None:
        noise = estimate_noise(luma)
        p = replace(p, t_floor=p.t_min)
        p2 = _calibrated(luma, replace(p, radius=p.radius2), measurement, noise)
        p = _calibrated(luma, p, measurement, noise)
    else:
        p, p2, noise = calibrated
    m, w, t, sig, line = _measure(luma, xy, normal, chains.offsets, p, measurement, noise)
    d = np.clip(solve_offsets(m, w, chains.offsets, p), -p.radius, p.radius)
    total_m = m
    idx, offs = np.arange(len(xy)), chains.offsets
    if wanted is not None and p.passes > 1:
        need = np.asarray(wanted(xy + d[:, None] * normal), bool)
        spans = [(a, b) for a, b in zip(offs[:-1], offs[1:]) if need[a:b].any()]
        idx = np.concatenate([np.arange(a, b) for a, b in spans]) if spans else np.zeros(0, np.int64)
        offs = np.concatenate([[0], np.cumsum([b - a for a, b in spans])]).astype(np.int64)
        left = np.ones(len(xy), bool)
        left[idx] = False
        sig = sig & ~left
    if len(idx):
        for _ in range(p.passes - 1):
            ms, ws, ts, sigs, lines = _measure(luma, xy[idx] + d[idx, None] * normal[idx], normal[idx], offs, p2,
                                               measurement, noise)
            d[idx] += np.clip(solve_offsets(ms, ws, offs, p2), -p.radius2, p.radius2)
            total_m[idx] += ms
            t[idx], sig[idx], line[idx] = ts, sigs, lines
    out = xy + d[:, None] * normal
    kept = np.zeros(len(xy), bool)
    polylines = []
    for a, b in zip(chains.offsets[:-1], chains.offsets[1:]):
        s = sig[a:b]
        if not s.any():
            continue
        # full convolution, cut to the chain: "same" returns the longer of the two lengths, and on a chain shorter
        # than the box the run would reach into the next chain
        g = p.support_gap
        near = np.convolve(s.astype(float), np.ones(2 * g + 1))[g:g + b - a] > 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], near.astype(int), [0]])))
        for i0, i1 in zip(edges[0::2], edges[1::2]):
            # a run needs length and most of its points measured: scattered chance hits are not an edge
            if i1 - i0 >= p.min_points and s[i0:i1].mean() >= p.min_support:
                kept[a + i0:a + i1] = True
                polylines.append(out[a + i0:a + i1])
    return Refined(polylines, out, d, total_m, sig, t, kept, line)


def rasterize(polylines: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """The polylines as one-pixel lines (bool mask), for scoring against the same matching as raster arms."""
    mask = np.zeros((height, width), np.uint8)
    shift = 4
    for pl in polylines:
        pts = np.round((pl - 0.5) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], False, 1, 1, cv2.LINE_8, shift)
    return mask > 0
