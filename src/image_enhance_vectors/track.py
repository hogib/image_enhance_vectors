"""Vectors carried between video frames (M2b, step 2): the picture's motion fitted from the vectors, and the tracker.

A control point measured in the next frame gives one number: how far its edge has moved along the normal (along the
edge nothing is observable: the aperture problem). One point says little about the motion; a few thousand, with
normals in all directions, fix a similarity (shift, rotation, zoom) by least squares:

    n_i · (D (x_i − c) + t) = m_i,   D = [[a, −r], [r, a]]

linear in (a, r, t). Points on things that do not follow the picture's motion (snow, a chance fit) are outliers:
Tukey's biweight on the residual, with the scale from the residuals themselves.

The fit is of the *change* against a predicted motion: the measurement band is a few pixels, so a large motion has
to be predicted (the previous frame's motion) and only its change measured. Measuring and fitting are repeated
from the improved motion until the correction is small.

The tracker (class Tracker) keeps the refined chains from frame to frame:

- *Move:* every point by the fitted motion.
- *Grow:* each chain end is tried a few points further along its tangent (an edge entering the picture, or one the
  detector found only part of). A tried point is on probation: it must be significant in two frames in a row
  before it is shown, and is dropped at its first miss until then (one chance fit per few hundred tries a frame
  would otherwise add up to a visible share of false points within a second).
- *Measure and solve:* one pass in the narrow band, then the stills' least squares with one more term: each point is
  held to its moved position with the weight its history gives it (a Kalman filter in information form, per point,
  in the solve's relative weight units: information = this frame's weight + the prior; the prior of the next frame
  is that information after a drift allowance, capped so that a measurement always counts).
- *Deaths:* a point not significant for more than `max_miss` frames in a row, or out of the picture, is dropped;
  chains are cut there.
- *Births:* every `keyframe` frames the detector and the full refinement run as on a still; the parts of their
  chains with no tracked point nearby are added and shown, on probation: a new point that is not significant
  in the next frame is dropped at once (a chance chain is shown for one frame, as without tracking, not for
  max_miss more).
  Thresholds are calibrated on those frames only.
- *Fallback:* if the motion cannot be fitted or too few points follow it, the state is replaced by this frame's
  detection.

Coordinates as everywhere: points (x, y) in pixels; a motion is (M, b) with x' = M x + b.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import detect, refine, vectorize

Motion = tuple[np.ndarray, np.ndarray]
IDENTITY: Motion = (np.eye(2), np.zeros(2))


@dataclass(frozen=True)
class Fit:
    motion: Motion       # the fitted change (or the whole motion, from estimate_motion)
    ok: bool             # enough points, in enough directions
    used: int            # points with a measurement
    inliers: int         # of those, with a weight above half
    rms: float           # weighted rms residual along the normals, px


def compose(second: Motion, first: Motion) -> Motion:
    """The motion `first`, then `second`."""
    return second[0] @ first[0], second[0] @ first[1] + second[1]


def apply(motion: Motion, xy: np.ndarray) -> np.ndarray:
    return xy @ motion[0].T + motion[1]


def rotate_normals(motion: Motion, normal: np.ndarray) -> np.ndarray:
    """Normals moved with the picture (a similarity keeps angles: the rotation part of M)."""
    return normal @ (motion[0] / np.sqrt(np.linalg.det(motion[0]))).T


def fit_similarity(xy: np.ndarray, normal: np.ndarray, offset: np.ndarray, weight: np.ndarray, centre: np.ndarray,
                   irls: int = 8, min_points: int = 12, floor: float = 0.05) -> Fit:
    """The similarity whose displacement, projected on each normal, is the measured offset (weight 0: no measurement).

    `floor` is the smallest residual scale, px: measurements are not better than that, and without it a perfect
    majority would reject everything else by ever finer margins."""
    sel = weight > 0
    n = int(sel.sum())
    bad = Fit(IDENTITY, False, n, 0, float("nan"))
    if n < min_points:
        return bad
    q = xy[sel] - centre
    scale = max(float(np.abs(q).max()), 1.0)   # a and r in px of displacement at the far points: well conditioned
    q = q / scale
    nx, ny = normal[sel, 0], normal[sel, 1]
    A = np.column_stack([nx * q[:, 0] + ny * q[:, 1], -nx * q[:, 1] + ny * q[:, 0], nx, ny])
    m, w0 = offset[sel], weight[sel]
    w, sol, res, robust = w0, np.zeros(4), m, np.ones(n)
    for _ in range(irls + 1):
        sw = np.sqrt(w)
        sol, _, rank, sv = np.linalg.lstsq(A * sw[:, None], m * sw, rcond=None)
        if rank < 4 or sv[-1] < 1e-6 * sv[0]:
            return bad   # all normals in one direction, or all points in one place
        res = m - A @ sol
        s = max(1.4826 * float(np.median(np.abs(res))), floor)
        u = np.clip(res / (4.685 * s), -1, 1)
        robust = (1 - u * u) ** 2
        w = w0 * robust
    a, r, tx, ty = sol
    D = np.array([[a, -r], [r, a]]) / scale
    M = np.eye(2) + D
    b = np.array([tx, ty]) - D @ centre
    inliers = int((robust > 0.5).sum())
    rms = float(np.sqrt((w * res * res).sum() / max(w.sum(), 1e-12)))
    return Fit((M, b), inliers >= min_points, n, inliers, rms)


def estimate_motion(luma: np.ndarray, xy: np.ndarray, normal: np.ndarray, offsets: np.ndarray,
                    p: refine.Params = refine.Params(), measurement: str = "ridge", predicted: Motion = IDENTITY,
                    rounds: int = 4, tol: float = 0.02,
                    calibrated: tuple[refine.Params, float] | None = None) -> Fit:
    """The motion from the previous frame to this one (`luma`), from the previous frame's control points.

    `xy`, `normal`, `offsets`: the previous frame's refined points, as chains. `predicted`: where to start (the
    motion before this one); the true motion must be within about the band `p.radius` of it at most points.
    Stops when a round moves no point of the picture by more than `tol` px. `calibrated`: p with this video's
    thresholds and the noise level, if the caller has them (the tracker calibrates on detection frames only)."""
    h, w = luma.shape
    centre = np.array([w / 2.0, h / 2.0])
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]])
    if calibrated is None:
        noise = refine.estimate_noise(luma)
        pc = refine._calibrated(luma, replace(p, t_floor=p.t_min), measurement, noise)
    else:
        pc, noise = calibrated
    margin = p.radius + p.window + 1
    motion = predicted
    fit = Fit(motion, False, 0, 0, float("nan"))
    for _ in range(rounds):
        pos = apply(motion, xy)
        nrm = rotate_normals(motion, normal)
        m, wt, _, sig, _ = refine._measure(luma, pos, nrm, offsets, pc, measurement, noise)
        inside = ((pos[:, 0] >= margin) & (pos[:, 0] < w - margin) & (pos[:, 1] >= margin) & (pos[:, 1] < h - margin))
        step = fit_similarity(pos, nrm, m, np.where(sig & inside, wt, 0.0), centre)
        if not step.ok:
            return replace(step, motion=motion, ok=False)
        motion = compose(step.motion, motion)
        fit = replace(step, motion=motion)
        if np.abs(apply(step.motion, corners) - corners).max() < tol:
            break
    return fit


@dataclass(frozen=True)
class TrackParams:
    keyframe: int = 5         # the detector runs every this many frames (1: every frame)
    drift: float = 0.5        # what a point's history loses per frame: added to 1 / information (relative units,
                              # 1 = the median weight of a significant measurement)
    prior_max: float = 3.0    # the history never weighs more than this: a measurement always counts
    max_miss: int = 3         # frames in a row a point may be insignificant before it is dropped
    grow: int = 2             # points tried beyond each chain end per frame
    cover: float = 1.5        # px: a detected or grown point this close to a tracked one is already tracked
    min_share: float = 0.4    # of the tracked points must follow the fitted motion, or the state is replaced
    spacing: float = 2.0      # control point spacing, px (as vectorize.control_points)
    border: float = 3.0       # px: points closer to the picture's edge are dropped
    motion_stride: int = 3    # the motion is fitted from every this-many-th point of each chain: it has four
                              # parameters and thousands of points, and its fit is most of a tracked frame's cost
    same: float = 0.75        # px: two detected chains this close are one edge found twice (a thin line's two
                              # sides both land on its centreline); the shorter one's points there are not added
    calibrate: int = 30       # frames between calibrations of the thresholds: they follow the picture's noise and
                              # texture, not its edges, and one costs as much as a tracked frame. It starts on the
                              # frame after a detector frame and takes one part per frame (the noise level, then
                              # each threshold), so no frame carries all of it.
    motion_tol: float = 1.0   # px: the motion is fitted again on a frame only while a round still moves a corner
                              # of the picture by more than this. One round is exact to a few hundredths of a
                              # pixel when the prediction is within the band; each point's own update takes the rest.
    mask_margin: float = 0.5  # px: detected edge pixels within the band radius + this of a tracked point are that
                              # point's edge and are not traced or refined again (negative: all are)


def _normals(xy: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Unit normals from the chains' own geometry (the convention of vectorize.control_points)."""
    out = np.zeros_like(xy)
    for a, b in zip(offsets[:-1], offsets[1:]):
        t = np.gradient(xy[a:b], axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        out[a:b] = np.column_stack([-t[:, 1], t[:, 0]])
    return out


def _runs(mask: np.ndarray, offsets: np.ndarray, min_points: int) -> list[tuple[int, int]]:
    """Maximal runs of True within each chain, at least min_points long, as (start, end) index pairs."""
    out = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], mask[a:b].astype(np.int8), [0]])))
        out += [(a + i0, a + i1) for i0, i1 in zip(edges[0::2], edges[1::2]) if i1 - i0 >= min_points]
    return out


class Tracker:
    """One arm's state over a clip. step() takes the frames in order and returns the frame's polylines."""

    def __init__(self, s: int, sigma: float, low: float, measurement: str = "ridge",
                 tp: TrackParams = TrackParams(), p: refine.Params | None = None, detector=None):
        """`detector`: what proposes edges at 1/s (detect.py); Canny at (s, sigma, low) when not given."""
        self.s, self.sigma, self.low, self.measurement, self.tp = s, sigma, low, measurement, tp
        self.detector = detect.Canny(s, sigma, low) if detector is None else detector
        if self.detector.scale != s:
            raise ValueError(f"the detector works at 1/{self.detector.scale}, the tracker at 1/{s}")
        self.p = refine.Params(radius=s + 1.0) if p is None else p
        self.t = 0
        self.motion: Motion = IDENTITY
        self.cal: tuple[refine.Params, refine.Params, float] | None = None   # band, narrow band, noise
        self.cal_t = 0                                                         # the frame it is from
        self._cal_parts: list[tuple[int, str]] = []                            # of a calibration under way
        self.stats: dict = {}
        self._clear()

    def _clear(self) -> None:
        self._set(np.zeros((0, 2)), np.array([0]), np.zeros(0), np.zeros(0, int), np.zeros(0, int))

    def _set(self, xy: np.ndarray, offsets: np.ndarray, info: np.ndarray, miss: np.ndarray, age: np.ndarray) -> None:
        # age: frames the point has been significant in; 2 and more: established (may miss up to max_miss frames);
        # 1: shown, on probation (a detector's birth starts here); 0 and −1: a grown point, not shown yet
        self.xy, self.offsets, self.info, self.miss, self.age = xy, offsets, info, miss, age
        self.normal = _normals(xy, offsets)

    def _take(self, runs: list[tuple[int, int]], xy: np.ndarray, info: np.ndarray, miss: np.ndarray,
              age: np.ndarray) -> None:
        """The state becomes these runs of the given arrays, each run a chain."""
        if not runs:
            self._clear()
            return
        idx = np.concatenate([np.arange(a, b) for a, b in runs])
        self._set(xy[idx], np.concatenate([[0], np.cumsum([b - a for a, b in runs])]), info[idx], miss[idx], age[idx])

    def _calibrate(self, luma: np.ndarray) -> None:
        noise = refine.estimate_noise(luma)
        base = replace(self.p, t_floor=self.p.t_min)
        self.cal = (refine._calibrated(luma, base, self.measurement, noise),
                    refine._calibrated(luma, replace(base, radius=base.radius2), self.measurement, noise), noise)
        self.cal_t = self.t
        self._cal_parts = []

    def _calibrate_start(self) -> None:
        kinds = ("model", "line") if self.measurement == "ridge" else (self.measurement,)
        self._cal_parts = [(-1, "noise")] + [(band, kind) for band in (0, 1) for kind in kinds]
        self.cal_t = self.t

    def _calibrate_part(self, luma: np.ndarray) -> None:
        """One part of a calibration under way, on this frame: the noise level, or one threshold of one band."""
        band, kind = self._cal_parts.pop(0)
        pc, pn, noise = self.cal
        if kind == "noise":
            self.cal = (pc, pn, refine.estimate_noise(luma))
            return
        base = replace(self.p, t_floor=self.p.t_min)
        if band == 1:
            base = replace(base, radius=base.radius2)
        t = refine.null_threshold(luma, replace(base, t_min=base.t_floor, t_line=base.t_floor), kind, noise)
        new = replace((pc, pn)[band], **{"t_line" if kind == "line" else "t_min": t})
        self.cal = (new, pn, noise) if band == 0 else (pc, new, noise)

    def _grow(self, w: int, h: int) -> None:
        """Tries tp.grow points beyond each chain end, along its tangent; they start hidden, on probation."""
        tp = self.tp
        if not tp.grow or not len(self.xy):
            return
        tree = cKDTree(self.xy)
        xs, infos, misses, ages, offsets = [], [], [], [], [0]
        steps = tp.spacing * np.arange(1, tp.grow + 1)[:, None]
        for a, b in zip(self.offsets[:-1], self.offsets[1:]):
            tangent = np.column_stack([self.normal[[a, b - 1], 1], -self.normal[[a, b - 1], 0]])
            parts = []
            for end, sign in ((0, -1.0), (1, 1.0)):
                cand = self.xy[a if end == 0 else b - 1] + sign * steps * tangent[end]
                ok = ((cand[:, 0] >= tp.border) & (cand[:, 0] < w - tp.border) & (cand[:, 1] >= tp.border)
                      & (cand[:, 1] < h - tp.border))
                ok &= ~np.isfinite(tree.query(cand, k=1, distance_upper_bound=tp.cover)[0])
                n = int(np.argmin(ok)) if not ok.all() else len(ok)   # only up to the first one refused
                parts.append(cand[:n][::-1] if end == 0 else cand[:n])
            xs += [parts[0], self.xy[a:b], parts[1]]
            n0, n1 = len(parts[0]), len(parts[1])
            infos += [np.zeros(n0), self.info[a:b], np.zeros(n1)]
            misses += [np.zeros(n0, int), self.miss[a:b], np.zeros(n1, int)]
            ages += [np.full(n0, -1), self.age[a:b], np.full(n1, -1)]
            offsets.append(offsets[-1] + n0 + (b - a) + n1)
        self._set(np.concatenate(xs), np.array(offsets), np.concatenate(infos), np.concatenate(misses).astype(int),
                  np.concatenate(ages).astype(int))

    def _track(self, luma: np.ndarray, true_motion: Motion | None) -> bool:
        """Moves, grows, measures and solves the state on this frame. False: the state could not be followed."""
        tp, (pc, pn, noise) = self.tp, self.cal
        h, w = luma.shape
        n_before = len(self.xy)
        if true_motion is not None:
            motion = true_motion
        else:
            idx, offs = [], [0]
            for a, b in zip(self.offsets[:-1], self.offsets[1:]):
                idx.append(np.arange(a, b, tp.motion_stride))
                offs.append(offs[-1] + len(idx[-1]))
            idx = np.concatenate(idx)
            fit = estimate_motion(luma, self.xy[idx], self.normal[idx], np.array(offs), self.p, self.measurement,
                                  self.motion, tol=tp.motion_tol, calibrated=(pc, noise))
            self.stats.update(fit_inliers=fit.inliers, fit_rms=fit.rms)
            if not fit.ok or fit.inliers < tp.min_share * len(idx):
                return False
            motion = fit.motion
        self.motion = motion
        self.xy = apply(motion, self.xy)
        self.normal = rotate_normals(motion, self.normal)
        self._grow(w, h)
        m, wt, _, sig, _ = refine._measure(luma, self.xy, self.normal, self.offsets, pn, self.measurement, noise)
        prior = np.where(self.info > 0, 1.0 / (1.0 / np.maximum(self.info, 1e-12) + tp.drift), 0.0)
        prior = np.minimum(prior, tp.prior_max)
        d = np.clip(refine.solve_offsets(m, wt, self.offsets, pn, prior), -pn.radius, pn.radius)
        xy = self.xy + d[:, None] * self.normal
        miss = np.where(sig, 0, self.miss + 1)
        alive = np.where(self.age >= 2, miss <= tp.max_miss, sig)   # on probation: dropped at the first miss
        alive &= ((xy[:, 0] >= tp.border) & (xy[:, 0] < w - tp.border) & (xy[:, 1] >= tp.border)
                  & (xy[:, 1] < h - tp.border))
        self._take(_runs(alive, self.offsets, self.p.min_points), xy, wt + prior, miss, self.age + sig)
        return True

    def _respace(self) -> None:
        """Chains whose spacing has drifted (zoom) are sampled again at tp.spacing."""
        sp = self.tp.spacing
        xs, infos, misses, ages, offsets = [], [], [], [], [0]
        for a, b in zip(self.offsets[:-1], self.offsets[1:]):
            q = self.xy[a:b]
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
            mean = arc[-1] / (b - a - 1)
            if 0.75 * sp <= mean <= 1.33 * sp or arc[-1] < 2 * sp:
                xs.append(q), infos.append(self.info[a:b]), misses.append(self.miss[a:b]), ages.append(self.age[a:b])
            else:
                at = np.linspace(0.0, arc[-1], int(arc[-1] // sp) + 1)
                xs.append(np.column_stack([np.interp(at, arc, q[:, 0]), np.interp(at, arc, q[:, 1])]))
                infos.append(np.interp(at, arc, self.info[a:b]))
                misses.append(np.ceil(np.interp(at, arc, self.miss[a:b])).astype(int))
                ages.append(np.floor(np.interp(at, arc, self.age[a:b])).astype(int))
            offsets.append(offsets[-1] + len(xs[-1]))
        if xs:
            self._set(np.concatenate(xs), np.array(offsets), np.concatenate(infos), np.concatenate(misses),
                      np.concatenate(ages))

    def _detect(self, luma: np.ndarray, gray: np.ndarray) -> None:
        """The detector and the full refinement, as on a still; what is not tracked yet joins the state."""
        edges = self.detector(gray)
        if len(self.xy) and self.tp.mask_margin >= 0:
            # A coarse edge pixel lies within the band radius of its edge, and so of the tracked points on it.
            free = np.ones(edges.shape, np.uint8)
            ij = np.floor(self.xy / self.s).astype(np.int64)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < edges.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < edges.shape[0])
            free[ij[ok, 1], ij[ok, 0]] = 0
            edges &= cv2.distanceTransform(free, cv2.DIST_L2, 3) > (self.p.radius + self.tp.mask_margin) / self.s
        chains = vectorize.control_points(vectorize.trace_chains(edges), self.s)
        # The frame's calibration is the tracker's own (the same picture, the same bands), and a detected chain that
        # is tracked already from end to end is left after the first pass: together most of a detector frame's cost.
        tree = cKDTree(self.xy) if len(self.xy) else None
        untracked = None if tree is None else (
            lambda q: ~np.isfinite(tree.query(q, k=1, distance_upper_bound=self.tp.cover)[0]))
        r = refine.refine(luma, chains, self.p, self.measurement, calibrated=self.cal, wanted=untracked)
        new = r.kept.copy()
        if untracked is not None and len(r.xy):
            new &= untracked(r.xy)
        # an edge found twice: the longer chain keeps it
        taken = np.zeros((0, 2))
        for a, b in sorted(_runs(new, chains.offsets, self.p.min_points), key=lambda ab: ab[0] - ab[1]):
            if len(taken):
                new[a:b] &= ~np.isfinite(cKDTree(taken).query(r.xy[a:b], k=1, distance_upper_bound=self.tp.same)[0])
            taken = np.concatenate([taken, r.xy[a:b][new[a:b]]])
        runs = []
        for a, b in _runs(new, chains.offsets, self.p.min_points):
            # one kept point more on each side, so the new piece meets the tracked chain it continues
            lo = a - 1 if a > 0 and r.kept[a - 1] and not np.any(chains.offsets == a) else a
            hi = b + 1 if b < len(new) and r.kept[b] and not np.any(chains.offsets == b) else b
            runs.append((lo, hi))
        self.stats["born"] = int(sum(b - a for a, b in runs))
        if not runs:
            return
        idx = np.concatenate([np.arange(a, b) for a, b in runs])
        offs = len(self.xy) + np.cumsum([b - a for a, b in runs])
        self._set(np.concatenate([self.xy, r.xy[idx]]), np.concatenate([self.offsets, offs]),
                  np.concatenate([self.info, r.significant[idx].astype(float)]),
                  np.concatenate([self.miss, np.zeros(len(idx), int)]),
                  np.concatenate([self.age, np.ones(len(idx), int)]))

    def step(self, luma: np.ndarray, gray: np.ndarray, true_motion: Motion | None = None) -> list[np.ndarray]:
        """`luma`: this frame's raw linear luma (measured on); `gray`: the detector's input at full resolution
        (grey for Canny; grey or BGR for a CNN);
        `true_motion`: the motion from the previous frame, to use in place of the fitted one (the oracle arm)."""
        tp = self.tp
        key = self.t % tp.keyframe == 0 or not len(self.xy) or self.cal is None
        self.stats = {"keyframe": False, "reset": False, "born": 0, "calibrated": False}
        if self.cal is None:
            self._calibrate(luma)
            self.stats["calibrated"] = True
        elif (not self._cal_parts and self.t - self.cal_t >= tp.calibrate
              and self.t % tp.keyframe == 1 % tp.keyframe):
            self._calibrate_start()
            self.stats["calibrated"] = True
        if self._cal_parts:
            self._calibrate_part(luma)
        if len(self.xy) and self.t > 0:
            if not self._track(luma, true_motion):
                self._clear()
                self.motion = IDENTITY
                self.stats["reset"] = True
                key = True
        if key:
            self.stats["keyframe"] = True
            self._respace()
            self._detect(luma, gray)
        self.t += 1
        self.stats["points"] = len(self.xy)
        return [self.xy[a:b] for a, b in _runs(self.age >= 1, self.offsets, self.p.min_points)]
