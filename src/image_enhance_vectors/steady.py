"""Lines held steady through video and checked against the picture, for the redraw (plan, section 11, stages 4, 7).

Two faults of redrawing from each frame's own lines are what this module is for (seen on AQUALOC harbour 01,
2026-12-31): the lines change from frame to frame, so patches of the picture snap sharp and soft; and a line that
sits on something other than a brightness step (a thin streak, a soft ridge) makes the warp pinch a crease.

Each tracked line is a chain of points about `spacing` pixels apart. Every frame:
  1. move      all points by one similarity fitted (RANSAC) to corner features followed from the previous frame;
  2. measure   the brightness profile across the line at each point, averaged over neighbours along the line: the
               position of its steepest slope (the point is pulled part of the way there, across the line only;
               the offsets are smoothed along the line, the line itself is not fitted again), and the height of
               the step. A point's `weight` grows
               from 0 to 1 as the step grows from `h_min` to `h_full` grey levels, and is scaled down when the
               step is a small part of the profile's whole range (a streak or ridge: both sides alike) or is a
               slow ramp (wider than `w_sharp` pixels); a line lying along an older one is dropped;
  3. detect    on detector frames, lines fitted to the network's probability (redraw.lines_from_probability): a
               tracked line is supported if enough of it lies near a detected one; the stretches of detected lines
               that no tracked line covers become new tracked lines;
  4. fade      a line's `gain` rises by 1 / ramp per frame while it is supported and falls by as much while it is
               not (between detector frames support is the measured step alone); a line is dropped when its gain
               has fallen to 0, or when too little of it is left inside the picture.
The redraw's strength at a point is gain * weight, so a line fades in and out over `ramp` frames and never pops,
and where no step is measured nothing is pulled. Bridges are not tracked: the redraw uses measured lines only.

Position convention: (x, y) with pixel (i, j) centred at (j + 0.5, i + 0.5).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


@dataclass(frozen=True)
class SteadyParams:
    spacing: float = 2.0     # pixels between a line's points
    band: float = 3.0        # the steepest slope is looked for this far to each side
    reach: float = 6.0       # the profile is read this far to each side; plateaus are its outer 1.5 px
    pull: float = 0.5        # share of the measured offset a point moves each frame
    along: int = 5           # profiles averaged over this many neighbouring points
    h_min: float = 4.0       # step height (grey levels) at which the weight leaves 0
    h_full: float = 16.0     # and at which it reaches 1
    smooth: float = 0.6      # smoothing spline: rms distance allowed, pixels
    near: float = 3.0        # "the same edge": within this many pixels
    support: float = 0.6     # share of a line near a detected line for it to count as supported
    double: float = 0.7      # a line with this share of its points along an older line is dropped
    w_sharp: float = 6.0     # a step this wide or narrower (height over steepest slope, pixels) has full weight
    w_ramp: float = 10.0     # and one this wide has none: a slow ramp of brightness is not an edge
    weight_support: float = 0.15  # between detector frames: mean weight at or above this is support
    ramp: int = 5            # frames for a line to fade in or out
    min_points: int = 5      # shortest line kept or born
    features: int = 300      # corners followed for the motion


@dataclass
class Track:
    xy: np.ndarray                 # (N, 2)
    weight: np.ndarray             # (N,) in 0..1
    gain: float = 0.0
    age: int = 0
    ident: int = 0


def resample(line: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < spacing:
        return line[:1].astype(np.float64)
    at = np.linspace(0, s[-1], max(int(round(s[-1] / spacing)) + 1, 2))
    return np.stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])], axis=1)


def normals(xy: np.ndarray) -> np.ndarray:
    t = np.gradient(gaussian_filter1d(xy, 1.5, axis=0, mode="nearest"), axis=0) if len(xy) > 2 else \
        np.repeat(xy[-1:] - xy[:1], len(xy), axis=0)
    t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def measure(gray: np.ndarray, xy: np.ndarray, sp: SteadyParams) -> tuple[np.ndarray, np.ndarray]:
    """(offset along the normal to the steepest slope, weight) for each point of one line; `gray` is float32."""
    n = normals(xy)
    t = np.arange(-sp.reach, sp.reach + 0.01, 0.5)
    x = (xy[:, 0:1] + n[:, 0:1] * t[None, :] - 0.5).astype(np.float32)
    y = (xy[:, 1:2] + n[:, 1:2] * t[None, :] - 0.5).astype(np.float32)
    prof = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if len(xy) >= 3:
        prof = uniform_filter1d(prof, min(sp.along, len(xy)), axis=0, mode="nearest")
    height = prof[:, t >= sp.reach - 1.5].mean(axis=1) - prof[:, t <= -sp.reach + 1.5].mean(axis=1)
    span = np.maximum(prof.max(axis=1) - prof.min(axis=1), 1e-6)
    slope = np.diff(prof, axis=1) * np.sign(height)[:, None]     # positive where the profile goes the step's way
    mid = (t[:-1] + t[1:]) / 2
    slope[:, np.abs(mid) > sp.band] = -np.inf
    k = np.argmax(slope, axis=1)
    rows = np.arange(len(xy))
    k = np.clip(k, 1, slope.shape[1] - 2)
    a, b, c = slope[rows, k - 1], slope[rows, k], slope[rows, k + 1]
    ok = np.isfinite(a) & np.isfinite(c) & (a - 2 * b + c < 0)
    frac = np.where(ok, 0.5 * (a - c) / np.where(ok, a - 2 * b + c, 1.0), 0.0)
    offset = mid[k] + np.clip(frac, -0.5, 0.5) * 0.5
    weight = np.clip((np.abs(height) - sp.h_min) / (sp.h_full - sp.h_min), 0, 1)
    weight = weight * np.clip(2 * np.abs(height) / span, 0, 1)   # a step is at least half of what the profile spans
    width = np.abs(height) / np.maximum(slope[rows, k], 1e-6) * 0.5   # slope is per half pixel
    weight = weight * np.clip((sp.w_ramp - width) / (sp.w_ramp - sp.w_sharp), 0, 1)
    if len(xy) >= 3:
        weight = gaussian_filter1d(weight, 2.0, mode="nearest")
        offset = gaussian_filter1d(np.where(weight > 0, offset, 0.0), 2.0, mode="nearest")
    return offset, weight


def _near_map(lines: list[np.ndarray], w: int, h: int) -> np.ndarray:
    """Distance (pixels) from each pixel to the nearest of the lines."""
    canvas = np.full((h, w), 255, np.uint8)
    pts = [np.round((p - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2) for p in lines if len(p) >= 2]
    if pts:
        cv2.polylines(canvas, pts, False, 0, 1, cv2.LINE_8, shift=4)
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3)


def _at(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    j = np.clip(np.floor(xy[:, 0]).astype(int), 0, m.shape[1] - 1)
    i = np.clip(np.floor(xy[:, 1]).astype(int), 0, m.shape[0] - 1)
    return m[i, j]


class Steady:
    """The tracked lines of a video. Call `step` once per frame, in order."""

    def __init__(self, sp: SteadyParams = SteadyParams()):
        self.sp = sp
        self.tracks: list[Track] = []
        self.prev: np.ndarray | None = None
        self.next_id = 0
        self.stats: dict = {}

    def _move(self, gray: np.ndarray) -> None:
        self.stats["motion"] = "none"
        if self.prev is None or not self.tracks:
            return
        corners = cv2.goodFeaturesToTrack(self.prev, self.sp.features, 0.01, 8)
        if corners is None or len(corners) < 6:
            return
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, corners, None, winSize=(21, 21), maxLevel=3)
        good = status.ravel() == 1
        if good.sum() < 6:
            return
        m, inl = cv2.estimateAffinePartial2D(corners[good], moved[good], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5)
        if m is None:
            return
        self.stats["motion"] = f"{int(inl.sum())} of {int(good.sum())} corners"
        for tr in self.tracks:
            c = tr.xy - 0.5                      # the fit is in pixel indices
            tr.xy = c @ m[:, :2].T + m[:, 2] + 0.5

    def _without_doubles(self, tracks: list[Track], w: int, h: int) -> list[Track]:
        """Drops a line that runs along an older one for most of its length (two tracks of one edge)."""
        if len(tracks) < 2:
            return tracks
        order = sorted(range(len(tracks)), key=lambda k: (tracks[k].age, -tracks[k].ident))  # youngest first
        label = np.zeros((h, w), np.int32)
        thick = int(2 * self.sp.near) + 1
        for rank, k in enumerate(order, 1):          # older lines are drawn later and overwrite younger ones
            pts = np.round((tracks[k].xy - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(label, [pts], False, rank, thick, cv2.LINE_8, shift=4)
        keep = []
        for rank, k in enumerate(order, 1):
            if float((_at(label, tracks[k].xy) > rank).mean()) < self.sp.double:
                keep.append(k)
        return [tracks[k] for k in sorted(keep)]

    def _birth(self, line: np.ndarray, gray: np.ndarray) -> None:
        xy = resample(line, self.sp.spacing)
        if len(xy) < self.sp.min_points:
            return
        _, weight = measure(gray, xy, self.sp)
        self.tracks.append(Track(xy, weight, 0.0, 0, self.next_id))
        self.next_id += 1

    def step(self, frame_gray: np.ndarray, detected: list[np.ndarray] | None) -> list[Track]:
        """`frame_gray`: uint8 picture; `detected`: this frame's fitted lines, or None when the detector did not run."""
        sp = self.sp
        h, w = frame_gray.shape
        gray = frame_gray.astype(np.float32)
        self._move(frame_gray)
        kept = []
        for tr in self.tracks:
            inside = (tr.xy[:, 0] > 1) & (tr.xy[:, 0] < w - 1) & (tr.xy[:, 1] > 1) & (tr.xy[:, 1] < h - 1)
            if inside.sum() < sp.min_points:
                continue
            first, last = np.argmax(inside), len(inside) - np.argmax(inside[::-1])
            tr.xy = tr.xy[first:last]            # what left the picture at either end is cut
            offset, weight = measure(gray, tr.xy, sp)
            # points move only across the line, by the measured offset (smoothed along the line, zero where no
            # step is measured). The line is not fitted again: smoothing a curve every frame shrinks and rounds it
            # until it leaves its edge (seen 2026-12-31: ghost copies of an outline).
            tr.xy = tr.xy + normals(tr.xy) * (sp.pull * offset)[:, None]
            _, tr.weight = measure(gray, tr.xy, sp)
            kept.append(tr)
        self.tracks = self._without_doubles(kept, w, h)
        born = 0
        if detected is not None:
            near_detected = _near_map(detected, w, h)
            supported = [float((_at(near_detected, tr.xy) <= sp.near).mean()) >= sp.support for tr in self.tracks]
            near_tracked = _near_map([tr.xy for tr in self.tracks], w, h)
            before = len(self.tracks)
            for line in detected:
                pts = resample(line, 1.0)
                free = _at(near_tracked, pts) > sp.near
                edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
                for a, b in zip(edges[::2], edges[1::2]):
                    self._birth(pts[a:b], gray)
            born = len(self.tracks) - before
            supported += [True] * born
        else:
            supported = [float(tr.weight.mean()) >= sp.weight_support for tr in self.tracks]
        kept = []
        for tr, ok in zip(self.tracks, supported):
            tr.gain = float(np.clip(tr.gain + (1 if ok else -1) / sp.ramp, 0, 1))
            tr.age += 1
            if tr.gain > 0 or (ok and tr.age <= 1):
                kept.append(tr)
        self.stats.update(lines=len(kept), born=born, dropped=len(self.tracks) - len(kept),
                          points=int(sum(len(tr.xy) for tr in kept)))
        self.tracks = kept
        self.prev = frame_gray
        return self.tracks

    def canvas(self, w: int, h: int, ss: int = 3) -> np.ndarray:
        """Edge points for redraw.warp_to_edges, each with its strength gain * weight."""
        out = np.zeros((h * ss, w * ss), np.uint8)
        for tr in self.tracks:
            value = np.round(255 * tr.gain * tr.weight)
            pts = np.round((tr.xy * ss - 0.5) * 16).astype(np.int32)
            for a in range(len(pts) - 1):
                v = int(max(value[a], value[a + 1]))
                if v > 0:
                    cv2.line(out, tuple(pts[a]), tuple(pts[a + 1]), v, 1, cv2.LINE_8, shift=4)
        return out
