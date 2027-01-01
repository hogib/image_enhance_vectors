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
               tracked point is supported if enough of its neighbourhood along the line lies near a detected line;
               the stretches of detected lines that no tracked line covers join the end of a tracked line they
               continue, or become new tracked lines;
  4. fade      each point's `gain` rises by 1 / ramp per frame while it is supported and falls by as much while it
               is not (between detector frames support is the measured step, for points the detector confirmed
               when it last ran; a point it did not confirm keeps fading until it runs again. With `misses` above
               1 a point is let off that many - 1 detector runs in a row while a step is measured under it); ends
               whose gain has fallen to 0 are cut, and a line is dropped when nothing of it is left or too little is inside the picture.
The redraw's strength at a point is gain * weight, so lines fade in and out over `ramp` frames and never pop, and
where no step is measured nothing is pulled. The weight follows the measured one over a few frames, so the pull
does not change abruptly between frames. Bridges are not tracked: the redraw uses measured lines only.

Late results: the detector may hand over lines of a frame `age` frames back (it runs beside the frames, not in
their path). They are carried to the current frame by the motions fitted since (one similarity per frame, kept for
`remember` frames) and then used as above; from the next frame on the picture pulls them like any tracked point. A
tracked point that was outside the picture in the detector's frame was not looked at: that run neither confirms
it nor counts as a miss, and it is supported as between detector frames.

Position convention: (x, y) with pixel (i, j) centred at (j + 0.5, i + 0.5).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from . import native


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
    support: float = 0.6     # a point is supported if this share of its neighbourhood along the line is near a
                             # detected line
    support_points: int = 15 # that neighbourhood, in points
    weight_frames: float = 3.0   # the weight moves 1 / this of the way to the measured one each frame
    join_angle: float = 45.0 # a new stretch joins a line's end if it continues it within this many degrees
    double: float = 0.7      # a line with this share of its points along an older line is dropped
    w_sharp: float = 6.0     # a step this wide or narrower (height over steepest slope, pixels) has full weight
    w_ramp: float = 10.0     # and one this wide has none: a slow ramp of brightness is not an edge
    weight_support: float = 0.15  # between detector frames: weight (averaged over the neighbourhood) at or above
                                  # this is support
    confirmed: bool = True   # between detector frames only points the detector confirmed when it last ran are
                             # supported. Without it a line the detector no longer sees loses one step of its
                             # fade per detector frame and gains one on every frame between, and never goes
                             # (seabed set, 2027-01-01: 761 such points per frame against 75, detector every 5th)
    misses: int = 1          # detector runs in a row that must fail to confirm a point before it loses support
                             # (while a step is measured under it). 1: the first miss counts
    ramp: int = 5            # frames for a line to fade in or out
    min_points: int = 5      # shortest line kept or born
    features: int = 300      # corners followed for the motion
    nearness: str = "map"    # how "within `near` of a line" is decided where detector lines are handed over:
                             # "map", the distance from each pixel to the nearest pixel a line is drawn on (two
                             # distance transforms over the picture); "geometry", the distance from the point to
                             # the lines' segments (no picture-sized work; not the same numbers at the threshold)
    corners_every: int = 5   # corners for the motion are found afresh every this many frames; in between the
                             # ones followed into the last frame are followed on (those that fitted the motion),
                             # and found afresh sooner if fewer than half of those found are left. 1: every frame
    doubles_every: int = 5   # lines lying along an older line are looked for every this many frames, and always
                             # on the frame after new lines were born or joined. 1: every frame
    motion_scale: int = 2    # the motion is fitted on the picture at 1 / this size (2: a quarter of the pixels;
                             # the following window and pyramid shrink with it); the fit is carried back to full
                             # size. On the Pi 4 the estimate takes 34 ms at 1 and 9 at 2 (2027-01-01)


@dataclass
class Track:
    xy: np.ndarray                 # (N, 2)
    weight: np.ndarray             # (N,) in 0..1: how much of a step is under each point (followed slowly)
    gain: np.ndarray               # (N,) in 0..1: each point's fade
    age: int = 0
    ident: int = 0
    sup: np.ndarray | None = None  # within a step: which points are supported
    missed: np.ndarray | None = None   # (N,) detector runs in a row that did not confirm each point (None: 0)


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
    offset, weight = _step_under(prof, t, sp)
    if len(xy) >= 3:
        weight = gaussian_filter1d(weight, 2.0, mode="nearest")
        offset = gaussian_filter1d(np.where(weight > 0, offset, 0.0), 2.0, mode="nearest")
    return offset, weight


def _step_under(prof: np.ndarray, t: np.ndarray, sp: SteadyParams) -> tuple[np.ndarray, np.ndarray]:
    """From profiles across a line (one row per point, sampled at `t`): where the steepest slope is, and the
    weight of the step, point by point (before any smoothing along the line)."""
    height = prof[:, t >= sp.reach - 1.5].mean(axis=1) - prof[:, t <= -sp.reach + 1.5].mean(axis=1)
    span = np.maximum(prof.max(axis=1) - prof.min(axis=1), 1e-6)
    slope = np.diff(prof, axis=1) * np.sign(height)[:, None]     # positive where the profile goes the step's way
    mid = (t[:-1] + t[1:]) / 2
    slope[:, np.abs(mid) > sp.band] = -np.inf
    k = np.argmax(slope, axis=1)
    rows = np.arange(len(prof))
    k = np.clip(k, 1, slope.shape[1] - 2)
    a, b, c = slope[rows, k - 1], slope[rows, k], slope[rows, k + 1]
    ok = np.isfinite(a) & np.isfinite(c) & (a - 2 * b + c < 0)
    frac = np.where(ok, 0.5 * (a - c) / np.where(ok, a - 2 * b + c, 1.0), 0.0)
    offset = mid[k] + np.clip(frac, -0.5, 0.5) * 0.5
    weight = np.clip((np.abs(height) - sp.h_min) / (sp.h_full - sp.h_min), 0, 1)
    weight = weight * np.clip(2 * np.abs(height) / span, 0, 1)   # a step is at least half of what the profile spans
    width = np.abs(height) / np.maximum(slope[rows, k], 1e-6) * 0.5   # slope is per half pixel
    weight = weight * np.clip((sp.w_ramp - width) / (sp.w_ramp - sp.w_sharp), 0, 1)
    return offset, weight


_PAD = 8    # points: no filter along a line reaches farther (the Gaussian of sigma 2 reaches 8)


def measure_all(gray: np.ndarray, lines: list[np.ndarray], sp: SteadyParams, impl: str | None = None,
                short: str = "python") -> list[tuple]:
    """`measure` for many lines in one pass: (offset, weight, normals) for each line, in order, the same numbers
    as line by line. The lines are laid end to end, each with its end values repeated `_PAD` times to either side
    (what the filters' "nearest" does at a line's ends), so one call of each filter serves them all and no line
    sees another. Lines too short for that layout are measured one by one ("python") or by the C function in the
    same call (`short="native"`, used where the detector's lines are handed over: the same steps, to rounding).

    `impl`: "python" (the arithmetic here, the reference), "native" (native/redraw.c, the same steps in C; the
    numbers agree to rounding), or None: native.choice()."""
    out: list = [None] * len(lines)
    every = short == "native" and (impl or native.choice()) == "native"
    long = [i for i, xy in enumerate(lines) if every or len(xy) >= max(sp.along, 3)]
    for i in set(range(len(lines))) - set(long):
        out[i] = (*measure(gray, lines[i], sp), normals(lines[i]))
    if not long:
        return out
    lens = np.array([len(lines[i]) for i in long])
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    offset, weight, n = measure_end_to_end(gray, np.concatenate([lines[i] for i in long]), lens, sp, impl)
    for i, a, m in zip(long, start, lens):
        out[i] = (offset[a:a + m], weight[a:a + m], n[a:a + m])
    return out


def measure_end_to_end(gray: np.ndarray, xy: np.ndarray, lens: np.ndarray, sp: SteadyParams,
                       impl: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`measure_all` for lines already laid end to end (`lens` points each, every line at least max(along, 3)
    points): offset, weight and normals, end to end."""
    xy = xy.astype(np.float64)
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    if (impl or native.choice()) == "native":
        return native.measure(gray, xy, lens, sp.reach, sp.band, sp.along, sp.h_min, sp.h_full, sp.w_sharp, sp.w_ramp)
    idx = np.arange(len(xy))
    first, last = np.repeat(start, lens), np.repeat(start + lens - 1, lens)
    of_padded = np.repeat(np.arange(len(lens)), lens + 2 * _PAD)
    take = np.clip(np.arange(len(of_padded)) - _PAD * (2 * of_padded + 1), start[of_padded], (start + lens - 1)[of_padded])
    back = idx + _PAD * (2 * np.repeat(np.arange(len(lens)), lens) + 1)
    along = lambda a, f: f(a[take])[back]          # a filter along each line, on all lines at once

    g = along(xy, lambda a: gaussian_filter1d(a, 1.5, axis=0, mode="nearest"))
    before, after = np.maximum(idx - 1, first), np.minimum(idx + 1, last)
    tan = (g[after] - g[before]) / (after - before).astype(np.float64)[:, None]    # np.gradient, line by line
    tan = tan / np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-9)[:, None]
    n = np.stack([-tan[:, 1], tan[:, 0]], axis=1)

    t = np.arange(-sp.reach, sp.reach + 0.01, 0.5)
    x = (xy[:, 0:1] + n[:, 0:1] * t[None, :] - 0.5).astype(np.float32)
    y = (xy[:, 1:2] + n[:, 1:2] * t[None, :] - 0.5).astype(np.float32)
    prof = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = along(prof, lambda a: uniform_filter1d(a, sp.along, axis=0, mode="nearest"))
    offset, weight = _step_under(prof, t, sp)
    smooth = lambda a: gaussian_filter1d(a, 2.0, mode="nearest")
    weight = along(weight, smooth)
    offset = along(np.where(weight > 0, offset, 0.0), smooth)
    return offset, weight, n


def mean_along(values: np.ndarray, lens: np.ndarray, size: int, impl: str | None = None) -> np.ndarray:
    """The mean over `size` neighbours along each of the lines laid end to end (a shorter line: over its length),
    end values repeated: uniform_filter1d line by line ("python"), or the same additions in C ("native")."""
    if (impl or native.choice()) == "native":
        return native.mean_along(values, lens, size)
    out, a = np.empty(len(values)), 0
    for m in lens:
        out[a:a + m] = uniform_filter1d(values[a:a + m].astype(np.float64), min(size, m), mode="nearest")
        a += m
    return out


def _true_span(mask: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For lines laid end to end: the positions of each line's first and last True (last < first: none)."""
    idx = np.arange(len(mask))
    return (np.minimum.reduceat(np.where(mask, idx, len(mask)), start),
            np.maximum.reduceat(np.where(mask, idx, -1), start))


def _near_map(lines: list[np.ndarray], w: int, h: int) -> np.ndarray:
    """Distance (pixels) from each pixel to the nearest of the lines."""
    canvas = np.full((h, w), 255, np.uint8)
    pts = [np.round((p - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2) for p in lines if len(p) >= 2]
    if pts:
        cv2.polylines(canvas, pts, False, 0, 1, cv2.LINE_8, shift=4)
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3)


def near_lines(points: np.ndarray, xy: np.ndarray, lens: np.ndarray, near: float, size: tuple,
               impl: str | None = None) -> np.ndarray:
    """Which of `points` lie within `near` pixels of the lines `xy` laid end to end (`lens` points each), by the
    distance to their segments. `size`: (w, h) of the picture. "python": every point against every segment;
    "native": the same arithmetic in C on segments sorted into cells, the same answers."""
    if (impl or native.choice()) == "native":
        return native.near_points(points, xy, lens, near, *size)
    out = np.zeros(len(points), bool)
    ends = np.cumsum(lens)[:-1]
    keep = np.ones(max(len(xy) - 1, 0), bool)
    keep[ends[(ends >= 1) & (ends <= len(keep))] - 1] = False          # no segment from one line to the next
    a, b = xy[:-1][keep], xy[1:][keep]
    if not len(a):
        return out
    ab = b - a
    den = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    for i in range(0, len(points), 256):
        p = points[i:i + 256, None, :]
        t = ((p[..., 0] - a[:, 0]) * ab[:, 0] + (p[..., 1] - a[:, 1]) * ab[:, 1]) / np.where(den > 0, den, 1.0)
        t = np.clip(np.where(den > 0, t, 0.0), 0.0, 1.0)
        dx, dy = p[..., 0] - (a[:, 0] + t * ab[:, 0]), p[..., 1] - (a[:, 1] + t * ab[:, 1])
        out[i:i + 256] = (dx * dx + dy * dy <= near * near).any(axis=1)
    return out


def free_stretches(detected: list[np.ndarray], near_tracked, sp: SteadyParams, impl: str | None = None,
                   size: tuple | None = None) -> list[np.ndarray]:
    """The stretches of the detected lines that no tracked line covers, as chains of points `spacing` apart, two
    points or more each. `near_tracked`: the distance to the nearest tracked line at every pixel; or the tracked
    lines themselves as (points end to end, point counts), with `size` = (w, h), for nearness by geometry.
    "python": the loop here; "native": the same arithmetic in C (native/redraw.c), the same numbers to the last
    bit."""
    if (impl or native.choice()) == "native":
        if not detected:
            return []
        xy, lens = native.free_stretches(np.concatenate(detected), np.array([len(line) for line in detected]),
                                         near_tracked, sp.near, sp.spacing, size)
        a = np.concatenate([[0], np.cumsum(lens)]).tolist()
        return [xy[i:j] for i, j in zip(a[:-1], a[1:])]
    stretches = []
    for line in detected:
        pts = resample(line, 1.0)
        if isinstance(near_tracked, tuple):
            free = ~near_lines(pts, *near_tracked, sp.near, size, "python")
        else:
            free = _at(near_tracked, pts) > sp.near
        edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            xy = resample(pts[a:b], sp.spacing)
            if len(xy) >= 2:
                stretches.append(xy)
    return stretches


def _at(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    j = np.clip(np.floor(xy[:, 0]).astype(int), 0, m.shape[1] - 1)
    i = np.clip(np.floor(xy[:, 1]).astype(int), 0, m.shape[0] - 1)
    return m[i, j]


class Steady:
    """The tracked lines of a video. Call `step` once per frame, in order."""

    def __init__(self, sp: SteadyParams = SteadyParams(), remember: int = 0, together: bool = True):
        """`remember`: the oldest detector result `step` will be given, in frames (0: always the current frame's).
        `together`: the per-frame bookkeeping is done on all lines at once, laid end to end (False: line by line,
        as first written and kept as the reference: the same numbers)."""
        self.together = together
        self.sp = sp
        self.motions: deque = deque(maxlen=max(int(remember), 1))   # pixel-index 2x3 per frame, newest last
        self.remember = int(remember)
        self.tracks: list[Track] = []
        self.prev: np.ndarray | None = None
        self._prev_small: tuple | None = None      # (a picture, the same at 1 / motion_scale)
        self.next_id = 0
        self._kept: tuple | None = None            # (the picture they lie in, corners followed into it, frames
                                                   # since they were found, how many were found)
        self._fresh = False                        # lines were born or joined in the last step
        self._since_doubles = 0
        self.stats: dict = {}

    def _motion(self, gray: np.ndarray) -> np.ndarray | None:
        """The similarity (2x3, pixel indices) from the previous frame to this one; None if it cannot be fitted."""
        s = self.sp.motion_scale
        prev, win, levels = self.prev, 21, 3
        if s > 1:
            small = lambda g: cv2.resize(g, (g.shape[1] // s, g.shape[0] // s), interpolation=cv2.INTER_AREA)
            if self._prev_small is None or self._prev_small[0] is not self.prev:
                self._prev_small = (self.prev, small(self.prev))
            prev, gray_full, gray = self._prev_small[1], gray, small(gray)
            self._prev_small = (gray_full, gray)          # the next frame's previous picture, already made small
            win, levels = 2 * int(round(21 / s)) // 2 + 1, max(3 - int(np.log2(s)), 1)
        else:
            gray_full = gray
        kept, self._kept, age, found = self._kept, None, 0, 0
        if kept is not None and kept[0] is self.prev and kept[2] < self.sp.corners_every \
                and 2 * len(kept[1]) >= kept[3]:
            corners, age, found = kept[1], kept[2], kept[3]       # followed into the previous frame: followed on
        else:
            corners = cv2.goodFeaturesToTrack(prev, self.sp.features, 0.01, 8)
            found = 0 if corners is None else len(corners)
        if corners is None or len(corners) < 6:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, corners, None, winSize=(win, win), maxLevel=levels)
        good = status.ravel() == 1
        if good.sum() < 6:
            return None
        m, inl = cv2.estimateAffinePartial2D(corners[good], moved[good], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5)
        if m is not None:
            if self.sp.corners_every > 1:                 # the corners that fitted, where they are in this frame
                on = moved[good][inl.ravel() == 1].reshape(-1, 1, 2)
                inside = ((on[:, 0, 0] >= 0) & (on[:, 0, 0] <= gray.shape[1] - 1) & (on[:, 0, 1] >= 0)
                          & (on[:, 0, 1] <= gray.shape[0] - 1))
                self._kept = (gray_full, np.ascontiguousarray(on[inside]), age + 1, found)
            self.stats["motion"] = f"{int(inl.sum())} of {int(good.sum())} corners"
            if s > 1:       # small index i is full index s i + (s - 1) / 2: the same motion in full-size indices
                c = (s - 1) / 2
                m = np.hstack([m[:, :2], (s * m[:, 2] + c - m[:, :2] @ [c, c])[:, None]])
        return m

    def _move(self, gray: np.ndarray) -> None:
        self.stats["motion"] = "none"
        if self.prev is None or not (self.tracks or self.remember):
            return
        m = self._motion(gray)
        if self.remember:
            self.motions.append(np.eye(2, 3) if m is None else m)
        if m is None:
            return
        for tr in self.tracks:
            c = tr.xy - 0.5                      # the fit is in pixel indices
            tr.xy = c @ m[:, :2].T + m[:, 2] + 0.5

    def _since(self, age: int) -> np.ndarray:
        """The motion (3x3, pixel indices) from the frame `age` frames back to the current one."""
        if age > len(self.motions):
            raise ValueError(f"a detector result {age} frames old, and the motions of {len(self.motions)} kept "
                             f"(remember={self.remember})")
        total = np.eye(3)
        for m in list(self.motions)[len(self.motions) - age:]:
            total = np.vstack([m, [0, 0, 1]]) @ total
        return total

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

    def _line_ends(self) -> dict:
        """For `_attach`: every tracked line's two end points and the unit directions pointing out of them."""
        n = len(self.tracks)
        ends = {"n": 0, "tip": np.zeros((n + 16, 2, 2)), "out": np.zeros((n + 16, 2, 2)), "ok": np.zeros(n + 16, bool)}
        for tr in self.tracks:
            self._note_ends(ends, ends["n"], tr)
        return ends

    @staticmethod
    def _note_ends(ends: dict, k: int, tr: Track) -> None:
        if k >= len(ends["ok"]):
            for key in ("tip", "out", "ok"):
                ends[key] = np.concatenate([ends[key], np.zeros_like(ends[key])])
        ends["n"] = max(ends["n"], k + 1)
        ends["ok"][k] = len(tr.xy) >= 3
        if len(tr.xy) >= 3:
            for e, (tip, inner) in enumerate(((tr.xy[0], tr.xy[2]), (tr.xy[-1], tr.xy[-3]))):   # first, last point
                out = tip - inner
                ends["tip"][k, e], ends["out"][k, e] = tip, out / (np.hypot(*out) + 1e-9)

    def _attach(self, xy: np.ndarray, weight: np.ndarray, ends: dict) -> bool:
        """Joins new points to the end of a tracked line they continue; False if there is none. Of the ends within
        reach that the stretch continues, the nearest; on a tie the first in the order of the lines, a line's
        first point before its last, the stretch as given before turned round."""
        sp = self.sp
        reach = sp.near + 2 * sp.spacing
        cosmin = np.cos(np.deg2rad(sp.join_angle))
        n = ends["n"]
        if n == 0:
            return False
        step = min(2, len(xy) - 1)
        start = np.stack([xy[0], xy[-1]])                            # the stretch as given, and turned round
        along = np.stack([xy[step] - xy[0], xy[-1 - step] - xy[-1]])
        along = along / (np.hypot(along[:, 0], along[:, 1]) + 1e-9)[:, None]
        tip, out = ends["tip"][:n, :, None, :], ends["out"][:n, :, None, :]       # (line, which end, 1, xy)
        gap = np.hypot(start[None, None, :, 0] - tip[..., 0], start[None, None, :, 1] - tip[..., 1])
        cos = out[..., 0] * along[None, None, :, 0] + out[..., 1] * along[None, None, :, 1]
        gap = np.where(ends["ok"][:n, None, None] & (gap <= reach) & (cos >= cosmin), gap, np.inf)
        k = int(np.argmin(gap))
        if not np.isfinite(gap.flat[k]):
            return False
        which, at_end, flip = k // 4, bool(k // 2 % 2), bool(k % 2)
        tr = self.tracks[which]
        q, qw = (xy[::-1], weight[::-1]) if flip else (xy, weight)
        zero, yes = np.zeros(len(q)), np.ones(len(q), bool)   # new points: no strength yet, supported (just seen)
        if at_end:
            tr.xy, tr.weight = np.vstack([tr.xy, q]), np.concatenate([tr.weight, qw])
            tr.gain, tr.sup = np.concatenate([tr.gain, zero]), np.concatenate([tr.sup, yes])
            if tr.missed is not None:
                tr.missed = np.concatenate([tr.missed, zero.astype(np.int32)])
        else:
            tr.xy, tr.weight = np.vstack([q[::-1], tr.xy]), np.concatenate([qw[::-1], tr.weight])
            tr.gain, tr.sup = np.concatenate([zero, tr.gain]), np.concatenate([yes, tr.sup])
            if tr.missed is not None:
                tr.missed = np.concatenate([zero.astype(np.int32), tr.missed])
        self._note_ends(ends, which, tr)
        return True

    def step(self, frame_gray: np.ndarray, detected: list[np.ndarray] | None, age: int = 0) -> list[Track]:
        """`frame_gray`: uint8 picture; `detected`: fitted lines handed over at this frame, or None when there are
        none; `age`: how many frames back the frame they were fitted to lies (0: this frame)."""
        sp = self.sp
        h, w = frame_gray.shape
        gray = frame_gray.astype(np.float32)
        self._move(frame_gray)
        if self.together and self.tracks:
            state = self._update_together(gray, w, h, self._doubles_due())
            if detected is None:
                return self._fade_together(state, frame_gray)
            return self._hand_over(state, frame_gray, gray, detected, age)
        kept = []
        for tr in self.tracks:
            inside = (tr.xy[:, 0] > 1) & (tr.xy[:, 0] < w - 1) & (tr.xy[:, 1] > 1) & (tr.xy[:, 1] < h - 1)
            if inside.sum() < sp.min_points:
                continue
            first, last = np.argmax(inside), len(inside) - np.argmax(inside[::-1])
            tr.xy, tr.weight, tr.gain = tr.xy[first:last], tr.weight[first:last], tr.gain[first:last]
            if tr.missed is not None:
                tr.missed = tr.missed[first:last]
            kept.append(tr)
        # points move only across the line, by the measured offset (smoothed along the line, zero where no
        # step is measured). The line is not fitted again: smoothing a curve every frame shrinks and rounds it
        # until it leaves its edge (seen 2026-12-31: ghost copies of an outline).
        for tr, (offset, _, across) in zip(kept, measure_all(gray, [tr.xy for tr in kept], sp)):
            tr.xy = tr.xy + across * (sp.pull * offset)[:, None]
        # the weight follows the measured one slowly: a pull that changes from frame to frame changes the
        # picture around the edge from frame to frame, and feature points live there (2027-01-01)
        for tr, (_, measured, _) in zip(kept, measure_all(gray, [tr.xy for tr in kept], sp)):
            tr.weight = tr.weight + (measured - tr.weight) / sp.weight_frames
        self.tracks = self._without_doubles(kept, w, h) if self._doubles_due() else kept
        return self._support_and_fade(frame_gray, gray, detected, age)

    def _doubles_due(self) -> bool:
        """Are doubles looked for in this step? (`doubles_every`.) Call once a step."""
        self._since_doubles += 1
        if self.sp.doubles_every <= 1 or self._fresh or self._since_doubles >= self.sp.doubles_every:
            self._since_doubles = 0
            return True
        return False

    def _update_together(self, gray: np.ndarray, w: int, h: int, doubles: bool = True) -> dict:
        """The first half of a step on all lines at once: points outside the picture cut, the pull to the measured
        step, the weight, doubles dropped. Returns the lines laid end to end."""
        sp, tracks = self.sp, self.tracks
        lens = np.array([len(tr.xy) for tr in tracks])
        xy = np.concatenate([tr.xy for tr in tracks])
        weight, gain = np.concatenate([tr.weight for tr in tracks]), np.concatenate([tr.gain for tr in tracks])
        missed = np.concatenate([tr.missed if tr.missed is not None else np.zeros(len(tr.xy), np.int32)
                                 for tr in tracks])

        def cut(keep_line, first, last):             # keep of each kept line its points first..last
            nonlocal tracks, lens, xy, weight, gain, missed
            idx, line = np.arange(len(xy)), np.repeat(np.arange(len(lens)), lens)
            keep = keep_line[line] & (idx >= first[line]) & (idx <= last[line])
            xy, weight, gain, missed = xy[keep], weight[keep], gain[keep], missed[keep]
            tracks = [tr for tr, k in zip(tracks, keep_line) if k]
            lens = (last - first + 1)[keep_line]

        start = np.concatenate([[0], np.cumsum(lens)[:-1]])
        inside = (xy[:, 0] > 1) & (xy[:, 0] < w - 1) & (xy[:, 1] > 1) & (xy[:, 1] < h - 1)
        first, last = _true_span(inside, start)
        cut(np.add.reduceat(inside.astype(np.intp), start) >= sp.min_points, first, last)
        if len(lens):
            if lens.min() >= max(sp.along, 3):
                measured = lambda: measure_end_to_end(gray, xy, lens, sp)
            else:
                def measured():
                    a = np.concatenate([[0], np.cumsum(lens)])
                    parts = measure_all(gray, [xy[i:j] for i, j in zip(a[:-1], a[1:])], sp)
                    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))
            offset, _, across = measured()
            xy = xy + across * (sp.pull * offset)[:, None]
            weight = weight + (measured()[1] - weight) / sp.weight_frames
        if doubles and len(lens) >= 2:               # _without_doubles, the look-up for all lines at once
            order = sorted(range(len(lens)), key=lambda k: (tracks[k].age, -tracks[k].ident))
            label = np.zeros((h, w), np.int32)
            pts = np.round((xy - 0.5) * 16).astype(np.int32)
            a = np.concatenate([[0], np.cumsum(lens)])
            rank = np.empty(len(lens), np.int64)
            for r, k in enumerate(order, 1):
                cv2.polylines(label, [pts[a[k]:a[k + 1]].reshape(-1, 1, 2)], False, r, int(2 * sp.near) + 1,
                              cv2.LINE_8, shift=4)
                rank[k] = r
            over = _at(label, xy) > np.repeat(rank, lens)
            share = np.add.reduceat(over.astype(np.intp), a[:-1]) / lens
            cut(share < sp.double, a[:-1], a[1:] - 1)
        return {"tracks": tracks, "lens": lens, "xy": xy, "weight": weight, "gain": gain, "missed": missed}

    @staticmethod
    def _apart(state: dict) -> list[Track]:
        """The lines laid end to end given back to their Track objects."""
        a = 0
        for tr, m in zip(state["tracks"], state["lens"].tolist()):
            tr.xy, tr.weight, tr.gain = state["xy"][a:a + m], state["weight"][a:a + m], state["gain"][a:a + m]
            tr.missed = state["missed"][a:a + m]
            a += m
        return state["tracks"]

    def _fade_together(self, state: dict, frame_gray: np.ndarray) -> list[Track]:
        """The second half of a step without detector lines, on all lines at once: support from the measured step,
        the fade, faded ends cut."""
        sp, lens = self.sp, state["lens"]
        sup = None
        if len(lens):
            sup = mean_along(state["weight"].astype(np.float64), lens, sp.support_points) >= sp.weight_support
            if sp.confirmed:
                sup &= state["missed"] < sp.misses
        return self._finish(state, sup, frame_gray, 0, 0)

    def _finish(self, state: dict, sup: np.ndarray | None, frame_gray: np.ndarray, born: int,
                joined: int) -> list[Track]:
        """The fade on all lines at once (`sup`: which points are supported), faded ends cut, short lines dropped."""
        sp, lens = self.sp, state["lens"]
        before = len(lens)
        if before:
            gain = np.clip(np.round(state["gain"] * sp.ramp) + np.where(sup, 1, -1), 0, sp.ramp) / sp.ramp
            start = np.concatenate([[0], np.cumsum(lens)[:-1]])
            first, last = _true_span(gain > 0, start)
            keep_line = last - first + 1 >= sp.min_points          # none alive: last < first
            idx, line = np.arange(len(gain)), np.repeat(np.arange(before), lens)
            keep = keep_line[line] & (idx >= first[line]) & (idx <= last[line])
            for tr in state["tracks"]:
                tr.age += 1
                tr.sup = None
            state = {"tracks": [tr for tr, k in zip(state["tracks"], keep_line) if k],
                     "lens": (last - first + 1)[keep_line], "xy": state["xy"][keep], "weight": state["weight"][keep],
                     "gain": gain[keep], "missed": state["missed"][keep]}
        kept = self._apart(state)
        self._fresh = born + joined > 0
        self.stats.update(lines=len(kept), born=born, joined=joined, dropped=before - len(kept),
                          points=int(state["lens"].sum()))
        self.tracks = kept
        self.prev = frame_gray
        return self.tracks

    def _hand_over(self, state: dict, frame_gray: np.ndarray, gray: np.ndarray, detected: list[np.ndarray],
                   age: int) -> list[Track]:
        """The second half of a step with detector lines, on the lines laid end to end: support from the detected
        lines, their free stretches joined or born, misses counted, the fade. The same numbers as
        `_support_and_fade`."""
        sp = self.sp
        h, w = frame_gray.shape
        lens, xy = state["lens"], state["xy"]
        seen = None
        if age > 0:
            since = self._since(age)
            detected = [(line - 0.5) @ since[:2, :2].T + since[:2, 2] + 0.5 for line in detected]
            back = np.linalg.inv(since)
        a = np.concatenate([[0], np.cumsum(lens)]).tolist()
        if sp.nearness == "geometry":
            at_detected = self._near_detected(xy, detected, w, h)
            stretches = free_stretches(detected, (xy, lens), sp, size=(w, h))
        else:
            at_detected = _at(_near_map(detected, w, h), xy) <= sp.near
            pts = np.round((xy - 0.5) * 16).astype(np.int32)
            canvas = np.full((h, w), 255, np.uint8)
            if len(lens):
                cv2.polylines(canvas, [pts[i:j].reshape(-1, 1, 2) for i, j in zip(a[:-1], a[1:]) if j - i >= 2],
                              False, 0, 1, cv2.LINE_8, shift=4)
            near_tracked = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)      # _near_map of the tracked lines
            stretches = free_stretches(detected, near_tracked, sp)
        sup = mean_along(at_detected.astype(np.float64), lens, sp.support_points) >= sp.support
        weights = [weight for _, weight, _ in measure_all(gray, stretches, sp, short="native")]
        if native.choice() == "native" and sp.min_points >= 3 and len(lens) and lens.min() >= 3:
            state, sup, born, joined = self._join_native(state, sup, stretches, weights, a)
        else:
            state, sup, born, joined = self._join_line_by_line(state, sup, stretches, weights)
        lens, xy, before = state["lens"], state["xy"], state["missed"]
        if age > 0:                              # was the point inside the picture the detector saw?
            then = (xy - 0.5) @ back[:2, :2].T + back[:2, 2] + 0.5
            seen = (then[:, 0] >= 0) & (then[:, 0] <= w) & (then[:, 1] >= 0) & (then[:, 1] <= h)
        missed = np.where(sup, 0, before + 1 if seen is None else np.where(seen, before + 1, before)).astype(np.int32)
        if len(lens) and (sp.misses > 1 or (seen is not None and not seen.all())):
            measured = mean_along(state["weight"].astype(np.float64), lens, sp.support_points) >= sp.weight_support
            if sp.misses > 1:
                sup = sup | ((missed < sp.misses) & measured)
            if seen is not None:                 # not looked at: supported as between detector frames
                sup = np.where(seen, sup, measured & ((missed < sp.misses) | (not sp.confirmed)))
        state["missed"] = missed
        return self._finish(state, sup, frame_gray, born, joined)

    def _near_detected(self, xy: np.ndarray, detected: list[np.ndarray], w: int, h: int) -> np.ndarray:
        """Which of the points `xy` lie within `near` of a detected line, by geometry."""
        if not detected:
            return np.zeros(len(xy), bool)
        return near_lines(xy, np.concatenate(detected), np.array([len(line) for line in detected]), self.sp.near,
                          (w, h))

    def _join_line_by_line(self, state: dict, sup: np.ndarray, stretches: list, weights: list):
        """The new stretches joined to the lines or born, by `_attach` on the Track objects (the reference)."""
        self.tracks = self._apart(state)
        a = 0
        for tr in self.tracks:
            tr.sup = sup[a:a + len(tr.xy)]
            a += len(tr.xy)
        born = joined = 0
        ends = self._line_ends()
        for xy, weight in zip(stretches, weights):
            if self._attach(xy, weight, ends):
                joined += 1
            elif len(xy) >= self.sp.min_points:
                self.tracks.append(Track(xy, weight, np.zeros(len(xy)), 0, self.next_id, np.ones(len(xy), bool),
                                         np.zeros(len(xy), np.int32)))
                self._note_ends(ends, len(self.tracks) - 1, self.tracks[-1])
                self.next_id += 1
                born += 1
        tracks = self.tracks
        if not tracks:
            return ({"tracks": [], "lens": np.zeros(0, np.intp), "xy": np.zeros((0, 2)), "weight": np.zeros(0),
                     "gain": np.zeros(0), "missed": np.zeros(0, np.int32)}, np.zeros(0, bool), born, joined)
        cat = lambda name: np.concatenate([getattr(tr, name) for tr in tracks])
        return ({"tracks": tracks, "lens": np.array([len(tr.xy) for tr in tracks]), "xy": cat("xy"),
                 "weight": cat("weight"), "gain": cat("gain"), "missed": cat("missed")}, cat("sup"), born, joined)

    def _join_native(self, state: dict, sup: np.ndarray, stretches: list, weights: list, a: list):
        """The same by redraw_join: the choices are made in C on the lines' end points, and each line is put
        together once."""
        sp, tracks, lens, xy = self.sp, list(state["tracks"]), state["lens"], state["xy"]
        if not stretches:
            return state, sup, 0, 0
        first, last = np.array(a[:-1]), np.array(a[1:])
        head, tail = xy[first[:, None] + np.arange(3)], xy[last[:, None] + np.arange(-3, 0)]
        which, flags = native.join(head, tail, np.concatenate(stretches), np.array([len(s) for s in stretches]),
                                   sp.near + 2 * sp.spacing, float(np.cos(np.deg2rad(sp.join_angle))), sp.min_points)
        which, flags = which.tolist(), flags.tolist()
        born = sum(1 for f in flags if f & 4)
        joined = sum(1 for k, f in zip(which, flags) if k >= 0 and not f & 4)
        if not born and not joined:
            return state, sup, 0, 0
        n = len(tracks)
        front, back, base = [[] for _ in range(n + born)], [[] for _ in range(n + born)], [None] * (n + born)
        for i, (k, f) in enumerate(zip(which, flags)):
            if k < 0:
                continue
            q, qw = (stretches[i][::-1], weights[i][::-1]) if f & 1 else (stretches[i], weights[i])
            if f & 4:
                base[k] = (q, qw)
                tracks.append(Track(q, qw, np.zeros(len(q)), 0, self.next_id, None, None))
                self.next_id += 1
            elif f & 2:
                back[k].append((q, qw))
            else:
                front[k].append((q[::-1], qw[::-1]))
        parts = {"xy": [], "weight": [], "gain": [], "missed": [], "sup": []}
        new_lens = []
        def add(pxy, weight, gain=None, missed=None, s=None):
            m = len(pxy)
            parts["xy"].append(pxy), parts["weight"].append(weight)
            parts["gain"].append(np.zeros(m) if gain is None else gain)          # new points: no strength yet,
            parts["missed"].append(np.zeros(m, np.int32) if missed is None else missed)
            parts["sup"].append(np.ones(m, bool) if s is None else s)            # supported (just seen)
            return m
        for k in range(n + born):
            m = sum(add(*piece) for piece in front[k][::-1])
            if k < n:
                i, j = a[k], a[k + 1]
                m += add(xy[i:j], state["weight"][i:j], state["gain"][i:j], state["missed"][i:j], sup[i:j])
            else:
                m += add(*base[k])
            m += sum(add(*piece) for piece in back[k])
            new_lens.append(m)
        out = {name: np.concatenate(v) for name, v in parts.items()}
        return ({"tracks": tracks, "lens": np.array(new_lens), "xy": out["xy"], "weight": out["weight"],
                 "gain": out["gain"], "missed": out["missed"]}, out["sup"], born, joined)

    def _support_and_fade(self, frame_gray: np.ndarray, gray: np.ndarray, detected: list[np.ndarray] | None,
                          age: int) -> list[Track]:
        """The second half of a step, line by line: support (from the detector's lines if there are any), new
        lines and joins, the fade."""
        sp = self.sp
        h, w = frame_gray.shape
        born = joined = 0
        size = lambda tr: min(sp.support_points, len(tr.xy))
        measured_support = lambda tr: uniform_filter1d(tr.weight.astype(np.float64), size(tr),
                                                       mode="nearest") >= sp.weight_support
        looked = None
        if detected is not None and age > 0:
            since = self._since(age)
            detected = [(line - 0.5) @ since[:2, :2].T + since[:2, 2] + 0.5 for line in detected]
            back = np.linalg.inv(since)
            def looked(xy):                      # was the point inside the picture the detector saw?
                then = (xy - 0.5) @ back[:2, :2].T + back[:2, 2] + 0.5
                return (then[:, 0] >= 0) & (then[:, 0] <= w) & (then[:, 1] >= 0) & (then[:, 1] <= h)
        if detected is not None:
            geometry = sp.nearness == "geometry"
            near_detected = None if geometry else _near_map(detected, w, h)
            for tr in self.tracks:
                at_detected = self._near_detected(tr.xy, detected, w, h) if geometry else \
                    _at(near_detected, tr.xy) <= sp.near
                tr.sup = uniform_filter1d(at_detected.astype(np.float64), size(tr), mode="nearest") >= sp.support
            if geometry:
                flat = np.concatenate([tr.xy for tr in self.tracks]) if self.tracks else np.zeros((0, 2))
                stretches = free_stretches(detected, (flat, np.array([len(tr.xy) for tr in self.tracks], np.intp)),
                                           sp, size=(w, h))
            else:
                stretches = free_stretches(detected, _near_map([tr.xy for tr in self.tracks], w, h), sp)
            fresh = [(xy, weight) for xy, (_, weight, _) in zip(stretches, measure_all(gray, stretches, sp, short="native"))]
            ends = self._line_ends()
            for xy, weight in fresh:
                if self._attach(xy, weight, ends):
                    joined += 1
                elif len(xy) >= sp.min_points:
                    self.tracks.append(Track(xy, weight, np.zeros(len(xy)), 0, self.next_id, np.ones(len(xy), bool)))
                    self._note_ends(ends, len(self.tracks) - 1, self.tracks[-1])
                    self.next_id += 1
                    born += 1
            for tr in self.tracks:
                before = tr.missed if tr.missed is not None else np.zeros(len(tr.xy), np.int32)
                seen = looked(tr.xy) if looked is not None else np.ones(len(tr.xy), bool)
                tr.missed = np.where(tr.sup, 0, np.where(seen, before + 1, before)).astype(np.int32)
                if sp.misses > 1:
                    tr.sup = tr.sup | ((tr.missed < sp.misses) & measured_support(tr))
                if not seen.all():               # not looked at: supported as between detector frames
                    between = measured_support(tr) & ((tr.missed < sp.misses) | (not sp.confirmed))
                    tr.sup = np.where(seen, tr.sup, between)
        else:
            for tr in self.tracks:
                tr.sup = measured_support(tr)
                if sp.confirmed and tr.missed is not None:
                    tr.sup &= tr.missed < sp.misses
        kept = []
        for tr in self.tracks:
            ok = tr.sup
            # whole steps of 1 / ramp, so that a fade ends at exactly 0
            tr.gain = np.clip(np.round(tr.gain * sp.ramp) + np.where(ok, 1, -1), 0, sp.ramp) / sp.ramp
            tr.age += 1
            alive = tr.gain > 0
            if not alive.any():
                continue
            first, last = np.argmax(alive), len(alive) - np.argmax(alive[::-1])     # faded ends are cut
            tr.xy, tr.weight, tr.gain = tr.xy[first:last], tr.weight[first:last], tr.gain[first:last]
            if tr.missed is not None:
                tr.missed = tr.missed[first:last]
            tr.sup = None
            if len(tr.xy) >= sp.min_points:
                kept.append(tr)
        self._fresh = born + joined > 0
        self.stats.update(lines=len(kept), born=born, joined=joined, dropped=len(self.tracks) - len(kept),
                          points=int(sum(len(tr.xy) for tr in kept)))
        self.tracks = kept
        self.prev = frame_gray
        return self.tracks

    def edges(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """For redraw.warp_to_lines: every tracked line's points, and each point's strength gain * weight."""
        return [tr.xy for tr in self.tracks], [tr.gain * tr.weight for tr in self.tracks]

    def canvas(self, w: int, h: int, ss: int = 3, strength: bool = True) -> np.ndarray:
        """Edge points for redraw.warp_to_edges, each with its strength gain * weight; with strength=False every
        tracked point at full value, whether it pulls or not."""
        out = np.zeros((h * ss, w * ss), np.uint8)
        for tr in self.tracks:
            value = np.round(255 * tr.gain * tr.weight) if strength else np.full(len(tr.xy), 255.0)
            pts = np.round((tr.xy * ss - 0.5) * 16).astype(np.int32)
            for a in range(len(pts) - 1):
                v = int(max(value[a], value[a + 1]))
                if v > 0:
                    cv2.line(out, tuple(pts[a]), tuple(pts[a + 1]), v, 1, cv2.LINE_8, shift=4)
        return out
