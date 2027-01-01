"""Gate 2 (plan, section 11): ways of sharpening real video compared where there is no truth.

On a stretch of real video every method takes the eeye-corrected frames and returns frames of the same size:

  eeye                                    nothing done (the reference)
  unsharp:SIGMA:AMOUNT                    unsharp masking
  cannywarp:CSIGMA:LOW:SIGMA:STRENGTH     grid warp toward raw Canny pixels of each frame (redraw.py; the baseline)
  lines:MODEL:S:SIGMA:STRENGTH            grid warp toward lines fitted to a network's edge probability at 1/S,
                                          the probability averaged over time (EMA) before the lines are fitted
  steady:MODEL:S:K:SIGMA:STRENGTH         grid warp toward lines held through the video (steady.py): the network
                                          at 1/S runs every K frames, lines are tracked in between, each point
                                          pulls by how high a step is measured under it, lines fade in and out
  (lines and steady take a last field :hysteresis, :single or :dynamic, the line finder; hysteresis if left out.
   steady takes after that :mN, steady.SteadyParams.misses: detector runs in a row that must miss a point before
   it loses support; 1 if left out; then :dN, the detector's lines handed to the tracker N frames late (as from
   a detector running beside the frames; 0 if left out); then :motionN, the motion between frames fitted on
   the picture at 1/N (steady.SteadyParams.motion_scale; 2 if left out, since 2027-01-01 and after run
   2027-01-01-gate2-real-geo; before that 1, and :motion1 is still full size); then :cornersN and then :doublesN (steady.SteadyParams.corners_every, doubles_every: corners for the motion
   found every N frames, doubles looked for every N frames; 5 each if left out, since 2027-01-01 and after run
   2027-01-01-gate2-real-cuts; before that 1, and :corners1 and :doubles1 are still every frame); then :geo, nearness to a line by
   geometry where detector lines are handed over (steady.SteadyParams.nearness; the distance maps if left out);
   then :luma, the frame path on eeye's planes: the tracker reads the luma plane and only it is warped
   (redraw.luma, redraw.warp_luma; not with :canvas);
   and last of all :canvas, the warp from the lines drawn on a canvas 3 times
   finer (redraw.warp_to_edges), or :direct, the warp from the line points themselves (redraw.warp_to_lines).
   Direct if left out, since 2027-01-01; before that, and in every run up to 2027-01-01-gate2-real-confirmed,
   a steady spec with neither meant the canvas)

and is measured, per frame, by
  sharp_mean, sharp_p99   gradient magnitude of the output (mean and 99th percentile): how much sharper it is;
  changed                 mean absolute difference from the eeye frame;
  warp_err                flow warping error to the next frame (warp_error.py; flow from the raw frames, the same
                          for every method): steadiness, to be read beside sharpness, never alone;
  inliers_G, matches_G    ORB matches between frame t and t + G that pass the ratio test, and those that also fit
                          one fundamental matrix (RANSAC): whether sharpening helps or hurts matching;
  width_R, over_R, n_R    at reference edge points of the eeye frame (R = canny: strong Canny pixels; R = lines:
                          points of lines fitted to the reference network's probability of that frame alone), the
                          brightness profile across the edge is read in the output: width is the step's height over
                          its steepest slope (pixels; the median over points), over is how much farther the profile
                          leaves the range of its two plateaus than eeye's does there, as a share of eeye's step
                          height (the mean; unsharp masking's halo; one wider than about 6 pixels reaches the
                          plateaus and is not seen). The points and their directions come from the eeye frame, so every method is read
                          at the same places; two sets, because each warp is driven by one of them.
There is no edge truth here, so nothing in this file says whether a sharpened edge is real.

A stretch (sequence, first frame, number of frames) is one piece of work: its rows are written to their own file
when it is finished, and a rerun with --resume skips the pieces already there.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from . import correct, detect, redraw, steady, warp_error
from .intervals import Sums

GAPS = (1, 5, 20)
FINDERS = ("hysteresis", "single", "dynamic")
MATCH_EVERY = 5      # matching is measured from every fifth frame
ORB_FEATURES = 1000
RATIO = 0.75
RANSAC_PX = 2.0
REF_CANNY = (1.0, 80.0)   # sigma and low threshold of the reference Canny set
REF_MAX = 2000            # reference points per set and frame, at most
REF_MIN_HEIGHT = 8.0      # a reference point counts if eeye's step there is at least this high (grey levels)
PROFILE_T = np.arange(-8.0, 8.01, 0.5)
PROFILE_ALONG = 5         # parallel profiles averaged at each reference point


@dataclass(frozen=True)
class Method:
    spec: str
    kind: str
    args: tuple

    @staticmethod
    def parse(spec: str) -> "Method":
        kind, *rest = spec.split(":")
        try:
            if kind == "eeye" and not rest:
                return Method(spec, kind, ())
            if kind == "unsharp" and len(rest) == 2:
                return Method(spec, kind, tuple(float(x) for x in rest))
            if kind == "cannywarp" and len(rest) == 4:
                return Method(spec, kind, tuple(float(x) for x in rest))
            finder, misses, direct, delay, motion, nearness = "hysteresis", 1, True, 0, 2, "map"
            if kind == "steady" and rest and rest[-1] in ("direct", "canvas"):
                direct, rest = rest[-1] == "direct", rest[:-1]
            luma = False
            if kind == "steady" and rest and rest[-1] == "luma" and direct:
                luma, rest = True, rest[:-1]
            if kind == "steady" and rest and rest[-1] == "geo":
                nearness, rest = "geometry", rest[:-1]
            every = {"doubles": 5, "corners": 5}
            for name in ("doubles", "corners"):
                if kind == "steady" and rest and rest[-1][:7] == name and rest[-1][7:].isdigit() \
                        and int(rest[-1][7:]) >= 1:
                    every[name], rest = int(rest[-1][7:]), rest[:-1]
            if kind == "steady" and rest and rest[-1][:6] == "motion" and rest[-1][6:].isdigit() \
                    and int(rest[-1][6:]) >= 1:
                motion, rest = int(rest[-1][6:]), rest[:-1]
            if kind == "steady" and rest and rest[-1][:1] == "d" and rest[-1][1:].isdigit():
                delay, rest = int(rest[-1][1:]), rest[:-1]
            if kind == "steady" and rest and rest[-1][:1] == "m" and rest[-1][1:].isdigit() and int(rest[-1][1:]) >= 1:
                misses, rest = int(rest[-1][1:]), rest[:-1]
            if kind in ("lines", "steady") and rest and rest[-1] in FINDERS:
                finder, rest = rest[-1], rest[:-1]
            if kind == "lines" and len(rest) == 4:
                return Method(spec, kind, (rest[0], int(rest[1]), float(rest[2]), float(rest[3]), finder))
            if kind == "steady" and len(rest) == 5 and int(rest[2]) >= 1:
                return Method(spec, kind, (rest[0], int(rest[1]), int(rest[2]), float(rest[3]), float(rest[4]),
                                           finder, misses, direct, delay, motion, nearness, luma,
                                           every["corners"], every["doubles"]))
        except ValueError:
            pass
        raise ValueError(f"cannot read method '{spec}' (see gate_real.py for the forms)")


class Probabilities:
    """A network's edge probability of the current frame, computed once however many methods ask for it."""

    def __init__(self, w: int, h: int, models: Path):
        self.w, self.h, self.models = w, h, models
        self.nets: dict[tuple[str, int], detect.Onnx] = {}
        self.frame_id = None
        self.cache: dict[tuple[str, int], np.ndarray] = {}

    def get(self, name: str, s: int, frame: np.ndarray, frame_id: int) -> np.ndarray:
        if frame_id != self.frame_id:
            self.frame_id, self.cache = frame_id, {}
        key = (name, s)
        if key not in self.cache:
            if key not in self.nets:
                self.nets[key] = detect.Onnx(detect.model_path(name, self.w, self.h, s, self.models), s, 0.5)
            self.cache[key] = self.nets[key].probability(frame)
        return self.cache[key]


class Runner:
    """One method applied frame by frame; keeps what the method carries between frames."""

    def __init__(self, m: Method, w: int, h: int, probs: Probabilities, ema: float, lp: redraw.LineParams):
        self.m, self.w, self.h, self.ema, self.lp = m, w, h, ema, lp
        self.p = None
        self.probs = probs
        self.t = -1
        self.info: dict = {}
        self.canvas: np.ndarray | None = None      # the edge points the last frame was warped toward (None: no warp)
        self.held: np.ndarray | None = None        # steady only: every tracked line, pulling or not
        self.steady = steady.Steady(steady.SteadyParams(misses=m.args[6], motion_scale=m.args[9], nearness=m.args[10],
                                                        corners_every=m.args[12], doubles_every=m.args[13]),
                                    remember=m.args[8]) \
            if m.kind == "steady" else None
        self.pending: deque = deque()              # steady: (frame, lines) the detector has not handed over yet
        if m.kind in ("lines", "steady"):
            self.lp = replace(lp, finder=m.args[5] if m.kind == "steady" else m.args[-1])

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        k, a = self.m.kind, self.m.args
        self.t += 1
        if k == "eeye":
            return frame
        if k == "unsharp":
            return redraw.unsharp(frame, a[0], a[1])
        if k == "cannywarp":
            edges = detect.Canny(1, a[0], a[1])(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            self.info = {"edge_px": int((edges > 0).sum())}
            self.canvas = redraw.mask_canvas(edges)
            return redraw.warp_to_edges(frame, self.canvas, a[2], a[3])
        if k == "steady":
            if self.t % a[2] == 0:
                self.pending.append((self.t, redraw.lines_from_probability(
                    self.probs.get(a[0], a[1], frame, self.t), a[1], self.lp, bridges=False).lines))
            detected = self.pending.popleft()[1] if self.pending and self.pending[0][0] + a[8] == self.t else None
            self.steady.step(redraw.luma(frame) if a[11] else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), detected, a[8])
            self.info = {"lines": self.steady.stats["lines"]}
            self.canvas = self.steady.canvas(self.w, self.h)
            self.held = self.steady.canvas(self.w, self.h, 1, strength=False)
            if a[11]:
                return redraw.warp_luma(frame, *self.steady.edges(), a[3], a[4])
            if a[7]:
                return redraw.warp_to_lines(frame, *self.steady.edges(), a[3], a[4])
            return redraw.warp_to_edges(frame, self.canvas, a[3], a[4])
        p = self.probs.get(a[0], a[1], frame, self.t)
        self.p = p if self.p is None else self.ema * self.p + (1 - self.ema) * p
        lines = redraw.lines_from_probability(self.p, a[1], self.lp)
        self.info = {"lines": len(lines.lines), "bridges": len(lines.bridges)}
        self.canvas = lines.canvas(self.w, self.h)
        return redraw.warp_to_edges(frame, self.canvas, a[2], a[3])


def sharpness(frame: np.ndarray) -> tuple[float, float]:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    return float(mag.mean()), float(np.percentile(mag, 99))


def reference_points(gray: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of the candidate points (x, y; pixel (i, j) centred at (j + 0.5, i + 0.5)), at most REF_MAX evenly taken,
    with the unit direction across the edge there: the gradient of the lightly blurred picture."""
    if len(xy) > REF_MAX:
        xy = xy[np.linspace(0, len(xy) - 1, REF_MAX).round().astype(int)]
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    j = np.clip(np.floor(xy[:, 0]).astype(int), 0, gray.shape[1] - 1)
    i = np.clip(np.floor(xy[:, 1]).astype(int), 0, gray.shape[0] - 1)
    n = np.stack([gx[i, j], gy[i, j]], axis=1)
    mag = np.hypot(n[:, 0], n[:, 1])
    ok = mag > 1e-3
    return xy[ok].astype(np.float32), (n[ok] / mag[ok, None]).astype(np.float32)


def profiles(gray: np.ndarray, xy: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """(N, T) brightness across the edge at each point, at PROFILE_T pixels along its direction, averaged over
    PROFILE_ALONG parallel profiles one pixel apart along the edge. Without the averaging the steepest slope of a
    profile is mostly grain, and anything that amplifies grain reads as a narrower edge (seen in the first run)."""
    g = gray.astype(np.float32)
    out = np.zeros((len(xy), len(PROFILE_T)), np.float32)
    half = PROFILE_ALONG // 2
    for k in range(-half, half + 1):
        x = xy[:, 0:1] - normal[:, 1:2] * k + normal[:, 0:1] * PROFILE_T[None, :] - 0.5
        y = xy[:, 1:2] + normal[:, 0:1] * k + normal[:, 1:2] * PROFILE_T[None, :] - 0.5
        out += cv2.remap(g, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return out / (2 * half + 1)


def step_stats(prof: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per profile: the step's height (far side minus near side plateau, absolute), its width (height over the
    steepest slope, pixels) and its overshoot (how far the profile leaves the plateaus' range, grey levels)."""
    far, near = prof[:, PROFILE_T >= 6.5].mean(axis=1), prof[:, PROFILE_T <= -6.5].mean(axis=1)
    height = np.abs(far - near)
    slope = np.abs(np.diff(prof, axis=1)).max(axis=1) / (PROFILE_T[1] - PROFILE_T[0])
    hi, lo = np.maximum(far, near), np.minimum(far, near)
    over = np.maximum(prof.max(axis=1) - hi, 0) + np.maximum(lo - prof.min(axis=1), 0)
    safe = np.maximum(height, 1e-6)
    return height, safe / np.maximum(slope, 1e-6), over


def step_offset(prof: np.ndarray) -> np.ndarray:
    """Per profile: where its steepest slope is, in pixels from the profile's centre along its direction."""
    k = np.argmax(np.abs(np.diff(prof, axis=1)), axis=1)
    return (PROFILE_T[k] + PROFILE_T[k + 1]) / 2


def pixel_mask(canvas: np.ndarray, h: int, w: int, least: int = 1) -> np.ndarray:
    """A warp canvas (finer than the picture by an odd factor) as a mask of picture pixels holding an edge point
    of value `least` or more."""
    ss = canvas.shape[0] // h
    return canvas.reshape(h, ss, w, ss).max(axis=(1, 3)) >= least


def features(orb: cv2.ORB, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    kp, desc = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    return np.array([k.pt for k in kp], np.float32).reshape(-1, 2), desc


def match(a: tuple, b: tuple) -> tuple[int, int]:
    """(matches passing the ratio test, of those the inliers of one fundamental matrix)."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return 0, 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < 8:
        return len(good), 0
    cv2.setRNGSeed(0)
    _, mask = cv2.findFundamentalMat(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]],
                                     cv2.FM_RANSAC, RANSAC_PX, 0.999)
    return len(good), int(mask.sum()) if mask is not None else 0


def read_frames(images: Path, start: int, n: int) -> list[np.ndarray]:
    out = []
    for i in range(start, start + n):
        path = images / f"frame{i:06d}.png"
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"cannot read {path}")
        out.append(im)
    return out


def run_piece(raw: list[np.ndarray], fps: float, methods: list[Method], models: Path = detect.MODELS_DIR,
              ema: float = 0.5, lp: redraw.LineParams = redraw.LineParams(),
              samples: Path | None = None, tag: str = "", ref_model: str | None = None) -> list[dict]:
    """Rows (one per method and frame) for one stretch of raw frames. `ref_model` names the network whose lines
    (full resolution, each frame alone) are the second set of reference points; None leaves that set out."""
    cv2.setNumThreads(1)
    h, w = raw[0].shape[:2]
    eeye = correct.enhance(raw, still=False, fps=fps)
    corr = warp_error.correspondences(raw)
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    probs = Probabilities(w, h, models)
    runners = [Runner(m, w, h, probs, ema, lp) for m in methods]
    prev: list[np.ndarray | None] = [None] * len(methods)
    feats: list[deque] = [deque(maxlen=max(GAPS) + 1) for _ in methods]
    rows: list[dict] = []
    index: dict[tuple[int, int], dict] = {}
    for t, frame in enumerate(eeye):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        refs = {}
        edges = detect.Canny(1, *REF_CANNY)(gray)
        ii, jj = np.nonzero(edges)
        candidates = {"canny": np.stack([jj + 0.5, ii + 0.5], axis=1)}
        if ref_model is not None:
            fitted = redraw.lines_from_probability(probs.get(ref_model, 1, frame, t), 1, lp).lines
            candidates["lines"] = np.concatenate(fitted) if fitted else np.zeros((0, 2))
        for name, cand in candidates.items():
            xy, normal = reference_points(gray, cand)
            if len(xy):
                height, _, over = step_stats(profiles(gray, xy, normal))
                keep = height >= REF_MIN_HEIGHT
                refs[name] = (xy[keep], normal[keep], height[keep], over[keep])
            else:
                refs[name] = (xy, normal, np.zeros(0), np.zeros(0))
        for k, run in enumerate(runners):
            t0 = time.perf_counter()
            out = run(frame)
            ms = 1e3 * (time.perf_counter() - t0)
            mean, p99 = sharpness(out)
            row = {"method": methods[k].spec, "frame": t, "ms": ms, "sharp_mean": mean, "sharp_p99": p99,
                   "changed": float(np.abs(out.astype(np.int16) - frame).mean()), "warp_err": "",
                   **{f"{name}_{g}": "" for g in GAPS for name in ("matches", "inliers")},
                   "edge_px": run.info.get("edge_px", ""), "lines": run.info.get("lines", ""),
                   "bridges": run.info.get("bridges", "")}
            out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            for name in ("canny", "lines"):
                xy, normal, ref_height, ref_over = refs.get(name, (np.zeros((0, 2)), None, None, None))
                row[f"n_{name}"] = len(xy)
                if len(xy):
                    _, width, over = step_stats(profiles(out_gray, xy, normal))
                    # overshoot the method added, as a share of the step eeye has there (at least REF_MIN_HEIGHT)
                    row[f"width_{name}"] = float(np.median(width))
                    row[f"over_{name}"] = float(np.mean((over - ref_over) / ref_height))
                else:
                    row[f"width_{name}"], row[f"over_{name}"] = "", ""
            if prev[k] is not None:
                index[k, t - 1]["warp_err"] = float(warp_error.pair_errors([prev[k], out], corr[t - 1:t])[0])
            f = features(orb, out)
            feats[k].append((t, f))
            for g in GAPS:
                src = next((x for x in feats[k] if x[0] == t - g), None)
                if src is not None and (t - g) % MATCH_EVERY == 0:
                    index[k, t - g][f"matches_{g}"], index[k, t - g][f"inliers_{g}"] = match(src[1], f)
            prev[k] = out
            index[k, t] = row
            rows.append(row)
            if samples is not None and t == len(eeye) // 2:
                name = methods[k].spec.replace(":", "_").replace("/", "_")
                cv2.imwrite(str(samples / f"{tag}_{name}.png"), out)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Per method: means over all frames of all pieces, and the ratios to eeye that the gate is read by."""
    return summary_of(Sums.of(rows, skip_nan=False, skip=("method", "frame", "piece"))) if rows else []


def summary_of(s: Sums) -> list[dict]:
    """`summarize` from the sums and counts (intervals.bootstrap summarizes its draws through this)."""
    base = "eeye" if "eeye" in s.methods else None
    out = []
    for spec in s.methods:
        mean = lambda key: s.mean(spec, key)
        row = {"method": spec, "frames": s.n(spec), "ms": mean("ms"), "sharp_mean": mean("sharp_mean"),
               "sharp_p99": mean("sharp_p99"), "changed": mean("changed"), "warp_err": mean("warp_err")}
        for g in GAPS:
            row[f"matches_{g}"], row[f"inliers_{g}"] = mean(f"matches_{g}"), mean(f"inliers_{g}")
        for name in ("canny", "lines"):
            for key in (f"width_{name}", f"over_{name}", f"n_{name}"):
                row[key] = mean(key) if s.has(key) else float("nan")
        if base:
            for key in ("sharp_mean", "sharp_p99", "warp_err", *[f"inliers_{g}" for g in GAPS], "width_canny",
                        "width_lines"):
                b = s.mean(base, key) if s.has(key) else float("nan")
                row[f"{key}_vs_eeye"] = row[key] / b if b else float("nan")
        out.append(row)
    return out


INTERVAL_COLUMNS = [("width_canny_vs_eeye", "width at canny ×"), ("width_lines_vs_eeye", "width at lines ×"),
                    ("sharp_mean_vs_eeye", "sharp mean ×"), ("warp_err_vs_eeye", "warp err ×"),
                    *[(f"inliers_{g}_vs_eeye", f"inliers {g} ×") for g in GAPS], ("changed", "changed")]


def markdown(summary: list[dict]) -> str:
    head = ["method", "width at canny ×", "width at lines ×", "overshoot at canny", "overshoot at lines",
            "sharp mean ×", "warp err ×", *[f"inliers {g} ×" for g in GAPS], "changed", "ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in summary:
        ratio = lambda k: f"{r.get(k + '_vs_eeye', float('nan')):.3f}"
        cells = [r["method"], ratio("width_canny"), ratio("width_lines"), f"{r['over_canny']:.3f}",
                 f"{r['over_lines']:.3f}", ratio("sharp_mean"), ratio("warp_err"),
                 *[ratio(f"inliers_{g}") for g in GAPS]]
        lines.append("| " + " | ".join(cells + [f"{r['changed']:.2f}", f"{r['ms']:.1f}"]) + " |")
    return "\n".join(lines) + "\n"
