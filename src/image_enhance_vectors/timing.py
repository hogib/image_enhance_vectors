"""Wall time of each stage of arm E on stills, at one setting per scale (M2a: what downscaling buys in cost).

One process, one thread (OpenCV's threads off; the BLAS thread variables are recorded in the provenance). The eeye
correction is not timed: it is the same for every arm and scale, and here it runs as a subprocess through files.
Scoring is not timed either. Every stage is run `repeats` times per scene and its smallest time is kept (the
least disturbed one); the table gives the median and the largest of those over the scenes.

The second half times the tracked arm (track.Tracker) frame by frame over a clip, split into its stages, apart for
frames between detector runs, frames with a detector run, and all frames.

These are times of this Python and NumPy implementation. They rank the stages and show how each scales with 1/s; a C
port would have other constants, most of all in the stages that loop in Python (chain tracing).
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

import cv2
import numpy as np

from . import refine, track, vectorize
from .score import downscale

STAGES = ("grey and downscale", "smooth and Canny", "trace chains", "control points", "linear luma", "calibrate",
          "measure", "solve", "refine, rest", "rasterize")
# functions of refine.py timed from outside, and the stage each belongs to; none of them calls another
_INSIDE = {"estimate_noise": "calibrate", "_calibrated": "calibrate", "_measure": "measure", "solve_offsets": "solve"}


class _Clock:
    def __init__(self) -> None:
        self.t: dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] += time.perf_counter() - t0

    def wrap(self, name: str, fn):
        def inner(*args, **kwargs):
            with self.stage(name):
                return fn(*args, **kwargs)
        return inner


@contextmanager
def _instrumented(clock: _Clock):
    """refine.py's stages report to the clock while this is open; the module is as it was afterwards."""
    saved = {n: getattr(refine, n) for n in _INSIDE}
    try:
        for n, stage in _INSIDE.items():
            setattr(refine, n, clock.wrap(stage, saved[n]))
        yield
    finally:
        for n, fn in saved.items():
            setattr(refine, n, fn)


def _once(raw: np.ndarray, detect: np.ndarray, s: int, sigma: float, low: float, measurement: str
          ) -> tuple[dict[str, float], int]:
    clock = _Clock()
    h, w = raw.shape[:2]
    with clock.stage("grey and downscale"):
        small = downscale(cv2.cvtColor(detect, cv2.COLOR_BGR2GRAY), s)
    with clock.stage("smooth and Canny"):
        blurred = cv2.GaussianBlur(small, (0, 0), sigma) if sigma > 0 else small
        edges = cv2.Canny(blurred, low, 2 * low) > 0
    with clock.stage("trace chains"):
        traced = vectorize.trace_chains(edges)
    with clock.stage("control points"):
        chains = vectorize.control_points(traced, s)
    with clock.stage("linear luma"):
        luma = refine.linear_luma(raw)
    with _instrumented(clock):
        t0 = time.perf_counter()
        r = refine.refine(luma, chains, refine.Params(radius=s + 1.0), measurement)
        whole = time.perf_counter() - t0
    clock.t["refine, rest"] = max(0.0, whole - sum(clock.t[stage] for stage in set(_INSIDE.values())))
    with clock.stage("rasterize"):
        refine.rasterize(r.polylines, w, h)
    return {stage: clock.t[stage] for stage in STAGES}, len(r.xy)


def time_scene(raw: np.ndarray, detect: np.ndarray, s: int, sigma: float, low: float, measurement: str,
               repeats: int = 3) -> tuple[dict[str, float], int]:
    """Seconds per stage (the smallest of `repeats` runs, stage by stage) and the number of control points.

    `raw` is the camera frame (refined on), `detect` the frame the detector reads (the same, or the corrected one)."""
    cv2.setNumThreads(1)
    runs = [_once(raw, detect, s, sigma, low, measurement) for _ in range(repeats)]
    return {stage: min(t[stage] for t, _ in runs) for stage in STAGES}, runs[0][1]


def summarize(rows: list[dict]) -> list[dict]:
    """Per (scale, stage): median and largest time over the scenes, in ms; plus the stage "total" (per scene, the sum
    of its stages) and "Canny alone" (grey and downscale + smooth and Canny: what a raster arm costs)."""
    per: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    meta: dict[int, dict] = {}
    for r in rows:
        key = (r["scale"], r["scene"])
        per[key][r["stage"]] = r["ms"]
        meta.setdefault(r["scale"], {"sigma": r["sigma"], "low": r["low"], "points": []})
        if r["stage"] == STAGES[0]:
            meta[r["scale"]]["points"].append(r["points"])
    out = []
    for s in sorted(meta):
        scenes = [v for (scale, _), v in per.items() if scale == s]
        cols = {stage: [v[stage] for v in scenes] for stage in STAGES}
        cols["Canny alone"] = [v[STAGES[0]] + v[STAGES[1]] for v in scenes]
        cols["total"] = [sum(v[stage] for stage in STAGES) for v in scenes]
        for stage, ms in cols.items():
            out.append({"scale": s, "sigma": meta[s]["sigma"], "low": meta[s]["low"], "stage": stage,
                        "scenes": len(ms), "median_ms": float(np.median(ms)), "max_ms": float(np.max(ms)),
                        "median_points": float(np.median(meta[s]["points"]))})
    return out


def markdown(summary: list[dict]) -> str:
    scales = sorted({r["scale"] for r in summary})
    cell = {(r["scale"], r["stage"]): r for r in summary}
    first = {s: cell[(s, "total")] for s in scales}
    lines = ["| stage | " + " | ".join("full res" if s == 1 else f"1/{s}" for s in scales) + " |",
             "|---|" + "---|" * len(scales),
             "| setting (sigma / low) | " + " | ".join(f"{first[s]['sigma']:g} / {first[s]['low']:g}" for s in scales) + " |",
             "| control points (median) | " + " | ".join(f"{first[s]['median_points']:.0f}" for s in scales) + " |"]
    for stage in (*STAGES, "total", "Canny alone"):
        lines.append(f"| {stage}, ms (median; max) | "
                     + " | ".join(f"{cell[(s, stage)]['median_ms']:.2f}; {cell[(s, stage)]['max_ms']:.2f}" for s in scales)
                     + " |")
    return "\n".join(lines) + "\n"


# --- The tracked arm, frame by frame -----------------------------------------------------------------------------------

TRACK_STAGES = ("linear luma", "grey", "calibrate", "motion: measure", "motion: fit", "motion: rest", "grow",
                "measure", "solve", "track, rest", "respace", "detect: trace chains", "detect: control points",
                "detect: calibrate", "detect: measure", "detect: solve", "detect: refine, rest", "detect: rest",
                "step, rest", "rasterize")


class _StackClock:
    """Exclusive times: while a stage is open inside another, the time goes to the inner one only."""

    def __init__(self) -> None:
        self.t: dict[str, float] = defaultdict(float)
        self.stack: list[list] = []

    def context(self) -> str:
        for label, _ in reversed(self.stack):
            head = label.split(":")[0]
            if head in ("motion", "detect", "calibrate"):
                return head
        return ""

    @contextmanager
    def stage(self, label: str):
        now = time.perf_counter()
        if self.stack:
            self.t[self.stack[-1][0]] += now - self.stack[-1][1]
        self.stack.append([label, now])
        try:
            yield
        finally:
            now = time.perf_counter()
            label, start = self.stack.pop()
            self.t[label] += now - start
            if self.stack:
                self.stack[-1][1] = now

    def wrap(self, label, fn):
        """`label`: the stage, or a function of the enclosing context ("", motion, detect, calibrate) giving it."""
        def inner(*args, **kwargs):
            with self.stage(label if isinstance(label, str) else label(self.context())):
                return fn(*args, **kwargs)
        return inner


def _calibration_stage(ctx: str) -> str:
    return {"detect": "detect: calibrate", "motion": "motion: rest"}.get(ctx, "calibrate")


# (owner, attribute, stage or a function of the context)
_TRACK_PATCHES = (
    (track.Tracker, "_calibrate", "calibrate"),
    (track.Tracker, "_calibrate_part", "calibrate"),
    (track.Tracker, "_grow", "grow"),
    (track.Tracker, "_track", "track, rest"),
    (track.Tracker, "_respace", "respace"),
    (track.Tracker, "_detect", "detect: rest"),
    (track, "estimate_motion", "motion: rest"),
    (track, "fit_similarity", "motion: fit"),
    (refine, "refine", "detect: refine, rest"),
    (refine, "estimate_noise", _calibration_stage),
    (refine, "_calibrated", _calibration_stage),
    (refine, "_measure", lambda ctx: {"motion": "motion: measure", "detect": "detect: measure"}.get(ctx, "measure")),
    (refine, "solve_offsets", lambda ctx: "detect: solve" if ctx == "detect" else "solve"),
    (vectorize, "trace_chains", "detect: trace chains"),
    (vectorize, "control_points", "detect: control points"),
)


@contextmanager
def _track_instrumented(clock: _StackClock):
    """The tracker's stages report to the clock while this is open; the modules are as they were afterwards."""
    saved = [(owner, name, owner.__dict__[name]) for owner, name, _ in _TRACK_PATCHES]
    try:
        for (owner, name, label), (_, _, fn) in zip(_TRACK_PATCHES, saved):
            setattr(owner, name, clock.wrap(label, fn))
        yield
    finally:
        for owner, name, fn in saved:
            setattr(owner, name, fn)


def time_clip(raw: list[np.ndarray], detect: list[np.ndarray], s: int, sigma: float, low: float, measurement: str,
              keyframe: int) -> list[dict]:
    """The tracked arm over a clip's frames in order. Per frame: its number, whether the detector ran, whether the
    state was replaced, the number of control points after it, and the seconds per stage (TRACK_STAGES)."""
    cv2.setNumThreads(1)
    tracker = track.Tracker(s, sigma, low, measurement, track.TrackParams(keyframe=keyframe))
    h, w = raw[0].shape[:2]
    rows = []
    for t, (frame, det) in enumerate(zip(raw, detect)):
        clock = _StackClock()
        with clock.stage("linear luma"):
            luma = refine.linear_luma(frame)
        with clock.stage("grey"):
            gray = cv2.cvtColor(det, cv2.COLOR_BGR2GRAY)
        with _track_instrumented(clock), clock.stage("step, rest"):
            lines = tracker.step(luma, gray)
        with clock.stage("rasterize"):
            refine.rasterize(lines, w, h)
        rows.append({"frame": t, "detector": bool(tracker.stats["keyframe"]), "reset": bool(tracker.stats["reset"]),
                     "points": len(tracker.xy), "seconds": {stage: clock.t[stage] for stage in TRACK_STAGES}})
    return rows


TRACK_KINDS = ("between", "detector", "all")


def summarize_track(rows: list[dict]) -> list[dict]:
    """Per (scale, keyframe, stage): mean ms per frame over the frames between detector runs, over the frames with
    a detector run, and over all frames (what the arm costs per frame); each clip's first frame is left out (it
    has nothing to track). Rows: {clip, frame, scale, keyframe, detector, stage, ms, ...}; plus the stages "total"
    and "worst frame" (the largest total of one frame: what a viewer sees as a hitch)."""
    acc: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    frames: dict[tuple, set] = defaultdict(set)
    points: dict[tuple, list] = defaultdict(list)
    per_frame: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    meta = {}
    for r in rows:
        if r["frame"] == 0:
            continue
        meta[(r["scale"], r["keyframe"])] = (r["sigma"], r["low"])
        for kind in ("detector" if r["detector"] else "between", "all"):
            key = (r["scale"], r["keyframe"], kind)
            acc[key][r["stage"]] += r["ms"]
            acc[key]["total"] += r["ms"]
            per_frame[key][(r["clip"], r["frame"])] += r["ms"]
            if (r["clip"], r["frame"]) not in frames[key]:
                frames[key].add((r["clip"], r["frame"]))
                points[key].append(r["points"])
    out = []
    for (scale, keyframe), (sigma, low) in sorted(meta.items()):
        for stage in (*TRACK_STAGES, "total", "worst frame"):
            row = {"scale": scale, "keyframe": keyframe, "sigma": sigma, "low": low, "stage": stage}
            for kind in TRACK_KINDS:
                n = len(frames[(scale, keyframe, kind)])
                row[f"{kind}_frames"] = n
                if stage == "worst frame":
                    row[f"{kind}_ms"] = max(per_frame[(scale, keyframe, kind)].values()) if n else float("nan")
                else:
                    row[f"{kind}_ms"] = acc[(scale, keyframe, kind)][stage] / n if n else float("nan")
                row[f"{kind}_points"] = float(np.mean(points[(scale, keyframe, kind)])) if n else float("nan")
            out.append(row)
    return out


def markdown_track(summary: list[dict]) -> str:
    lines = []
    for scale, keyframe in sorted({(r["scale"], r["keyframe"]) for r in summary}):
        part = [r for r in summary if (r["scale"], r["keyframe"]) == (scale, keyframe)]
        first = part[0]
        where = "full res" if scale == 1 else f"1/{scale}"
        lines += [f"{where}, detector every {keyframe} frames (sigma {first['sigma']:g}, low {first['low']:g}); "
                  "mean ms per frame:", "",
                  "| stage | between detector runs | with a detector run | all frames |", "|---|---|---|---|",
                  "| frames | " + " | ".join(str(first[f"{k}_frames"]) for k in TRACK_KINDS) + " |",
                  "| control points (mean) | " + " | ".join(f"{first[f'{k}_points']:.0f}" for k in TRACK_KINDS) + " |"]
        for r in part:
            name = f"**{r['stage']}**" if r["stage"] in ("total", "worst frame") else r["stage"]
            lines.append(f"| {name} | " + " | ".join(f"{r[f'{k}_ms']:.2f}" for k in TRACK_KINDS) + " |")
        lines.append("")
    return "\n".join(lines)
