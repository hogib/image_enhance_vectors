"""Wall time of each stage of arm E on stills, at one setting per scale (M2a: what downscaling buys in cost).

One process, one thread (OpenCV's threads off; the BLAS thread variables are recorded in the provenance). The eeye
correction is not timed: it is the same for every arm and scale, and here it runs as a subprocess through files.
Scoring is not timed either. Every stage is run `repeats` times per scene and its smallest time is kept (the
least disturbed one); the table gives the median and the largest of those over the scenes.

These are times of this Python and NumPy implementation. They rank the stages and show how each scales with 1/s; a C
port would have other constants, most of all in the stages that loop in Python (chain tracing).
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

import cv2
import numpy as np

from . import refine, vectorize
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
