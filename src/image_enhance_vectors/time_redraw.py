"""Wall time of each stage of the tracked redraw on video, frame by frame (plan, section 11, gate 5).

What runs per frame is what gate_real.Runner runs for `steady:MODEL:S:K:SIGMA:STRENGTH`, in the same order, with a
clock around each stage:

  gray             the corrected frame to grey levels
  detector         the network's edge probability at 1/S (detector frames only: every K-th)
  lines: ridge, trace, fit, link, rest      lines fitted to the probability (detector frames only)
  track: motion    corners followed from the previous frame and one similarity fitted
  track: measure   brightness profiles across every tracked point (twice per frame, all lines in one pass)
  track: doubles   lines lying along an older line dropped
  track: rest      support, births, joins, fades
  canvas           the tracked points drawn on the warp's fine grid (direct=False only)
  warp             the grid warp of the frame toward the lines: from the line points themselves
                   (redraw.warp_to_lines), or with direct=False from the canvas (redraw.warp_to_edges)

Times are exclusive (a stage inside another is not counted twice). The first `warmup` frames are run and not
counted. The correction by eeye before all this is a separate program; its own time per frame is taken from the
summary it prints (time_eeye).

Nothing here changes what the pipeline computes: the stages are the package's own functions, wrapped while a clip
is timed and put back afterwards.
"""
from __future__ import annotations

import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from . import correct, detect, redraw, steady, vectorize
from .frames import to_yuv422
from .timing import _StackClock

STAGES = ["gray", "detector", "lines: ridge", "lines: trace", "lines: fit", "lines: link", "lines: rest",
          "track: motion", "track: measure", "track: doubles", "track: rest", "canvas", "warp"]

_PATCHES = [(detect, "ridge", "lines: ridge"), (vectorize, "trace_chains", "lines: trace"),
            (redraw, "fit_chain", "lines: fit"), (redraw, "link", "lines: link"),
            (steady.Steady, "_move", "track: motion"), (steady, "measure", "track: measure"),
            (steady, "measure_all", "track: measure"),
            (steady.Steady, "_without_doubles", "track: doubles")]


@contextmanager
def _instrumented(clock: _StackClock):
    saved = [(owner, name, owner.__dict__[name]) for owner, name, _ in _PATCHES]
    try:
        for (owner, name, label), (_, _, fn) in zip(_PATCHES, saved):
            setattr(owner, name, clock.wrap(label, fn))
        yield
    finally:
        for owner, name, fn in saved:
            setattr(owner, name, fn)


def time_clip(frames: list[np.ndarray], model: Path, s: int, k: int, sigma: float = 2.0, strength: float = 0.99, *,
              threads: int = 1, warmup: int = 10, lp: redraw.LineParams = redraw.LineParams(),
              direct: bool = True) -> list[dict]:
    """Rows (frame, detector_ran, stage, ms, lines, points) for the counted frames of one clip of corrected frames."""
    cv2.setNumThreads(threads)
    net = detect.Onnx(model, s, 0.5, threads=threads)
    st = steady.Steady()
    h, w = frames[0].shape[:2]
    rows: list[dict] = []
    for t, frame in enumerate(frames):
        clock = _StackClock()
        ran = t % k == 0
        with _instrumented(clock):
            with clock.stage("gray"):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected = None
            if ran:
                with clock.stage("detector"):
                    p = net.probability(frame)
                with clock.stage("lines: rest"):
                    detected = redraw.lines_from_probability(p, s, lp).lines
            with clock.stage("track: rest"):
                st.step(gray, detected)
            if direct:
                with clock.stage("warp"):
                    redraw.warp_to_lines(frame, *st.edges(), sigma, strength)
            else:
                with clock.stage("canvas"):
                    canvas = st.canvas(w, h)
                with clock.stage("warp"):
                    redraw.warp_to_edges(frame, canvas, sigma, strength)
        if t >= warmup:
            for stage in STAGES:
                rows.append({"frame": t, "detector_ran": int(ran), "stage": stage, "ms": 1000 * clock.t.get(stage, 0.0),
                             "lines": st.stats["lines"], "points": st.stats["points"]})
    return rows


def time_eeye(raw: list[np.ndarray], fps: float, threads: int = 1) -> dict:
    """ee_vis over the raw frames as on video: the summary it prints, plus the wall time of the whole call per
    frame (which includes reading and writing the frames as files)."""
    h, w = raw[0].shape[:2]
    if w % 2:
        raise ValueError("an odd width is not timed here")
    with tempfile.TemporaryDirectory(prefix="ee_vis_") as tmp:
        src, dst = Path(tmp) / "in.yuv", Path(tmp) / "out.yuv"
        with open(src, "wb") as f:
            for fr in raw:
                f.write(to_yuv422(fr))
        t0 = time.perf_counter()
        summary = correct.run_ee_vis(correct.DEFAULT_EE_VIS, src, (w, h), dst, still=False, frames=len(raw),
                                     threads=threads, fps=fps)
        wall = time.perf_counter() - t0
    summary.pop("command", None)
    return {"wall_ms_per_frame": 1000 * wall / len(raw), "threads": threads, **summary}


def summarize(rows: list[dict]) -> list[dict]:
    """Per (config, stage): mean ms on detector frames, mean on the frames between, and the mean over all frames
    (what one frame costs on average); plus the stage "total" with the 95th centile of a frame's total."""
    out = []
    for config in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == config]
        per_frame: dict[int, dict] = {}
        for r in rs:
            f = per_frame.setdefault(int(r["frame"]), {"ran": int(r["detector_ran"]), "total": 0.0})
            f[r["stage"]] = float(r["ms"])
            f["total"] += float(r["ms"])
        det = [f for f in per_frame.values() if f["ran"]]
        rest = [f for f in per_frame.values() if not f["ran"]]
        every = list(per_frame.values())
        mean = lambda fs, key: float(np.mean([f.get(key, 0.0) for f in fs])) if fs else float("nan")
        p95 = lambda fs: float(np.percentile([f["total"] for f in fs], 95)) if fs else float("nan")
        for stage in STAGES + ["total"]:
            out.append({"config": config, "stage": stage, "frames": len(every),
                        "detector_frames_ms": mean(det, stage), "other_frames_ms": mean(rest, stage),
                        "mean_ms": mean(every, stage),
                        "detector_frames_p95": p95(det) if stage == "total" else "",
                        "other_frames_p95": p95(rest) if stage == "total" else "",
                        "lines": float(np.mean([int(r["lines"]) for r in rs])),
                        "points": float(np.mean([int(r["points"]) for r in rs]))})
    return out


def markdown(summary: list[dict], budget_ms: float | None = None) -> str:
    configs = sorted({r["config"] for r in summary})
    f = lambda v: "" if v == "" or v != v else f"{v:.1f}"
    lines = []
    for c in configs:
        rs = [r for r in summary if r["config"] == c]
        lines += [f"### {c} ({rs[0]['frames']} frames; {rs[0]['lines']:.0f} lines, {rs[0]['points']:.0f} points on average)",
                  "", "| stage | detector frames, ms | frames between, ms | mean per frame, ms |", "|---|---|---|---|"]
        for r in rs:
            lines.append(f"| {r['stage']} | {f(r['detector_frames_ms'])} | {f(r['other_frames_ms'])} | {f(r['mean_ms'])} |")
        tot = rs[-1]
        lines += ["", f"95th centile of a frame's total: detector frames {f(tot['detector_frames_p95'])} ms, "
                      f"frames between {f(tot['other_frames_p95'])} ms."
                      + (f" Budget {budget_ms:.0f} ms per frame." if budget_ms else ""), ""]
    return "\n".join(lines)
