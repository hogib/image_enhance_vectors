"""Wall time of each stage of the tracked redraw on video, frame by frame (plan, section 11, gate 5).

What runs per frame is what gate_real.Runner runs for `steady:MODEL:S:K:SIGMA:STRENGTH`, in the same order, with a
clock around each stage:

  gray             the corrected frame to grey levels
  detector         the network's edge probability at 1/S (detector frames only: every K-th)
  lines: ridge, trace, fit, link, rest      lines fitted to the probability (detector frames only; link, the
                   bridges, is not run since 2027-01-01: the tracker does not use them)
  track: motion    corners followed from the previous frame and one similarity fitted
  track: measure   brightness profiles across every tracked point (twice per frame, all lines in one pass)
  track: doubles   lines lying along an older line dropped (counted apart only when the tracker works line by
                   line; when it handles all lines at once, its default, this is part of track: rest)
  track: rest      support, births, joins, fades
  canvas           the tracked points drawn on the warp's fine grid (direct=False only)
  warp             the grid warp of the frame toward the lines: from the line points themselves
                   (redraw.warp_to_lines), or with direct=False from the canvas (redraw.warp_to_edges)

Times are exclusive (a stage inside another is not counted twice). The first `warmup` frames are run and not
counted. The correction by eeye before all this is a separate program; its own time per frame is taken from the
summary it prints (time_eeye).

Live (time_live): the detector and the line fitting run in a process of their own, as beside a camera: the frames
come at `fps`, the frame's own path (gray, tracker, warp) never waits for the detector, a finished result is handed
to the tracker at the next frame with its age in frames, and the detector is started again on the current frame
(not sooner than K frames after its last start). What is measured: the frame path's time with the detector
working on other cores, and how old its results are when they arrive. The output of such a run depends on the
machine's timing and is not scored; scores come from a fixed delay (gate_real, the steady spec's :dN).

Nothing here changes what the pipeline computes: the stages are the package's own functions, wrapped while a clip
is timed and put back afterwards.
"""
from __future__ import annotations

import multiprocessing
import tempfile
import os
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from . import correct, detect, redraw, steady, vectorize
from .frames import from_yuv422, to_yuv422
from .timing import _StackClock

STAGES = ["gray", "detector", "lines: ridge", "lines: trace", "lines: fit", "lines: link", "lines: rest",
          "track: motion", "track: measure", "track: doubles", "track: rest", "canvas", "warp"]

_PATCHES = [(detect, "ridge", "lines: ridge"), (vectorize, "trace_chains", "lines: trace"),
            (redraw, "fit_chain", "lines: fit"), (redraw, "link", "lines: link"),
            (steady.Steady, "_move", "track: motion"), (steady, "measure", "track: measure"),
            (steady, "measure_all", "track: measure"), (steady, "measure_end_to_end", "track: measure"),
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
              direct: bool = True, motion_scale: int = 2, nearness: str = "map",
              tracker: dict | None = None) -> list[dict]:
    """Rows (frame, detector_ran, stage, ms, lines, points) for the counted frames of one clip of corrected frames."""
    cv2.setNumThreads(threads)
    net = detect.Onnx(model, s, 0.5, threads=threads)
    st = steady.Steady(steady.SteadyParams(motion_scale=motion_scale, nearness=nearness, **(tracker or {})))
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
                    detected = redraw.lines_from_probability(p, s, lp, bridges=False).lines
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


def _detector(conn, model: str, s: int, threads: int, lp: redraw.LineParams, cores: tuple = (),
              planes: tuple | None = None) -> None:
    """The detector's process: for each (frame number, frame) received, the lines fitted to it and the time taken.
    `cores`: the processor cores it may run on (empty: any), set before its threads are made. `planes`: (w, h) if
    the frames arrive as eeye's planar YUV 4:2:2 and the BGR picture for the network is made here."""
    if cores:
        os.sched_setaffinity(0, set(cores))
    cv2.setNumThreads(threads)
    net = detect.Onnx(Path(model), s, 0.5, threads=threads)
    conn.send("ready")
    while True:
        job = conn.recv()
        if job is None:
            return
        t, frame = job
        t0 = time.perf_counter()
        if planes:
            frame = from_yuv422(frame, *planes)
        lines = redraw.lines_from_probability(net.probability(frame), s, lp, bridges=False).lines
        conn.send((t, lines, 1000 * (time.perf_counter() - t0)))


def time_live(frames: list[np.ndarray], model: Path, s: int, k: int, sigma: float = 2.0, strength: float = 0.99, *,
              fps: float = 20.0, threads: int = 1, detector_threads: int = 3, warmup: int = 10, remember: int = 64,
              motion_scale: int = 2, nearness: str = "map", pin: tuple | None = None, whole: bool = False,
              luma: bool = False, tracker: dict | None = None,
              lp: redraw.LineParams = redraw.LineParams()) -> list[dict]:
    """Rows, one per counted frame: ms (the frame's own path), behind_ms (how late the frame was started against
    its time at `fps`), handed (a detector result was handed over at this frame), age (its age in frames),
    detector_ms (what the detector's process took for it), turnaround_ms (from sending the frame to having the
    result in the tracker), lines, points.
    `pin`: (cores of the frame path, cores of the detector's process), each a tuple of core numbers; None: the
    system places both.
    `whole`: `frames` are raw (uncorrected) BGR frames, and the frame's own path is the whole pipeline on a frame
    held as eeye holds it (planar YUV 4:2:2; made from `frames` beforehand, untimed): the eeye correction in this
    process on one thread, YUV to BGR, the tracker and the redraw, BGR back to YUV. The rows then also carry
    eeye_ms, to_bgr_ms and to_yuv_ms, parts of ms. The corrected frames are those of correct.enhance.
    `tracker`: further fields of steady.SteadyParams (corners_every, doubles_every).
    `luma` (with `whole`): the frame path stays on eeye's planes. The tracker reads the corrected luma plane, only
    that plane is warped and written back (to_yuv_ms; to_bgr_ms is 0), and the BGR picture for the network is made
    in the detector's process."""
    if luma and not whole:
        raise ValueError("luma needs whole")
    corrector = None
    if whole:
        h, w = frames[0].shape[:2]
        raw = [np.frombuffer(to_yuv422(f), np.uint8) for f in frames]
        corrector = correct.Corrector(w, h, fps, threads=1)
    before = os.sched_getaffinity(0) if pin else None
    if pin:
        os.sched_setaffinity(0, set(pin[0]))
    cv2.setNumThreads(threads)
    ctx = multiprocessing.get_context("spawn")
    conn, far = ctx.Pipe()
    worker = ctx.Process(target=_detector, args=(far, str(model), s, detector_threads, lp, tuple(pin[1]) if pin else (),
                               frames[0].shape[1::-1] if luma else None), daemon=True)
    worker.start()
    rows: list[dict] = []
    try:
        if conn.recv() != "ready":
            raise RuntimeError("the detector's process did not start")
        st = steady.Steady(steady.SteadyParams(motion_scale=motion_scale, nearness=nearness, **(tracker or {})), remember=remember)
        busy, last_start, sent_at = False, -k, 0.0
        start = time.perf_counter()
        for t, frame in enumerate(frames):
            due = start + t / fps
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            parts = {}
            if whole:
                fixed = corrector.correct(raw[t])
                ta = time.perf_counter()
                frame = fixed[:w * h].reshape(h, w) if luma else from_yuv422(fixed, w, h)
                parts = {"eeye_ms": 1000 * (ta - t0), "to_bgr_ms": 1000 * (time.perf_counter() - ta)}
            gray = frame if luma else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected, age, detector_ms, turnaround = None, 0, 0.0, 0.0
            if busy and conn.poll():
                of, lines, detector_ms = conn.recv()
                busy, turnaround = False, 1000 * (time.perf_counter() - sent_at)
                if t - of <= min(remember, t):           # older than the motions kept: dropped
                    detected, age = lines, t - of
            st.step(gray, detected, age)
            if not busy and t - last_start >= k:
                busy, last_start, sent_at = True, t, time.perf_counter()
                conn.send((t, fixed if luma else frame))
            redrawn = redraw.warp_to_lines(frame, *st.edges(), sigma, strength)
            if whole:
                tb = time.perf_counter()
                if luma:
                    fixed[:w * h] = redrawn.ravel()          # the frame out: the warped luma, the chroma as it was
                else:
                    to_yuv422(redrawn)
                parts["to_yuv_ms"] = 1000 * (time.perf_counter() - tb)
            t1 = time.perf_counter()
            if t >= warmup:
                rows.append({"frame": t, "ms": 1000 * (t1 - t0), "behind_ms": 1000 * max(t0 - due, 0.0),
                             "handed": int(detected is not None), "age": age, "detector_ms": detector_ms,
                             "turnaround_ms": turnaround, "lines": st.stats["lines"], "points": st.stats["points"],
                             **parts})
        conn.send(None)
        worker.join(timeout=30)
    finally:
        if worker.is_alive():
            worker.terminate()
        if before is not None:
            os.sched_setaffinity(0, before)
        if corrector is not None:
            corrector.close()
    return rows


def summarize_live(rows: list[dict], fps: float, budget_ms: float) -> list[dict]:
    """Per config: the frame path's time, how far the frames fell behind, and the detector's results as they came."""
    out = []
    for config in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == config]
        ms = np.array([float(r["ms"]) for r in rs])
        got = [r for r in rs if int(r["handed"])]
        col = lambda key: np.array([float(r[key]) for r in got]) if got else np.array([np.nan])
        seconds = (int(rs[-1]["frame"]) - int(rs[0]["frame"]) + 1) / fps + float(rs[-1]["behind_ms"]) / 1000
        out.append({"config": config, "frames": len(rs), "frame_ms_mean": float(ms.mean()),
                    "frame_ms_p95": float(np.percentile(ms, 95)), "over_budget": float((ms > budget_ms).mean()),
                    "behind_ms_last": float(rs[-1]["behind_ms"]), "frames_per_second": len(rs) / seconds,
                    "results": len(got), "results_per_second": len(got) / seconds,
                    "age_mean": float(col("age").mean()), "age_max": float(col("age").max()),
                    "detector_ms_mean": float(col("detector_ms").mean()),
                    "turnaround_ms_mean": float(col("turnaround_ms").mean()),
                    "turnaround_ms_p95": float(np.percentile(col("turnaround_ms"), 95)),
                    "lines": float(np.mean([int(r["lines"]) for r in rs])),
                    "points": float(np.mean([int(r["points"]) for r in rs]))})
        for key in ("eeye_ms", "to_bgr_ms", "to_yuv_ms"):            # the whole pipeline: its added parts
            if key in rs[0] and rs[0][key] not in ("", None):
                out[-1][key + "_mean"] = float(np.mean([float(r[key]) for r in rs]))
    return out


def markdown_live(summary: list[dict], fps: float, budget_ms: float) -> str:
    lines = [f"Frames due at {fps:g} a second; budget {budget_ms:.0f} ms a frame.", "",
             "| config | frame path, ms (mean, 95th) | frames over budget | frames a second reached | detector results "
             "a second | their age, frames (mean, max) | detector, ms | turnaround, ms (mean, 95th) | lines | points |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['config']} | {r['frame_ms_mean']:.1f}, {r['frame_ms_p95']:.1f} | {r['over_budget']:.2f} | "
                     f"{r['frames_per_second']:.1f} | {r['results_per_second']:.2f} | {r['age_mean']:.1f}, "
                     f"{r['age_max']:.0f} | {r['detector_ms_mean']:.0f} | {r['turnaround_ms_mean']:.0f}, "
                     f"{r['turnaround_ms_p95']:.0f} | {r['lines']:.0f} | {r['points']:.0f} |")
    for r in summary:
        if "eeye_ms_mean" in r:
            lines += ["", f"{r['config']}: the frame path is the whole pipeline on a frame in eeye's format; of its "
                      f"{r['frame_ms_mean']:.1f} ms the eeye correction is {r['eeye_ms_mean']:.1f}, YUV to BGR "
                      f"{r['to_bgr_ms_mean']:.1f}, BGR to YUV {r['to_yuv_ms_mean']:.1f}."]
    return "\n".join(lines) + "\n"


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
