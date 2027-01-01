"""The redraw against exact truth and a sharp reference, on synthetic "seabed" video (plan, section 11).

gate_real.py compares sharpeners where there is no truth; this is the same comparison where there is. Each method
(the specs of gate_real.py) takes the eeye-corrected camera frames. Per frame it is scored on

  the lines it was warped toward (methods that warp):
    line_matched, line_pred, line_truth, line_inside   one-to-one matches within d px against the true step edges
        (metrics.score_steps: faint truth, cables and snow are don't-care, output on the texture inside objects is
        counted apart as line_inside). line_pred - line_matched is what was drawn where there is no edge: on
        background texture, on caustics, or beside an edge. For the tracked method the lines are those that pull
        (strength above PULL); held_* are the same counts for tracked lines that do not pull, which says whether
        the measured-step weight rejects the right ones.
  the picture:
    err         mean absolute difference from the reference: the sharp frame (the scene before the blur, without
                sensor noise) passed through the same eeye correction;
    edge_p, edge_r   Canny edges of the output against Canny edges of the reference, within EDGE_TOL px: the share
                of the output's edge pixels that the reference has, and of the reference's that the output has.
                1 - edge_p is the invented share. (The idea of scoring edge pixels of an enhanced frame against
                those of ground truth is ERQA's, Kirillova et al. 2022, known here from a subagent's reading only;
                this is not their implementation.)
    width, offset    at true step-edge points: the step's width in the output (height over steepest slope) and how
                far its steepest slope lies from the true edge, in pixels (medians). ref_width is the reference's.
    warp_err    flow warping error to the next frame (flow from the camera frames), as in gate_real.py.
Steadiness (warp_err) is to be read with correctness (line precision, edge_p, offset), never alone.

One clip is one piece of work, written to its own file when done; a rerun with the same arguments skips those.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import correct, detect, gate_real, metrics, redraw, synth_video, warp_error
from .intervals import Sums

PULL = 26            # canvas value (of 255) from which a tracked point counts as pulling: strength 0.1
EDGE_CANNY = (1.0, 40.0)
EDGE_TOL = 1.5
POINTS_MAX = 2000


def read_sharp(clip_dir: Path) -> list[np.ndarray]:
    files = sorted((clip_dir / "sharp").glob("*.jpg"))
    frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
    if not frames or any(f is None for f in frames):
        raise ValueError(f"{clip_dir} has no sharp reference frames (profile seabed writes them)")
    return frames


def edge_agreement(out_gray: np.ndarray, ref_edges: np.ndarray, ref_dist: np.ndarray) -> tuple[float, float, int]:
    """(share of the output's Canny pixels within EDGE_TOL of a reference edge, share of the reference's within
    EDGE_TOL of an output edge, number of output edge pixels)."""
    e = detect.Canny(1, *EDGE_CANNY)(out_gray) > 0
    n = int(e.sum())
    if n == 0:
        return float("nan"), 0.0 if ref_edges.any() else float("nan"), 0
    p = float((ref_dist[e] <= EDGE_TOL).mean())
    d_out = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)
    r = float((d_out[ref_edges] <= EDGE_TOL).mean()) if ref_edges.any() else float("nan")
    return p, r, n


def run_clip(clip_dir: Path, methods: list[gate_real.Method], models: Path = detect.MODELS_DIR, ema: float = 0.5,
             lp: redraw.LineParams = redraw.LineParams(), *, d: float = 2.0, min_contrast: float = 8.0,
             border: float = 4.0, frames: int = 0, samples: Path | None = None) -> list[dict]:
    """Rows (one per method and frame) for one seabed clip; `frames` > 0 takes only the first so many."""
    cv2.setNumThreads(1)
    vt = synth_video.VideoTruth.load(clip_dir / "truth.npz")
    objects = json.loads((clip_dir / "clip.json").read_text())["objects"]
    cam = vt.camera()
    raw, sharp = synth_video.read_frames(clip_dir), read_sharp(clip_dir)
    if len(raw) != vt.n_frames or len(sharp) != vt.n_frames:
        raise ValueError(f"{clip_dir}: {len(raw)} frames, {len(sharp)} sharp frames, truth has {vt.n_frames}")
    n = min(frames, vt.n_frames) if frames else vt.n_frames
    raw, sharp = raw[:n], sharp[:n]
    w, h = vt.width, vt.height
    eeye = correct.enhance(raw, still=False, fps=vt.fps)
    ref = correct.enhance(sharp, still=False, fps=vt.fps)
    corr = warp_error.correspondences(raw)
    probs = gate_real.Probabilities(w, h, models)
    runners = [gate_real.Runner(m, w, h, probs, ema, lp) for m in methods]
    prev: list[np.ndarray | None] = [None] * len(methods)
    rows: list[dict] = []
    index: dict[tuple[int, int], dict] = {}
    for t in range(n):
        truth, _, _ = vt.frame(t)
        snow_xy, snow_r = vt.dont_care(t)
        inner = synth_video.interior_mask(objects, cam, t, w, h)
        ref_gray = cv2.cvtColor(ref[t], cv2.COLOR_BGR2GRAY)
        ref_edges = detect.Canny(1, *EDGE_CANNY)(ref_gray) > 0
        ref_dist = cv2.distanceTransform((~ref_edges).astype(np.uint8), cv2.DIST_L2, 3)
        # true step-edge points for the profile measures: strong enough, away from the border and from snow
        xy = truth.step_xy.astype(np.float64)
        ok = (truth.step_contrast("water") >= min_contrast) & (xy[:, 0] > 10) & (xy[:, 0] < w - 10) \
            & (xy[:, 1] > 10) & (xy[:, 1] < h - 10)
        if len(snow_xy):
            ok &= ~metrics._near(xy, snow_xy, snow_r + 4.0)
        pts, nrm = xy[ok].astype(np.float32), truth.step_normal[ok].astype(np.float32)
        if len(pts) > POINTS_MAX:
            pick = np.linspace(0, len(pts) - 1, POINTS_MAX).round().astype(int)
            pts, nrm = pts[pick], nrm[pick]
        ref_width = float(np.median(gate_real.step_stats(gate_real.profiles(ref_gray, pts, nrm))[1])) if len(pts) else ""

        def counts(mask: np.ndarray) -> metrics.Counts:
            return metrics.score_steps(mask, truth, d=d, min_contrast=min_contrast, border=border,
                                       dont_care_xy=snow_xy, dont_care_r=snow_r, interior=inner)

        for k, run in enumerate(runners):
            out = run(eeye[t])
            out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            edge_p, edge_r, edge_n = edge_agreement(out_gray, ref_edges, ref_dist)
            row = {"method": methods[k].spec, "frame": t,
                   "err": float(np.abs(out_gray.astype(np.int16) - ref_gray).mean()),
                   "edge_p": edge_p, "edge_r": edge_r, "edge_n": edge_n, "n_points": len(pts),
                   "ref_width": ref_width, "width": "", "offset": "", "warp_err": "",
                   **{f"{a}_{b}": "" for a in ("line", "held") for b in ("matched", "pred", "truth", "inside")}}
            if len(pts):
                prof = gate_real.profiles(out_gray, pts, nrm)
                row["width"] = float(np.median(gate_real.step_stats(prof)[1]))
                row["offset"] = float(np.median(np.abs(gate_real.step_offset(prof))))
            if run.canvas is not None:
                pulling = gate_real.pixel_mask(run.canvas, h, w, PULL if run.held is not None else 1)
                c = counts(pulling)
                row.update(line_matched=c.matched, line_pred=c.n_pred, line_truth=c.n_truth, line_inside=c.inside)
                if run.held is not None:
                    c = counts((run.held > 0) & ~cv2.dilate(pulling.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
                    row.update(held_matched=c.matched, held_pred=c.n_pred, held_truth=c.n_truth, held_inside=c.inside)
            if prev[k] is not None:
                index[k, t - 1]["warp_err"] = float(warp_error.pair_errors([prev[k], out], corr[t - 1:t])[0])
            prev[k] = out
            index[k, t] = row
            rows.append(row)
            if samples is not None and t == n // 2:
                name = methods[k].spec.replace(":", "_").replace("/", "_")
                cv2.imwrite(str(samples / f"{clip_dir.name}_{name}.png"), out)
        if samples is not None and t == n // 2:
            cv2.imwrite(str(samples / f"{clip_dir.name}_reference.png"), ref[t])
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    return summary_of(Sums.of(rows, skip_nan=True, skip=("method", "frame", "clip"))) if rows else []


def summary_of(s: Sums) -> list[dict]:
    """`summarize` from the sums and counts (intervals.bootstrap summarizes its draws through this)."""
    base = "eeye" if "eeye" in s.methods else None
    out = []
    for spec in s.methods:
        frames = s.n(spec)
        row = {"method": spec, "frames": frames}
        for kind in ("line", "held"):
            m, p, t, i = (s.total(spec, f"{kind}_{x}") for x in ("matched", "pred", "truth", "inside"))
            pr, rc = (m / p if p else float("nan")), (m / t if t else float("nan"))
            row.update({f"{kind}_precision": pr, f"{kind}_recall": rc,
                        f"{kind}_f": 2 * pr * rc / (pr + rc) if pr + rc > 0 else float("nan"),
                        f"{kind}_false_px": (p - m) / frames if frames else float("nan"),
                        f"{kind}_inside_px": i / frames if frames else float("nan")})
        for key in ("err", "edge_p", "edge_r", "width", "offset", "ref_width", "warp_err"):
            row[key] = s.mean(spec, key)
        if base:
            for key in ("err", "width", "warp_err"):
                b = s.mean(base, key)
                row[f"{key}_vs_eeye"] = row[key] / b if b else float("nan")
        out.append(row)
    return out


INTERVAL_COLUMNS = [("line_precision", "line P"), ("line_recall", "line R"), ("line_false_px", "false line px"),
                    ("held_precision", "held P"), ("err_vs_eeye", "err ×"), ("edge_p", "edge P"), ("edge_r", "edge R"),
                    ("width_vs_eeye", "width ×"), ("offset", "offset px"), ("warp_err_vs_eeye", "warp err ×")]


def markdown(summary: list[dict]) -> str:
    head = ["method", "line P", "line R", "false line px", "held P", "err ×", "edge P", "edge R", "width ×",
            "offset px", "warp err ×"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda v: "" if v != v else f"{v:.3f}"
    for r in summary:
        lines.append("| " + " | ".join([r["method"], f(r["line_precision"]), f(r["line_recall"]),
                                        "" if r["line_false_px"] != r["line_false_px"] or r["line_precision"] != r["line_precision"]
                                        else f"{r['line_false_px']:.0f}",
                                        f(r["held_precision"]), f(r.get("err_vs_eeye", float("nan"))), f(r["edge_p"]),
                                        f(r["edge_r"]), f(r.get("width_vs_eeye", float("nan"))), f(r["offset"]),
                                        f(r.get("warp_err_vs_eeye", float("nan")))]) + " |")
    ref = summary[0]["ref_width"] if summary else float("nan")
    return "\n".join(lines) + f"\n\nreference width at true edges, pixels: {ref:.2f}\n"
