"""Arms on synthetic video (M0b): frames in order, eeye in video mode, accuracy and stability against exact truth.

Settings are not swept here: each arm runs at the Canny setting chosen for it on the synthetic stills (the best.csv
of a score run for arms A and C, of a score-refine run for arm E), one row per (input, arm, scale, measurement, d).
Arm E here is per frame, with no memory: every frame is detected, vectorized and refined from scratch against its
own raw linear luma, as on the stills (M2b, step 1: the baseline for vectors carried between frames). Arm T is arm
E's setting with the vectors carried between frames (track.Tracker; M2b, step 2): the detector runs every
`keyframe` frames, and the motion between frames is fitted from the vectors ("fit") or taken from the generator
("true", the oracle). With a CNN detector (detect.Onnx, `with_cnn`) the same three kinds of arm are D (the CNN's
map upsampled and thinned), F (vectors per frame) and T; `detector` names the network, `low` is its threshold,
and its `ms` includes the network's run on this machine, not on the Pi. Per frame and arm:

- **Accuracy:** step-edge counts as in M1 (metrics.score_steps), with marine snow as don't-care discs. With
  `interiors` (the default), unmatched output inside an object and away from true edges is surface texture: not
  counted as false, and reported on its own as `inside` (pixels per frame). Runs before 2026-12-23 counted it false.
- **Blink:** each truth sample (stable id) that is valid in two consecutive frames is detected or not in each (an
  output edge pixel within d of it); blink is the share of such pairs whose state changed. An edge that flickers on
  and off scores high; it measures what a pilot sees as shimmering outlines.
- **Flicker:** the previous frame's edge pixels, moved by the true motion, against this frame's edge pixels, within
  the part of the picture both frames see and away from snow: the share of edge pixels (both directions) with no
  counterpart within 1 px. Unlike blink it needs no truth, so it is the same measurement real video gets (with flow
  in place of the true motion).
- **Cables:** recall along visible centrelines, by nominal width.

Time: `ms` is the wall time of the arm's own work on the frame (grey conversion to edge mask; reading the frame,
the eeye correction and the raw frame's linear luma are not in it). It compares the arms of one run with each
other, under that run's load; it says nothing about the Pi (docs/PLAN.md, section 6).
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import correct, detect, metrics, refine, synth, track, vectorize
from .score import upsample_thin
from .synth_video import VideoTruth, interior_mask, read_frames

FLICKER_TOL = 1.0
GROUP_FIELDS = ("input", "arm", "scale", "measurement", "keyframe", "motion", "detector", "d")


def list_clips(set_dir: Path) -> list[str]:
    if not (set_dir / "DONE").exists():
        raise FileNotFoundError(f"{set_dir} has no DONE: not a finished synthetic video set")
    names = sorted(p.parent.name for p in set_dir.glob("*/truth.npz"))
    if not names:
        raise FileNotFoundError(f"no clips in {set_dir}")
    return names


def load_settings(best_csvs: Path | list[Path], measurements: tuple[str, ...] = ("ridge",)) -> list[dict]:
    """One setting per arm from each file. A score run's best.csv gives arms A and C (measurement ""); a
    score-refine run's gives arm E, for the listed measurements, refined on raw luma."""
    out = []
    for path in ([best_csvs] if isinstance(best_csvs, Path) else best_csvs):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"no settings in {path}")
        for r in rows:
            if "arm" in r:
                arm, meas = r["arm"], ""
            elif r["refine_on"] == "raw" and r["measurement"] in measurements:
                arm, meas = "E", r["measurement"]
            else:
                continue
            out.append({"input": r["input"], "arm": arm, "scale": int(r["scale"]), "measurement": meas,
                        "keyframe": 0, "motion": "", "detector": "canny", "d": float(r["d"]),
                        "sigma": float(r["sigma"]), "low": float(r["low"])})
    if not out:
        raise ValueError(f"no usable settings in {best_csvs}")
    return out


def with_tracked(settings: list[dict], keyframes: tuple[int, ...], motions: tuple[str, ...]) -> list[dict]:
    """The settings, and for every arm E one an arm T per keyframe interval and motion source."""
    out = list(settings)
    for st in settings:
        if st["arm"] == "E":
            out += [{**st, "arm": "T", "keyframe": k, "motion": m} for k in keyframes for m in motions]
    return out


def with_cnn(settings: list[dict], cnn: list[tuple[str, float]], scales: tuple[int, ...], inputs: tuple[str, ...],
             keyframes: tuple[int, ...], motions: tuple[str, ...], measurement: str = "ridge",
             tolerances: tuple[float, ...] = (1.0, 2.0)) -> list[dict]:
    """The settings, and for every (network, threshold), scale, input and tolerance: arm D (the network's map,
    upsampled and thinned), arm F (vectors per frame) and an arm T per keyframe interval and motion source."""
    out = list(settings)
    for name, threshold in cnn:
        for s in scales:
            for inp in inputs:
                for d in tolerances:
                    base = {"input": inp, "scale": s, "keyframe": 0, "motion": "", "detector": name, "d": d,
                            "sigma": 0.0, "low": threshold}
                    out.append({**base, "arm": "D", "measurement": ""})
                    out.append({**base, "arm": "F", "measurement": measurement})
                    out += [{**base, "arm": "T", "measurement": measurement, "keyframe": k, "motion": m}
                            for k in keyframes for m in motions]
    return out


def _key(st: dict) -> tuple:
    return (st["input"], st["arm"], st["scale"], st["sigma"], st["low"], st["measurement"], st["keyframe"],
            st["motion"], st["detector"])


def _inside(xy: np.ndarray, w: int, h: int, border: float) -> np.ndarray:
    return (xy[:, 0] >= border) & (xy[:, 0] < w - border) & (xy[:, 1] >= border) & (xy[:, 1] < h - border)


def _near_discs(xy: np.ndarray, centres: np.ndarray, radii: np.ndarray) -> np.ndarray:
    if not len(xy) or not len(centres):
        return np.zeros(len(xy), bool)
    return metrics._near(xy, centres, radii)


def flicker_counts(prev: np.ndarray, cur: np.ndarray, motion: tuple[np.ndarray, np.ndarray], w: int, h: int,
                   border: float, snow_prev: tuple[np.ndarray, np.ndarray],
                   snow_cur: tuple[np.ndarray, np.ndarray], tol: float = FLICKER_TOL) -> tuple[int, int]:
    """(edge pixels without a counterpart within tol, edge pixels compared), both directions, in the region both
    frames see and away from snow in either."""
    m, b = motion
    fwd = prev @ m.T + b
    back = (cur - b) @ np.linalg.inv(m).T
    keep_p = (_inside(fwd, w, h, border) & ~_near_discs(prev, *snow_prev) & ~_near_discs(fwd, *snow_cur))
    keep_c = (_inside(back, w, h, border) & ~_near_discs(cur, *snow_cur) & ~_near_discs(back, *snow_prev))
    a, c = fwd[keep_p], cur[keep_c]
    if not len(a) and not len(c):
        return 0, 0
    if not len(a) or not len(c):
        return len(a) + len(c), len(a) + len(c)
    da, _ = cKDTree(c).query(a, k=1)
    dc, _ = cKDTree(a).query(c, k=1)
    return int((da > tol).sum() + (dc > tol).sum()), len(a) + len(c)


def _valid_steps(truth: synth.Truth, sid: np.ndarray, snow: tuple[np.ndarray, np.ndarray], min_contrast: float,
                 border: float) -> tuple[np.ndarray, np.ndarray]:
    """Ids and pixel centres of the step samples a frame can be asked to detect."""
    xy = truth.step_xy.astype(np.float64)
    pix = np.floor(xy) + 0.5
    ok = _inside(pix, truth.width, truth.height, border) & (truth.step_contrast_water >= min_contrast)
    ok &= ~_near_discs(pix, snow[0], snow[1] + 1.0)
    return sid[ok], pix[ok]


def score_clip(set_dir: Path, name: str, settings: list[dict], min_contrast: float, border: float,
               interiors: bool = True, models: Path = detect.MODELS_DIR) -> list[dict]:
    cv2.setNumThreads(1)
    clip_dir = set_dir / name
    vt = VideoTruth.load(clip_dir / "truth.npz")
    objects = json.loads((clip_dir / "clip.json").read_text())["objects"] if interiors else None
    frames = {"degraded": read_frames(clip_dir)}
    if len(frames["degraded"]) != vt.n_frames:
        raise ValueError(f"{name}: {len(frames['degraded'])} frames, truth has {vt.n_frames}")
    if any(s["input"] == "eeye" for s in settings):
        frames["eeye"] = correct.enhance(frames["degraded"], still=False, fps=vt.fps)
    cam = vt.camera()
    w, h = vt.width, vt.height
    detectors = sorted({_key(s) for s in settings})
    cnn = {key: detect.Onnx(detect.model_path(key[8].removesuffix("+nms"), w, h, key[2], models), key[2], key[4],
                            nms=key[8].endswith("+nms"))
           for key in detectors if key[8] != "canny"}
    trackers = {key: track.Tracker(key[2], key[3], key[4], key[5], track.TrackParams(keyframe=key[6]),
                                   detector=cnn.get(key))
                for key in detectors if key[1] == "T"}
    widths = sorted(set(float(x) for x in np.unique(vt.line_width_w)) | set(synth.CABLE_WIDTHS))
    prev_edges: dict[tuple, np.ndarray] = {}
    prev_status: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    prev_snow = None
    rows = []
    for t in range(vt.n_frames):
        truth, sid, lid = vt.frame(t)
        snow = vt.dont_care(t)
        valid_ids, valid_pix = _valid_steps(truth, sid, snow, min_contrast, border)
        lxy = truth.line_xy.astype(np.float64)
        lok = (_inside(lxy, w, h, border) & (truth.line_contrast_water >= min_contrast)
               & ~_near_discs(lxy, snow[0], snow[1] + 1.0))
        inner = interior_mask(objects, cam, t, w, h) if objects is not None else None
        edges = {}
        ms: dict[tuple, float] = {}
        luma = None
        if any(key[1] in ("E", "F", "T") for key in detectors):
            luma = refine.linear_luma(frames["degraded"][t])
        for key in detectors:
            inp, arm, s, sigma, low, meas, _, motion, _ = key
            t0 = time.perf_counter()
            # the detector's input: grey for Canny, the colour picture for a network
            seen = frames[inp][t] if key in cnn else cv2.cvtColor(frames[inp][t], cv2.COLOR_BGR2GRAY)
            if arm == "T":
                true = cam.motion(t - 1, t) if motion == "true" and t > 0 else None
                edges[key] = refine.rasterize(trackers[key].step(luma, seen, true), w, h)
            else:
                low_res = cnn[key](seen) if key in cnn else detect.Canny(s, sigma, low)(seen)
                if arm in ("E", "F"):
                    chains = vectorize.control_points(vectorize.trace_chains(low_res), s)
                    r = refine.refine(luma, chains, refine.Params(radius=s + 1.0), meas)
                    edges[key] = refine.rasterize(r.polylines, w, h)
                else:
                    edges[key] = upsample_thin(low_res, s)
            ms[key] = 1e3 * (time.perf_counter() - t0)
        for k, st in enumerate(settings):
            key = _key(st)
            e = edges[key]
            c = metrics.score_steps(e, truth, d=st["d"], min_contrast=min_contrast, border=border,
                                    dont_care_xy=snow[0], dont_care_r=snow[1], interior=inner)
            pred = metrics.mask_to_xy(e)
            tree = cKDTree(pred) if len(pred) else None
            det = (tree.query(valid_pix, k=1)[0] <= st["d"] + 1e-9) if tree is not None and len(valid_pix) \
                else np.zeros(len(valid_pix), bool)
            row = {"clip": name, "frame": t, **st, "ms": ms[key], "matched": c.matched, "n_pred": c.n_pred, "n_truth": c.n_truth, "n_inside": c.inside,
                   "blink_changes": 0, "blink_pairs": 0, "flicker_unmatched": 0, "flicker_total": 0}
            if t > 0:
                pids, pdet = prev_status[k]
                _, ia, ib = np.intersect1d(pids, valid_ids, assume_unique=True, return_indices=True)
                row["blink_changes"] = int((pdet[ia] != det[ib]).sum())
                row["blink_pairs"] = len(ia)
                pin = metrics.mask_to_xy(prev_edges[key])
                pin = pin[_inside(pin, w, h, border)]
                cur = pred[_inside(pred, w, h, border)]
                assert prev_snow is not None
                u, n = flicker_counts(pin, cur, cam.motion(t - 1, t), w, h, border, prev_snow, snow)
                row["flicker_unmatched"], row["flicker_total"] = u, n
            prev_status[k] = (valid_ids, det)
            # cables, by nominal width
            ldet = np.zeros(int(lok.sum()), bool)
            if tree is not None and lok.any():
                ldet = tree.query(lxy[lok], k=1)[0] <= truth.line_width[lok] / 2 + st["d"] + 1e-9
            nominal = vt.line_width_w[lid][lok]
            for wd in widths:
                sel = nominal == wd
                row[f"line_det_{wd:g}"] = int(ldet[sel].sum())
                row[f"line_n_{wd:g}"] = int(sel.sum())
            rows.append(row)
        prev_edges = edges
        prev_snow = snow
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    sums: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    per_clip: dict[tuple, dict] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for r in rows:
        # the setting is part of the key: one detector may run at several thresholds
        key = tuple(r[k] for k in GROUP_FIELDS) + (r["sigma"], r["low"])
        acc = sums[key]
        acc["sigma"], acc["low"] = r["sigma"], r["low"]
        for k, v in r.items():
            if k in ("matched", "n_pred", "n_truth", "n_inside", "blink_changes", "blink_pairs", "flicker_unmatched",
                     "flicker_total") or k.startswith("line_"):
                acc[k] += v
        acc["ms"] += r.get("ms", math.nan)
        acc["frames"] += 1
        pc = per_clip[key][r["clip"]]
        pc[0] += r["matched"]
        pc[1] += r["n_pred"]
        pc[2] += r["n_truth"]
    out = []
    for key in sorted(sums):
        acc = sums[key]
        c = metrics.Counts(int(acc["matched"]), int(acc["n_pred"]), int(acc["n_truth"]))
        clip_f = sorted(metrics.Counts(*v).f for v in per_clip[key].values())
        row: dict = dict(zip(GROUP_FIELDS, key))
        row.update(sigma=acc["sigma"], low=acc["low"], clips=len(clip_f), precision=c.precision, recall=c.recall,
                   f=c.f, f_clip_min=clip_f[0], f_clip_median=float(np.median(clip_f)), f_clip_max=clip_f[-1],
                   blink=acc["blink_changes"] / acc["blink_pairs"] if acc["blink_pairs"] else math.nan,
                   flicker=acc["flicker_unmatched"] / acc["flicker_total"] if acc["flicker_total"] else math.nan,
                   ms=acc["ms"] / acc["frames"], inside=acc["n_inside"] / acc["frames"])
        for k in sorted(acc):
            if k.startswith("line_det_"):
                wd = k[len("line_det_"):]
                n = acc[f"line_n_{wd}"]
                row[f"cable_recall_{wd}"] = acc[k] / n if n else math.nan
        out.append(row)
    return out


def summary_markdown(agg: list[dict]) -> str:
    cable_cols = sorted({k for r in agg for k in r if k.startswith("cable_recall_")},
                        key=lambda k: float(k.rsplit("_", 1)[1]))
    head = ["input", "arm", "s", "measurement", "K", "motion", "detector", "d", "sigma", "low", "P", "R", "F",
            "F per clip (min / med / max)", "blink", "flicker", "ms", "inside px/frame"] + [f"cable {k.rsplit('_', 1)[1]}px" for k in cable_cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in agg:
        cells = [r["input"], r["arm"], str(r["scale"]), r["measurement"], str(r["keyframe"] or ""), r["motion"],
                 r["detector"], f"{r['d']:g}", f"{r['sigma']:g}",
                 f"{r['low']:g}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f']:.3f}",
                 f"{r['f_clip_min']:.3f} / {r['f_clip_median']:.3f} / {r['f_clip_max']:.3f}",
                 f"{r['blink']:.3f}", f"{r['flicker']:.3f}", f"{r['ms']:.1f}", f"{r['inside']:.1f}"] + [f"{r[k]:.2f}" for k in cable_cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
