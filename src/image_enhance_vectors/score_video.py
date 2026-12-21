"""Arms on synthetic video (M0b): frames in order, eeye in video mode, accuracy and stability against exact truth.

Settings are not swept here: each arm runs at the Canny setting chosen for it on the synthetic stills (an M1 run's
best.csv), one row per (input, scale, d). Per frame and arm:

- **Accuracy:** step-edge counts as in M1 (metrics.score_steps), with marine snow as don't-care discs.
- **Blink:** each truth sample (stable id) that is valid in two consecutive frames is detected or not in each (an
  output edge pixel within d of it); blink is the share of such pairs whose state changed. An edge that flickers on
  and off scores high; it measures what a pilot sees as shimmering outlines.
- **Flicker:** the previous frame's edge pixels, moved by the true motion, against this frame's edge pixels, within
  the part of the picture both frames see and away from snow: the share of edge pixels (both directions) with no
  counterpart within 1 px. Unlike blink it needs no truth, so it is the same measurement real video gets (with flow
  in place of the true motion).
- **Cables:** recall along visible centrelines, by nominal width.

Latency is not measured here: the Python prototype's timing means nothing for the Pi (docs/PLAN.md, section 6).
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import correct, metrics, synth
from .score import downscale, upsample_thin
from .synth_video import VideoTruth, read_frames

FLICKER_TOL = 1.0
GROUP_FIELDS = ("input", "arm", "scale", "d")


def list_clips(set_dir: Path) -> list[str]:
    if not (set_dir / "DONE").exists():
        raise FileNotFoundError(f"{set_dir} has no DONE: not a finished synthetic video set")
    names = sorted(p.parent.name for p in set_dir.glob("*/truth.npz"))
    if not names:
        raise FileNotFoundError(f"no clips in {set_dir}")
    return names


def load_settings(best_csv: Path) -> list[dict]:
    with open(best_csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"no settings in {best_csv}")
    return [{"input": r["input"], "arm": r["arm"], "scale": int(r["scale"]), "d": float(r["d"]),
             "sigma": float(r["sigma"]), "low": float(r["low"])} for r in rows]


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


def score_clip(set_dir: Path, name: str, settings: list[dict], min_contrast: float, border: float) -> list[dict]:
    cv2.setNumThreads(1)
    clip_dir = set_dir / name
    vt = VideoTruth.load(clip_dir / "truth.npz")
    frames = {"degraded": read_frames(clip_dir)}
    if len(frames["degraded"]) != vt.n_frames:
        raise ValueError(f"{name}: {len(frames['degraded'])} frames, truth has {vt.n_frames}")
    if any(s["input"] == "eeye" for s in settings):
        frames["eeye"] = correct.enhance(frames["degraded"], still=False, fps=vt.fps)
    cam = vt.camera()
    w, h = vt.width, vt.height
    detectors = sorted({(s["input"], s["scale"], s["sigma"], s["low"]) for s in settings})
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
        edges = {}
        for key in detectors:
            inp, s, sigma, low = key
            g = downscale(cv2.cvtColor(frames[inp][t], cv2.COLOR_BGR2GRAY), s)
            if sigma > 0:
                g = cv2.GaussianBlur(g, (0, 0), sigma)
            edges[key] = upsample_thin(cv2.Canny(g, low, 2 * low) > 0, s)
        for k, st in enumerate(settings):
            key = (st["input"], st["scale"], st["sigma"], st["low"])
            e = edges[key]
            c = metrics.score_steps(e, truth, d=st["d"], min_contrast=min_contrast, border=border,
                                    dont_care_xy=snow[0], dont_care_r=snow[1])
            pred = metrics.mask_to_xy(e)
            tree = cKDTree(pred) if len(pred) else None
            det = (tree.query(valid_pix, k=1)[0] <= st["d"] + 1e-9) if tree is not None and len(valid_pix) \
                else np.zeros(len(valid_pix), bool)
            row = {"clip": name, "frame": t, **st, "matched": c.matched, "n_pred": c.n_pred, "n_truth": c.n_truth,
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
        key = tuple(r[k] for k in GROUP_FIELDS)
        acc = sums[key]
        acc["sigma"], acc["low"] = r["sigma"], r["low"]
        for k, v in r.items():
            if k in ("matched", "n_pred", "n_truth", "blink_changes", "blink_pairs", "flicker_unmatched",
                     "flicker_total") or k.startswith("line_"):
                acc[k] += v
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
                   flicker=acc["flicker_unmatched"] / acc["flicker_total"] if acc["flicker_total"] else math.nan)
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
    head = ["input", "arm", "s", "d", "sigma", "low", "P", "R", "F", "F per clip (min / med / max)", "blink",
            "flicker"] + [f"cable {k.rsplit('_', 1)[1]}px" for k in cable_cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in agg:
        cells = [r["input"], r["arm"], str(r["scale"]), f"{r['d']:g}", f"{r['sigma']:g}", f"{r['low']:g}",
                 f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f']:.3f}",
                 f"{r['f_clip_min']:.3f} / {r['f_clip_median']:.3f} / {r['f_clip_max']:.3f}",
                 f"{r['blink']:.3f}", f"{r['flicker']:.3f}"] + [f"{r[k]:.2f}" for k in cable_cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
