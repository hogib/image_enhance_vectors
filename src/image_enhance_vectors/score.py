"""Arms A and C (docs/PLAN.md, section 4) on a synthetic set: Canny at full resolution, and Canny at 1/s with its
edge map brought back to full resolution by nearest-neighbour upsampling and thinning.

Each arm runs on the camera's frame (`degraded`) and on the eeye-corrected frame (`eeye`, eeye's correction in
still mode at full resolution, then downscaled: step 1 before step 2 of the pipeline).

Canny's parameters are swept over a grid: Gaussian pre-smoothing sigma (in pixels of the resolution Canny runs at;
0 for none) and the low hysteresis threshold, with high = 2 x low. Counts are summed over the set for every setting,
and each arm is reported at the setting with the best F-measure over the whole set (one setting for all images, the
dev-optimal setting the plan asks for; never one per image). A best setting on the edge of the grid is flagged
(sigma 0 is a floor, not an edge).
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from . import correct, metrics, synth
from .synth import Truth

INPUTS = ("degraded", "eeye")
COUNT_FIELDS = ("matched", "n_pred", "n_truth")
KEY_FIELDS = ("input", "arm", "scale", "sigma", "low", "d")


@dataclass(frozen=True)
class Grid:
    scales: tuple[int, ...] = (1, 2, 4)
    # sigma 0: no smoothing beyond what INTER_AREA downscaling already does
    sigmas: tuple[float, ...] = (0.0, 0.5, 0.7, 1.0, 1.4, 2.0)
    lows: tuple[float, ...] = (10, 14, 20, 28, 40, 57, 80, 113, 160, 226, 320)
    tolerances: tuple[float, ...] = (1.0, 2.0)


def list_scenes(set_dir: Path) -> list[str]:
    if not (set_dir / "DONE").exists():
        raise FileNotFoundError(f"{set_dir} has no DONE: not a finished synthetic set")
    names = sorted(p.name[: -len("_truth.npz")] for p in set_dir.glob("*_truth.npz"))
    if not names:
        raise FileNotFoundError(f"no scenes in {set_dir}")
    return names


def downscale(gray: np.ndarray, s: int) -> np.ndarray:
    if s == 1:
        return gray
    h, w = gray.shape
    if h % s or w % s:
        raise ValueError(f"{w}x{h} is not divisible by {s}")
    return cv2.resize(gray, (w // s, h // s), interpolation=cv2.INTER_AREA)


def upsample_thin(edges: np.ndarray, s: int) -> np.ndarray:
    """A 1/s edge map at full resolution: each edge pixel becomes its s x s block, then the blocks are thinned to
    one-pixel lines. Low-res pixel j covers full-res [j s, (j + 1) s), so positions stay registered."""
    if s == 1:
        return edges
    return skeletonize(np.repeat(np.repeat(edges, s, axis=0), s, axis=1))


def _line_counts(det: metrics.LineDetections, min_contrast: float) -> dict:
    out = {}
    visible = det.contrast >= min_contrast
    for w in synth.CABLE_WIDTHS:
        sel = visible & (det.width == w)
        out[f"line_det_{w:g}"] = int(det.detected[sel].sum())
        out[f"line_n_{w:g}"] = int(sel.sum())
    return out


def score_scene(set_dir: Path, name: str, inputs: tuple[str, ...], grid: Grid, min_contrast: float,
                border: float) -> list[dict]:
    """Every setting of the grid on one scene: one row per (input, scale, sigma, low, d)."""
    cv2.setNumThreads(1)
    img = cv2.imread(str(set_dir / f"{name}.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {set_dir / name}.png")
    truth = Truth.load(set_dir / f"{name}_truth.npz")
    frames = {}
    for inp in inputs:
        if inp == "degraded":
            frames[inp] = img
        elif inp == "eeye":
            frames[inp] = correct.enhance([img], still=True)[0]
        else:
            raise ValueError(f"unknown input {inp!r}")
    rows = []
    for inp, frame in frames.items():
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for s in grid.scales:
            small = downscale(gray, s)
            for sigma in grid.sigmas:
                blurred = cv2.GaussianBlur(small, (0, 0), sigma) if sigma > 0 else small
                for low in grid.lows:
                    edges = upsample_thin(cv2.Canny(blurred, low, 2 * low) > 0, s)
                    for d in grid.tolerances:
                        c = metrics.score_steps(edges, truth, d=d, min_contrast=min_contrast, border=border)
                        lines = metrics.line_detections(edges, truth, d=d, border=border)
                        rows.append({"scene": name, "input": inp, "arm": "A" if s == 1 else "C", "scale": s,
                                     "sigma": sigma, "low": low, "d": d, "matched": c.matched, "n_pred": c.n_pred,
                                     "n_truth": c.n_truth, **_line_counts(lines, min_contrast)})
    return rows


def aggregate(rows: Iterable[dict]) -> list[dict]:
    """Counts summed over scenes for each setting, with precision, recall, F and cable recall per width."""
    sums: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        acc = sums[tuple(r[k] for k in KEY_FIELDS)]
        acc["scenes"] += 1
        for k, v in r.items():
            if k in COUNT_FIELDS or k.startswith("line_"):
                acc[k] += v
    out = []
    for key, acc in sums.items():
        c = metrics.Counts(acc["matched"], acc["n_pred"], acc["n_truth"])
        row: dict = dict(zip(KEY_FIELDS, key))
        row.update(scenes=acc["scenes"], matched=c.matched, n_pred=c.n_pred, n_truth=c.n_truth,
                   precision=c.precision, recall=c.recall, f=c.f)
        for w in synth.CABLE_WIDTHS:
            n = acc[f"line_n_{w:g}"]
            row[f"line_det_{w:g}"], row[f"line_n_{w:g}"] = acc[f"line_det_{w:g}"], n
            row[f"cable_recall_{w:g}"] = acc[f"line_det_{w:g}"] / n if n else math.nan
        out.append(row)
    return sorted(out, key=lambda r: tuple(r[k] for k in KEY_FIELDS))


def best(agg: list[dict], grid: Grid) -> list[dict]:
    """Per (input, arm, scale, d), the setting with the best F over the set; flags a best setting on the grid's
    edge, where the grid may be too narrow."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in agg:
        groups[(r["input"], r["arm"], r["scale"], r["d"])].append(r)
    out = []
    for key in sorted(groups):
        r = dict(max(groups[key], key=lambda x: x["f"]))
        edge = []
        # sigma 0 is a floor, not a grid edge: there is no less smoothing to try
        if len(grid.sigmas) > 1 and (r["sigma"] == max(grid.sigmas) or r["sigma"] == min(grid.sigmas) > 0):
            edge.append("sigma")
        if r["low"] in (min(grid.lows), max(grid.lows)) and len(grid.lows) > 1:
            edge.append("low")
        r["grid_edge"] = "+".join(edge)
        out.append(r)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def best_markdown(rows: list[dict]) -> str:
    widths = [f"{w:g}" for w in synth.CABLE_WIDTHS]
    head = ["input", "arm", "s", "d", "sigma", "low", "P", "R", "F"] + [f"cable {w}px" for w in widths] + ["grid edge"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["input"], r["arm"], str(r["scale"]), f"{r['d']:g}", f"{r['sigma']:g}", f"{r['low']:g}",
                 f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f']:.3f}"]
        cells += [f"{r[f'cable_recall_{w}']:.2f}" for w in widths] + [r["grid_edge"] or ""]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
