"""Arm E on a synthetic still set (M2a): Canny at 1/s, vectorized and refined against full-resolution luma.

Detection runs on the camera's frame or the eeye-corrected frame (as arms A and C); refinement reads the raw frame's
linear luma (docs/PLAN.md, section 10, point 3) or, as the ablation, the linear luma of the detection input. Scale 1
is full-resolution Canny with vectors on top (section 10, point 2).

Swept: Canny's pre-smoothing sigma and low threshold, and the measurement (model fit, gradient peak, or "ridge":
model fit with the line model beside the step model); the
refinement's own parameters stay at their defaults, with the search band s + 1 px. As in M1, counts are summed over
the set and each arm is reported at its best setting over the whole set. For that setting, a 95 % interval of F from
resampling scenes (the scenes are the independent units, not the pixels).

Per row also: localization (squared distance and count of the refined points within 2 px of a truth edge).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import correct, metrics, refine, synth, vectorize
from .score import downscale
from .synth import Truth

KEY_FIELDS = ("input", "refine_on", "scale", "measurement", "sigma", "low", "d")
ARM_FIELDS = ("input", "refine_on", "scale", "measurement", "d")
SUM_FIELDS = ("matched", "n_pred", "n_truth", "loc_sse", "loc_n", "points", "points_kept")


@dataclass(frozen=True)
class Grid:
    scales: tuple[int, ...] = (1, 2, 4)
    sigmas: tuple[float, ...] = (0.0, 0.5, 1.0)
    lows: tuple[float, ...] = (40, 57, 80, 113, 160)
    measurements: tuple[str, ...] = ("model", "peak")
    refine_on: tuple[str, ...] = ("raw",)
    tolerances: tuple[float, ...] = (1.0, 2.0)


def score_scene(set_dir: Path, name: str, inputs: tuple[str, ...], grid: Grid, min_contrast: float,
                border: float) -> list[dict]:
    cv2.setNumThreads(1)
    img = cv2.imread(str(set_dir / f"{name}.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {set_dir / name}.png")
    truth = Truth.load(set_dir / f"{name}_truth.npz")
    frames = {"degraded": img}
    if "eeye" in inputs:
        frames["eeye"] = correct.enhance([img], still=True)[0]
    luma = {k: refine.linear_luma(v) for k, v in frames.items()}
    rows = []
    for inp in inputs:
        gray = cv2.cvtColor(frames[inp], cv2.COLOR_BGR2GRAY)
        for s in grid.scales:
            small = downscale(gray, s)
            params = refine.Params(radius=s + 1.0)
            for sigma in grid.sigmas:
                blurred = cv2.GaussianBlur(small, (0, 0), sigma) if sigma > 0 else small
                for low in grid.lows:
                    chains = vectorize.control_points(vectorize.trace_chains(cv2.Canny(blurred, low, 2 * low) > 0), s)
                    for on in grid.refine_on:
                        target = luma["degraded"] if on == "raw" else luma[inp]
                        for meas in grid.measurements:
                            r = refine.refine(target, chains, params, meas)
                            mask = refine.rasterize(r.polylines, truth.width, truth.height)
                            pts = np.concatenate(r.polylines) if r.polylines else np.zeros((0, 2))
                            loc = metrics.localization(pts, truth, d=2.0, min_contrast=min_contrast)
                            for d in grid.tolerances:
                                c = metrics.score_steps(mask, truth, d=d, min_contrast=min_contrast, border=border)
                                lines = metrics.line_detections(mask, truth, d=d, border=border)
                                row = {"scene": name, "input": inp, "refine_on": on, "scale": s, "measurement": meas,
                                       "sigma": sigma, "low": low, "d": d, "matched": c.matched, "n_pred": c.n_pred,
                                       "n_truth": c.n_truth, "loc_sse": float((loc ** 2).sum()), "loc_n": len(loc),
                                       "points": len(r.xy), "points_kept": int(r.kept.sum())}
                                visible = lines.contrast >= min_contrast
                                for wd in synth.CABLE_WIDTHS:
                                    sel = visible & (lines.width == wd)
                                    row[f"line_det_{wd:g}"] = int(lines.detected[sel].sum())
                                    row[f"line_n_{wd:g}"] = int(sel.sum())
                                rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    sums: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        acc = sums[tuple(r[k] for k in KEY_FIELDS)]
        acc["scenes"] += 1
        for k, v in r.items():
            if k in SUM_FIELDS or k.startswith("line_"):
                acc[k] += v
    out = []
    for key in sorted(sums):
        acc = sums[key]
        c = metrics.Counts(int(acc["matched"]), int(acc["n_pred"]), int(acc["n_truth"]))
        row: dict = dict(zip(KEY_FIELDS, key))
        row.update(scenes=int(acc["scenes"]), matched=c.matched, n_pred=c.n_pred, n_truth=c.n_truth,
                   precision=c.precision, recall=c.recall, f=c.f,
                   loc_rms=math.sqrt(acc["loc_sse"] / acc["loc_n"]) if acc["loc_n"] else math.nan,
                   kept_share=acc["points_kept"] / acc["points"] if acc["points"] else math.nan,
                   points_per_scene=acc["points"] / acc["scenes"])
        for wd in synth.CABLE_WIDTHS:
            n = acc[f"line_n_{wd:g}"]
            row[f"cable_recall_{wd:g}"] = acc[f"line_det_{wd:g}"] / n if n else math.nan
        out.append(row)
    return out


def bootstrap_f(counts: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the pooled F from resampling scenes; counts is (scenes, 3): matched, n_pred, n_truth."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), (n_boot, len(counts)))
    tot = counts[idx].sum(axis=1).astype(np.float64)
    p = np.divide(tot[:, 0], tot[:, 1], out=np.ones(n_boot), where=tot[:, 1] > 0)
    r = np.divide(tot[:, 0], tot[:, 2], out=np.ones(n_boot), where=tot[:, 2] > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(n_boot), where=p + r > 0)
    lo, hi = np.percentile(f, [2.5, 97.5])
    return float(lo), float(hi)


def best(agg: list[dict], rows: list[dict], grid: Grid) -> list[dict]:
    """Per arm (input, refine target, scale, measurement, d): the best setting over the set, its F interval, and
    whether it sits on the grid's edge."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in agg:
        groups[tuple(r[k] for k in ARM_FIELDS)].append(r)
    by_setting: dict[tuple, list[tuple]] = defaultdict(list)
    for r in rows:
        by_setting[tuple(r[k] for k in KEY_FIELDS)].append((r["matched"], r["n_pred"], r["n_truth"]))
    out = []
    for key in sorted(groups):
        r = dict(max(groups[key], key=lambda x: x["f"]))
        lo, hi = bootstrap_f(np.array(by_setting[tuple(r[k] for k in KEY_FIELDS)]))
        r["f_lo"], r["f_hi"] = lo, hi
        edge = []
        if len(grid.sigmas) > 1 and (r["sigma"] == max(grid.sigmas) or r["sigma"] == min(grid.sigmas) > 0):
            edge.append("sigma")
        if len(grid.lows) > 1 and r["low"] in (min(grid.lows), max(grid.lows)):
            edge.append("low")
        r["grid_edge"] = "+".join(edge)
        out.append(r)
    return out


def best_markdown(rows: list[dict]) -> str:
    widths = [f"{w:g}" for w in synth.CABLE_WIDTHS]
    head = (["input", "refined on", "s", "measurement", "d", "sigma", "low", "P", "R", "F (95 %)", "loc RMS px"]
            + [f"cable {w}px" for w in widths] + ["grid edge"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["input"], r["refine_on"], str(r["scale"]), r["measurement"], f"{r['d']:g}", f"{r['sigma']:g}",
                 f"{r['low']:g}", f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                 f"{r['f']:.3f} ({r['f_lo']:.3f}–{r['f_hi']:.3f})", f"{r['loc_rms']:.3f}"]
        cells += [f"{r[f'cable_recall_{w}']:.2f}" for w in widths] + [r["grid_edge"] or ""]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
