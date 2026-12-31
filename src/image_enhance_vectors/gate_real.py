"""Gate 2 (plan, section 11): ways of sharpening real video compared where there is no truth.

On a stretch of real video every method takes the eeye-corrected frames and returns frames of the same size:

  eeye                                    nothing done (the reference)
  unsharp:SIGMA:AMOUNT                    unsharp masking
  cannywarp:CSIGMA:LOW:SIGMA:STRENGTH     grid warp toward raw Canny pixels of each frame (redraw.py; the baseline)
  lines:MODEL:S:SIGMA:STRENGTH            grid warp toward lines fitted to a network's edge probability at 1/S,
                                          the probability averaged over time (EMA) before the lines are fitted

and is measured, per frame, by
  sharp_mean, sharp_p99   gradient magnitude of the output (mean and 99th percentile): how much sharper it is;
  changed                 mean absolute difference from the eeye frame;
  warp_err                flow warping error to the next frame (warp_error.py; flow from the raw frames, the same
                          for every method): steadiness, to be read beside sharpness, never alone;
  inliers_G, matches_G    ORB matches between frame t and t + G that pass the ratio test, and those that also fit
                          one fundamental matrix (RANSAC): whether sharpening helps or hurts matching.
There is no edge truth here, so nothing in this file says whether a sharpened edge is real.

A stretch (sequence, first frame, number of frames) is one piece of work: its rows are written to their own file
when it is finished, and a rerun with --resume skips the pieces already there.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import correct, detect, redraw, warp_error

GAPS = (1, 5, 20)
MATCH_EVERY = 5      # matching is measured from every fifth frame
ORB_FEATURES = 1000
RATIO = 0.75
RANSAC_PX = 2.0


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
            if kind == "lines" and len(rest) == 4:
                return Method(spec, kind, (rest[0], int(rest[1]), float(rest[2]), float(rest[3])))
        except ValueError:
            pass
        raise ValueError(f"cannot read method '{spec}' (see gate_real.py for the forms)")


class Runner:
    """One method applied frame by frame; keeps what the method carries between frames."""

    def __init__(self, m: Method, w: int, h: int, models: Path, ema: float, lp: redraw.LineParams):
        self.m, self.w, self.h, self.ema, self.lp = m, w, h, ema, lp
        self.p = None
        self.net = None
        self.info: dict = {}
        if m.kind == "lines":
            name, s = m.args[0], m.args[1]
            self.net = detect.Onnx(detect.model_path(name, w, h, s, models), s, lp.high)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        k, a = self.m.kind, self.m.args
        if k == "eeye":
            return frame
        if k == "unsharp":
            return redraw.unsharp(frame, a[0], a[1])
        if k == "cannywarp":
            edges = detect.Canny(1, a[0], a[1])(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            self.info = {"edge_px": int((edges > 0).sum())}
            return redraw.warp_to_edges(frame, redraw.mask_canvas(edges), a[2], a[3])
        p = self.net.probability(frame)
        self.p = p if self.p is None else self.ema * self.p + (1 - self.ema) * p
        lines = redraw.lines_from_probability(self.p, a[1], self.lp)
        self.info = {"lines": len(lines.lines), "bridges": len(lines.bridges)}
        return redraw.warp_to_edges(frame, lines.canvas(self.w, self.h), a[2], a[3])


def sharpness(frame: np.ndarray) -> tuple[float, float]:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    return float(mag.mean()), float(np.percentile(mag, 99))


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
              samples: Path | None = None, tag: str = "") -> list[dict]:
    """Rows (one per method and frame) for one stretch of raw frames."""
    cv2.setNumThreads(1)
    h, w = raw[0].shape[:2]
    eeye = correct.enhance(raw, still=False, fps=fps)
    corr = warp_error.correspondences(raw)
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    runners = [Runner(m, w, h, models, ema, lp) for m in methods]
    prev: list[np.ndarray | None] = [None] * len(methods)
    feats: list[deque] = [deque(maxlen=max(GAPS) + 1) for _ in methods]
    rows: list[dict] = []
    index: dict[tuple[int, int], dict] = {}
    for t, frame in enumerate(eeye):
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
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)

    def mean(rs, key):
        v = [float(r[key]) for r in rs if r[key] not in ("", None)]
        return float(np.mean(v)) if v else float("nan")

    base = by.get("eeye")
    out = []
    for spec, rs in by.items():
        row = {"method": spec, "frames": len(rs), "ms": mean(rs, "ms"), "sharp_mean": mean(rs, "sharp_mean"),
               "sharp_p99": mean(rs, "sharp_p99"), "changed": mean(rs, "changed"), "warp_err": mean(rs, "warp_err")}
        for g in GAPS:
            row[f"matches_{g}"], row[f"inliers_{g}"] = mean(rs, f"matches_{g}"), mean(rs, f"inliers_{g}")
        if base:
            for key in ("sharp_mean", "sharp_p99", "warp_err", *[f"inliers_{g}" for g in GAPS]):
                b = mean(base, key)
                row[f"{key}_vs_eeye"] = row[key] / b if b else float("nan")
        out.append(row)
    return out


def markdown(summary: list[dict]) -> str:
    head = ["method", "sharp mean ×", "sharp p99 ×", "warp err ×", *[f"inliers {g} ×" for g in GAPS], "changed", "ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in summary:
        cells = [r["method"]] + [f"{r.get(k + '_vs_eeye', float('nan')):.3f}" for k in
                                 ("sharp_mean", "sharp_p99", "warp_err", *[f"inliers_{g}" for g in GAPS])]
        lines.append("| " + " | ".join(cells + [f"{r['changed']:.2f}", f"{r['ms']:.1f}"]) + " |")
    return "\n".join(lines) + "\n"
