"""Vectors carried between video frames (M2b, step 2). So far: the picture's motion, fitted from the vectors.

A control point measured in the next frame gives one number: how far its edge has moved along the normal (along the
edge nothing is observable: the aperture problem). One point says little about the motion; a few thousand, with
normals in all directions, fix a similarity (shift, rotation, zoom) by least squares:

    n_i · (D (x_i − c) + t) = m_i,   D = [[a, −r], [r, a]]

linear in (a, r, t). Points on things that do not follow the picture's motion (snow, a chance fit) are outliers:
Tukey's biweight on the residual, with the scale from the residuals themselves.

The fit is of the *change* against a predicted motion: the measurement band is a few pixels, so a large motion has
to be predicted (the previous frame's motion) and only its change measured. Measuring and fitting are repeated
from the improved motion until the correction is small.

Coordinates as everywhere: points (x, y) in pixels; a motion is (M, b) with x' = M x + b.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import refine

Motion = tuple[np.ndarray, np.ndarray]
IDENTITY: Motion = (np.eye(2), np.zeros(2))


@dataclass(frozen=True)
class Fit:
    motion: Motion       # the fitted change (or the whole motion, from estimate_motion)
    ok: bool             # enough points, in enough directions
    used: int            # points with a measurement
    inliers: int         # of those, with a weight above half
    rms: float           # weighted rms residual along the normals, px


def compose(second: Motion, first: Motion) -> Motion:
    """The motion `first`, then `second`."""
    return second[0] @ first[0], second[0] @ first[1] + second[1]


def apply(motion: Motion, xy: np.ndarray) -> np.ndarray:
    return xy @ motion[0].T + motion[1]


def rotate_normals(motion: Motion, normal: np.ndarray) -> np.ndarray:
    """Normals moved with the picture (a similarity keeps angles: the rotation part of M)."""
    return normal @ (motion[0] / np.sqrt(np.linalg.det(motion[0]))).T


def fit_similarity(xy: np.ndarray, normal: np.ndarray, offset: np.ndarray, weight: np.ndarray, centre: np.ndarray,
                   irls: int = 8, min_points: int = 12, floor: float = 0.05) -> Fit:
    """The similarity whose displacement, projected on each normal, is the measured offset (weight 0: no measurement).

    `floor` is the smallest residual scale, px: measurements are not better than that, and without it a perfect
    majority would reject everything else by ever finer margins."""
    sel = weight > 0
    n = int(sel.sum())
    bad = Fit(IDENTITY, False, n, 0, float("nan"))
    if n < min_points:
        return bad
    q = xy[sel] - centre
    scale = max(float(np.abs(q).max()), 1.0)   # a and r in px of displacement at the far points: well conditioned
    q = q / scale
    nx, ny = normal[sel, 0], normal[sel, 1]
    A = np.column_stack([nx * q[:, 0] + ny * q[:, 1], -nx * q[:, 1] + ny * q[:, 0], nx, ny])
    m, w0 = offset[sel], weight[sel]
    w, sol, res, robust = w0, np.zeros(4), m, np.ones(n)
    for _ in range(irls + 1):
        sw = np.sqrt(w)
        sol, _, rank, sv = np.linalg.lstsq(A * sw[:, None], m * sw, rcond=None)
        if rank < 4 or sv[-1] < 1e-6 * sv[0]:
            return bad   # all normals in one direction, or all points in one place
        res = m - A @ sol
        s = max(1.4826 * float(np.median(np.abs(res))), floor)
        u = np.clip(res / (4.685 * s), -1, 1)
        robust = (1 - u * u) ** 2
        w = w0 * robust
    a, r, tx, ty = sol
    D = np.array([[a, -r], [r, a]]) / scale
    M = np.eye(2) + D
    b = np.array([tx, ty]) - D @ centre
    inliers = int((robust > 0.5).sum())
    rms = float(np.sqrt((w * res * res).sum() / max(w.sum(), 1e-12)))
    return Fit((M, b), inliers >= min_points, n, inliers, rms)


def estimate_motion(luma: np.ndarray, xy: np.ndarray, normal: np.ndarray, offsets: np.ndarray,
                    p: refine.Params = refine.Params(), measurement: str = "ridge", predicted: Motion = IDENTITY,
                    rounds: int = 4, tol: float = 0.02) -> Fit:
    """The motion from the previous frame to this one (`luma`), from the previous frame's control points.

    `xy`, `normal`, `offsets`: the previous frame's refined points, as chains. `predicted`: where to start (the
    motion before this one); the true motion must be within about the band `p.radius` of it at most points.
    Stops when a round moves no point of the picture by more than `tol` px."""
    h, w = luma.shape
    centre = np.array([w / 2.0, h / 2.0])
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]])
    noise = refine.estimate_noise(luma)
    pc = refine._calibrated(luma, replace(p, t_floor=p.t_min), measurement, noise)
    margin = p.radius + p.window + 1
    motion = predicted
    fit = Fit(motion, False, 0, 0, float("nan"))
    for _ in range(rounds):
        pos = apply(motion, xy)
        nrm = rotate_normals(motion, normal)
        m, wt, _, sig, _ = refine._measure(luma, pos, nrm, offsets, pc, measurement, noise)
        inside = ((pos[:, 0] >= margin) & (pos[:, 0] < w - margin) & (pos[:, 1] >= margin) & (pos[:, 1] < h - margin))
        step = fit_similarity(pos, nrm, m, np.where(sig & inside, wt, 0.0), centre)
        if not step.ok:
            return replace(step, motion=motion, ok=False)
        motion = compose(step.motion, motion)
        fit = replace(step, motion=motion)
        if np.abs(apply(step.motion, corners) - corners).max() < tol:
            break
    return fit
