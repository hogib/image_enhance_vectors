"""Synthetic underwater scenes whose edges are known exactly (docs/PLAN.md, section 3).

Conventions, used throughout the repository:
- Points are (x, y) in continuous full-resolution pixel coordinates. Pixel (row i, column j) covers
  [j, j+1) x [i, i+1); its centre is (j + 0.5, i + 0.5).
- A scene is rendered in linear RGB, then degraded by a water model, then encoded as 8-bit sRGB.

Rendering is analytic: each shape has a signed distance d (negative inside), and a pixel's coverage is the 1-D box
filter of the boundary along its normal, clip(0.5 - d, 0, 1). For a straight edge the 50 % level of the rendered
step lies on the true edge, so edge positions are known to well under a tenth of a pixel; no supersampling.

Two kinds of truth, both stored as dense samples along the geometry (every SAMPLE_STEP px) with unit normals:
- step edges: visible boundaries of polygons and ellipses (occluded parts dropped);
- lines: centrelines of thin cables, with their width. A cable of width 0.5-2 px is a ridge rather than a step, so it
  is scored by recall along its centreline (metrics.line_detections), not as step edges.
Each sample carries its luma contrast in the clean scene and in the degraded scene before noise, in 8-bit luma
levels, so scoring can leave edges nobody could see out of the truth.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

# Seed ranges, fixed before the first run (docs/PLAN.md, section 3). Dev and test never share a seed.
DEV_SEEDS = range(0, 1_000_000)
TEST_SEEDS = range(1_000_000, 2_000_000)

SAMPLE_STEP = 0.2       # px between truth samples along the geometry
CONTRAST_PROBE = 3.0    # px each side of a step edge (beyond half the width for a line) where contrast is measured
OCCLUSION_MARGIN = 1.0  # px: a boundary within this of a nearer shape is ambiguous and dropped from the truth
CABLE_WIDTHS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


# --- Coverage ------------------------------------------------------------------------------------------------------

def coverage_edge(d: np.ndarray) -> np.ndarray:
    """Coverage of a pixel whose centre is at signed distance d from a boundary (negative inside)."""
    return np.clip(0.5 - d, 0.0, 1.0)


def coverage_band(d: np.ndarray, width: float) -> np.ndarray:
    """Coverage of a pixel whose centre is at distance d from the centreline of a band `width` px wide.

    The overlap of [d - 0.5, d + 0.5] with [-width/2, width/2], so a band narrower than a pixel peaks at `width`.
    """
    d = np.abs(d)
    h = width / 2
    return np.clip(np.minimum(d + 0.5, h) - np.maximum(d - 0.5, -h), 0.0, 1.0)


# --- Geometry ------------------------------------------------------------------------------------------------------

def _rot(theta: float) -> np.ndarray:
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])


class Polygon:
    kind = "polygon"

    def __init__(self, vertices: np.ndarray):
        v = np.asarray(vertices, np.float64)
        x, y = v[:, 0], v[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        self.v = v if area > 0 else v[::-1].copy()  # positive shoelace area: outward normal of edge e is (e_y, -e_x)

    def sdf(self, p: np.ndarray) -> np.ndarray:
        v, w = self.v, np.roll(self.v, -1, axis=0)
        d2 = np.full(len(p), np.inf)
        inside = np.zeros(len(p), bool)
        px, py = p[:, 0], p[:, 1]
        for a, b in zip(v, w):
            e = b - a
            ap = p - a
            t = np.clip((ap @ e) / (e @ e), 0.0, 1.0)
            q = ap - t[:, None] * e
            d2 = np.minimum(d2, np.einsum("ij,ij->i", q, q))
            crosses = (a[1] > py) != (b[1] > py)
            if e[1] != 0:
                x_int = a[0] + (py - a[1]) * e[0] / e[1]
                inside ^= crosses & (px < x_int)
        d = np.sqrt(d2)
        return np.where(inside, -d, d)

    def bbox(self) -> tuple[float, float, float, float]:
        return (*self.v.min(axis=0), *self.v.max(axis=0))

    def boundary(self, step: float = SAMPLE_STEP) -> tuple[np.ndarray, np.ndarray]:
        pts, nrm = [], []
        for a, b in zip(self.v, np.roll(self.v, -1, axis=0)):
            e = b - a
            length = float(np.hypot(*e))
            n = max(1, math.ceil(length / step))
            t = (np.arange(n) + 0.5) / n
            pts.append(a + t[:, None] * e)
            nrm.append(np.tile([e[1] / length, -e[0] / length], (n, 1)))
        return np.concatenate(pts), np.concatenate(nrm)

    def moved(self, s: float, theta: float, shift: np.ndarray) -> "Polygon":
        """The polygon under p -> s R(theta) p + shift (a similarity: zoom, rotation, shift)."""
        return Polygon(self.v @ (s * _rot(theta)).T + shift)

    def record(self) -> dict:
        return {"kind": self.kind, "vertices": self.v.round(4).tolist()}


class Ellipse:
    kind = "ellipse"

    def __init__(self, cx: float, cy: float, a: float, b: float, theta: float):
        self.c = np.array([cx, cy])
        self.a, self.b, self.theta = a, b, theta
        self.R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])

    def _local(self, p: np.ndarray) -> np.ndarray:
        return (p - self.c) @ self.R  # rows: (u, v) in the ellipse's own axes

    def sdf(self, p: np.ndarray) -> np.ndarray:
        # First-order distance from g = sqrt((u/a)^2 + (v/b)^2) - 1: exact on the boundary, and accurate within the
        # half pixel that sets coverage, for the radii of curvature generated here (>= 15 px).
        uv = self._local(p)
        u, v = uv[:, 0], uv[:, 1]
        g = np.sqrt((u / self.a) ** 2 + (v / self.b) ** 2)
        grad = np.sqrt((u / self.a**2) ** 2 + (v / self.b**2) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (g - 1.0) * g / grad
        return np.where(grad > 1e-12, d, -min(self.a, self.b))

    def bbox(self) -> tuple[float, float, float, float]:
        r = max(self.a, self.b)
        return self.c[0] - r, self.c[1] - r, self.c[0] + r, self.c[1] + r

    def boundary(self, step: float = SAMPLE_STEP) -> tuple[np.ndarray, np.ndarray]:
        perimeter = math.pi * (3 * (self.a + self.b) - math.sqrt((3 * self.a + self.b) * (self.a + 3 * self.b)))
        n_fine = max(64, math.ceil(4 * perimeter / step))
        t = np.linspace(0.0, 2 * math.pi, n_fine + 1)
        local = np.column_stack([self.a * np.cos(t), self.b * np.sin(t)])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(local, axis=0).T))])
        n = max(8, math.ceil(s[-1] / step))
        su = (np.arange(n) + 0.5) * s[-1] / n
        tu = np.interp(su, s, t)
        local = np.column_stack([self.a * np.cos(tu), self.b * np.sin(tu)])
        grad = np.column_stack([local[:, 0] / self.a**2, local[:, 1] / self.b**2])
        grad /= np.linalg.norm(grad, axis=1, keepdims=True)
        return local @ self.R.T + self.c, grad @ self.R.T

    def moved(self, s: float, theta: float, shift: np.ndarray) -> "Ellipse":
        c = s * _rot(theta) @ self.c + shift
        return Ellipse(float(c[0]), float(c[1]), self.a * s, self.b * s, self.theta + theta)

    def record(self) -> dict:
        return {"kind": self.kind, "center": self.c.round(4).tolist(), "axes": [round(self.a, 4), round(self.b, 4)],
                "theta": round(self.theta, 6)}


class Cable:
    kind = "cable"

    def __init__(self, points: np.ndarray, width: float):
        self.p = np.asarray(points, np.float64)
        self.width = float(width)

    def distance(self, q: np.ndarray) -> np.ndarray:
        """Unsigned distance from each point to the centreline."""
        d2 = np.full(len(q), np.inf)
        for a, b in zip(self.p[:-1], self.p[1:]):
            e = b - a
            aq = q - a
            t = np.clip((aq @ e) / (e @ e), 0.0, 1.0)
            r = aq - t[:, None] * e
            d2 = np.minimum(d2, np.einsum("ij,ij->i", r, r))
        return np.sqrt(d2)

    def sdf(self, q: np.ndarray) -> np.ndarray:
        return self.distance(q) - self.width / 2

    def centreline(self, step: float = SAMPLE_STEP) -> tuple[np.ndarray, np.ndarray]:
        pts, nrm = [], []
        for a, b in zip(self.p[:-1], self.p[1:]):
            e = b - a
            length = float(np.hypot(*e))
            n = max(1, math.ceil(length / step))
            t = (np.arange(n) + 0.5) / n
            pts.append(a + t[:, None] * e)
            nrm.append(np.tile([e[1] / length, -e[0] / length], (n, 1)))
        return np.concatenate(pts), np.concatenate(nrm)

    def moved(self, s: float, theta: float, shift: np.ndarray) -> "Cable":
        return Cable(self.p @ (s * _rot(theta)).T + shift, self.width * s)

    def record(self) -> dict:
        return {"kind": self.kind, "points": self.p.round(4).tolist(), "width": self.width}


# --- Truth ---------------------------------------------------------------------------------------------------------

@dataclass
class Truth:
    width: int
    height: int
    step_xy: np.ndarray              # (N, 2) float32
    step_normal: np.ndarray          # (N, 2) float32, unit
    step_contrast_clean: np.ndarray  # (N,) float32, 8-bit luma levels
    step_contrast_water: np.ndarray  # (N,) float32, degraded scene before noise
    step_shape: np.ndarray           # (N,) int16, index of the shape in the scene record
    line_xy: np.ndarray              # (M, 2) float32, cable centrelines
    line_normal: np.ndarray          # (M, 2) float32
    line_width: np.ndarray           # (M,) float32, px
    line_contrast_clean: np.ndarray  # (M,) float32
    line_contrast_water: np.ndarray  # (M,) float32
    line_cable: np.ndarray           # (M,) int16, index of the cable in the scene record

    def step_contrast(self, which: str) -> np.ndarray:
        return {"clean": self.step_contrast_clean, "water": self.step_contrast_water}[which]

    def line_contrast(self, which: str) -> np.ndarray:
        return {"clean": self.line_contrast_clean, "water": self.line_contrast_water}[which]

    def save(self, path: Path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, size=np.array([self.width, self.height]), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Truth":
        with np.load(path) as z:
            w, h = (int(v) for v in z["size"])
            return cls(width=w, height=h, **{k: z[k] for k in z.files if k != "size"})


@dataclass
class Scene:
    seed: int
    degraded: np.ndarray        # BGR uint8: the camera's frame
    degraded_clean: np.ndarray  # BGR uint8: the same before noise and JPEG (for inspection, not for methods)
    clean: np.ndarray           # BGR uint8: the scene without water
    truth: Truth
    record: dict
    objects: list = field(default_factory=list, repr=False)  # the geometry, in painting order (not saved)


# --- Colour --------------------------------------------------------------------------------------------------------

def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def luma_255(srgb: np.ndarray) -> np.ndarray:
    """BT.601 luma of an sRGB float image (RGB order, [0, 1]) in 8-bit levels."""
    return 255.0 * (0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2])


def to_bgr_u8(srgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])


# --- Scene generation ----------------------------------------------------------------------------------------------

def _smooth_noise(rng: np.random.Generator, h: int, w: int, cell: float) -> np.ndarray:
    """Zero-mean noise with features about `cell` px across, scaled to unit standard deviation."""
    gh, gw = max(2, math.ceil(h / cell) + 1), max(2, math.ceil(w / cell) + 1)
    n = cv2.resize(rng.standard_normal((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    s = float(n.std())
    return (n - n.mean()) / s if s > 0 else n


def _fine_noise(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
    s = float(n.std())
    return n / s if s > 0 else n


def _grid(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5])


def _clip_box(box: tuple[float, float, float, float], w: int, h: int, margin: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return (max(0, math.floor(x0 - margin)), max(0, math.floor(y0 - margin)),
            min(w, math.ceil(x1 + margin)), min(h, math.ceil(y1 + margin)))


def _random_colour(rng: np.random.Generator, bg: np.ndarray, low: bool) -> np.ndarray:
    """An sRGB colour whose BT.601 luma differs from the background's by a drawn amount.

    Luma is set explicitly because detectors see luma: random RGB colours are often near-isoluminant, which left
    half the truth below 10 levels of luma contrast. `low` draws a faint difference (underwater scenes are full of
    those). The difference is to the background colour; over other shapes it varies, and the truth records it.
    """
    weights = np.array([0.299, 0.587, 0.114])
    c = rng.uniform(0.08, 0.92, 3)
    dl = rng.choice([-1, 1]) * (rng.uniform(0.02, 0.08) if low else rng.uniform(0.08, 0.5))
    target = float(np.clip(bg @ weights + dl, 0.05, 0.95))
    return np.clip(c + (target - c @ weights), 0.02, 0.98)


def _random_shape(rng: np.random.Generator, w: int, h: int, size_ref: float | None = None) -> Polygon | Ellipse:
    """A shape centred anywhere in a w x h area, its size relative to size_ref (default: the smaller side)."""
    cx, cy = rng.uniform(-0.05 * w, 1.05 * w), rng.uniform(-0.05 * h, 1.05 * h)
    r = rng.uniform(0.03, 0.22) * (min(w, h) if size_ref is None else size_ref) + 15
    if rng.random() < 0.55:
        k = int(rng.integers(3, 9))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        rad = r * rng.uniform(0.45, 1.0, k)
        return Polygon(np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)]))
    a = r
    b = max(15.0, r * rng.uniform(0.35, 1.0))
    return Ellipse(cx, cy, a, b, rng.uniform(0, math.pi))


def _random_cable(rng: np.random.Generator, w: int, h: int) -> Cable:
    # A sagging cable across the frame: a quadratic Bezier between two points on opposite borders.
    if rng.random() < 0.5:
        p0 = np.array([-10.0, rng.uniform(0, h)])
        p2 = np.array([w + 10.0, rng.uniform(0, h)])
    else:
        p0 = np.array([rng.uniform(0, w), -10.0])
        p2 = np.array([rng.uniform(0, w), h + 10.0])
    mid = (p0 + p2) / 2
    span = float(np.hypot(*(p2 - p0)))
    normal = np.array([-(p2 - p0)[1], (p2 - p0)[0]]) / span
    p1 = mid + normal * rng.uniform(-0.25, 0.25) * span
    t = np.linspace(0, 1, 65)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
    return Cable(pts, float(rng.choice(CABLE_WIDTHS)))


def _sample_bilinear(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return map_coordinates(img, [xy[:, 1] - 0.5, xy[:, 0] - 0.5], order=1, mode="nearest")


def _in_frame(xy: np.ndarray, w: int, h: int) -> np.ndarray:
    return (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)


def generate(seed: int, width: int = 1280, height: int = 720, *, jpeg: bool | None = None) -> Scene:
    """One scene, entirely determined by `seed`, `width`, `height` (and `jpeg`, if forced)."""
    rng = np.random.default_rng(seed)
    w, h = width, height

    # Background: a colour with a vertical gradient (light from above) and soft texture, at long range.
    bg_srgb = rng.uniform(0.15, 0.75, 3)
    grad = rng.uniform(0.0, 0.4)
    yy = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    bg_tex = 1 + rng.uniform(0.0, 0.12) * _smooth_noise(rng, h, w, rng.uniform(40, 160))
    bg_tex += rng.uniform(0.0, 0.05) * _fine_noise(rng, h, w)
    img = srgb_to_linear(bg_srgb)[None, None, :] * ((1 - grad * yy) * bg_tex)[..., None]
    img = img.astype(np.float32)
    z_bg = rng.uniform(6.0, 15.0)
    zmap = np.full((h, w), z_bg, np.float32)

    # Shapes, far to near in painting order, then cables, nearest of all.
    n_shapes = int(rng.integers(6, 15))
    ranges = np.sort(rng.uniform(1.0, 8.0, n_shapes))[::-1]
    objects: list[Polygon | Ellipse | Cable] = []
    records: list[dict] = []
    for k in range(n_shapes):
        shape = _random_shape(rng, w, h)
        colour = _random_colour(rng, bg_srgb, low=bool(rng.random() < 0.3))
        amp_lo, amp_hi = rng.uniform(0.0, 0.15), rng.uniform(0.0, 0.06)
        cell = rng.uniform(15, 80)
        x0, y0, x1, y1 = _clip_box(shape.bbox(), w, h, 2)
        if x1 > x0 and y1 > y0:
            cov = coverage_edge(shape.sdf(_grid(x0, y0, x1, y1))).reshape(y1 - y0, x1 - x0).astype(np.float32)
            tex = 1 + amp_lo * _smooth_noise(rng, y1 - y0, x1 - x0, cell) + amp_hi * _fine_noise(rng, y1 - y0, x1 - x0)
            fill = srgb_to_linear(colour).astype(np.float32)[None, None, :] * tex[..., None]
            sub = img[y0:y1, x0:x1]
            sub += (fill - sub) * cov[..., None]
            zsub = zmap[y0:y1, x0:x1]
            zsub += (ranges[k] - zsub) * cov
        objects.append(shape)
        records.append({**shape.record(), "colour_srgb": colour.round(4).tolist(), "range_m": round(float(ranges[k]), 3),
                        "texture": [round(amp_lo, 4), round(amp_hi, 4), round(cell, 2)]})

    n_cables = int(rng.integers(1, 4))
    for _ in range(n_cables):
        cable = _random_cable(rng, w, h)
        colour = _random_colour(rng, bg_srgb, low=bool(rng.random() < 0.3))
        z = rng.uniform(0.8, 4.0)
        # Coverage gathered segment box by segment box, from the distance to the whole cable, so boxes that overlap
        # agree; then composited once.
        cov = np.zeros((h, w), np.float32)
        for a, b in zip(cable.p[:-1], cable.p[1:]):
            box = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
            x0, y0, x1, y1 = _clip_box(box, w, h, cable.width / 2 + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            c = coverage_band(cable.distance(_grid(x0, y0, x1, y1)), cable.width).reshape(y1 - y0, x1 - x0)
            np.maximum(cov[y0:y1, x0:x1], c.astype(np.float32), out=cov[y0:y1, x0:x1])
        target = srgb_to_linear(colour).astype(np.float32)
        img += (target[None, None, :] - img) * cov[..., None]
        zmap += (z - zmap) * cov
        objects.append(cable)
        records.append({**cable.record(), "colour_srgb": colour.round(4).tolist(), "range_m": round(float(z), 3)})

    clean_srgb = linear_to_srgb(img).astype(np.float32)
    degraded_lin_clean, water = _water(rng, img, zmap)
    degraded_clean_srgb = linear_to_srgb(degraded_lin_clean).astype(np.float32)
    degraded_u8, camera = _camera(rng, degraded_lin_clean, jpeg)

    truth = _truth(objects, w, h, luma_255(clean_srgb), luma_255(degraded_clean_srgb))
    record = {"seed": seed, "width": w, "height": h, "background": {"colour_srgb": bg_srgb.round(4).tolist(),
              "gradient": round(grad, 4), "range_m": round(z_bg, 3)}, "objects": records, "water": water,
              "camera": camera, "n_step_samples": int(len(truth.step_xy)), "n_line_samples": int(len(truth.line_xy))}
    return Scene(seed, degraded_u8, to_bgr_u8(degraded_clean_srgb), to_bgr_u8(clean_srgb), truth, record, objects)


def _water(rng: np.random.Generator, img: np.ndarray, zmap: np.ndarray) -> tuple[np.ndarray, dict]:
    """Attenuation, veiling light, uneven illumination and forward-scatter blur; auto-exposed. Linear RGB out."""
    h, w = zmap.shape
    beta = np.array([rng.uniform(0.25, 0.6), rng.uniform(0.04, 0.15), rng.uniform(0.04, 0.15)])  # 1/m, R G B
    veil = np.array([rng.uniform(0.01, 0.08), rng.uniform(0.10, 0.40), rng.uniform(0.12, 0.45)])
    if rng.random() < 0.5:  # artificial light: a spot that falls off towards the edges of the frame
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        s = rng.uniform(0.35, 0.9) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        light = 0.35 + 0.65 * np.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (2 * s * s))
        light_rec = {"kind": "spot", "center": [round(cx, 2), round(cy, 2)], "sigma": round(s, 2)}
    else:
        light = np.ones((h, w), np.float32)
        light_rec = {"kind": "uniform"}
    t = np.exp(-beta[None, None, :] * zmap[..., None]).astype(np.float32)
    out = img * light[..., None] * t + veil[None, None, :].astype(np.float32) * (1 - t)
    sigma = rng.uniform(0.4, 1.5)
    out = cv2.GaussianBlur(out, (0, 0), sigma)
    exposure = float(np.clip(0.85 / max(float(np.percentile(out, 99.5)), 1e-6), 0.5, 20.0))
    out = np.clip(out * exposure, 0.0, 1.0)
    return out, {"beta_per_m": beta.round(4).tolist(), "veil_linear": veil.round(4).tolist(), "light": light_rec,
                 "blur_sigma_px": round(sigma, 4), "exposure": round(exposure, 4)}


def _camera(rng: np.random.Generator, lin: np.ndarray, jpeg: bool | None) -> tuple[np.ndarray, dict]:
    """Poisson-Gaussian sensor noise, sRGB encoding, 8 bits, and JPEG on some frames."""
    photons = rng.uniform(300, 3000)  # at full scale
    read = rng.uniform(0.001, 0.006)
    noisy = rng.poisson(lin * photons).astype(np.float32) / photons
    noisy += rng.normal(0.0, read, lin.shape).astype(np.float32)
    bgr = to_bgr_u8(linear_to_srgb(noisy))
    use_jpeg = bool(rng.random() < 0.5) if jpeg is None else jpeg
    quality = int(rng.integers(75, 96))
    if use_jpeg:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return bgr, {"photons_full_scale": round(photons, 2), "read_noise_linear": round(read, 6),
                 "jpeg_quality": quality if use_jpeg else None}


def _truth(objects: list, w: int, h: int, luma_clean: np.ndarray, luma_water: np.ndarray) -> Truth:
    step_xy, step_n, step_k = [], [], []
    line_xy, line_n, line_w, line_k = [], [], [], []
    for k, obj in enumerate(objects):
        if isinstance(obj, Cable):
            xy, n = obj.centreline()
        else:
            xy, n = obj.boundary()
        keep = _in_frame(xy, w, h)
        xy, n = xy[keep], n[keep]
        for later in objects[k + 1:]:
            if not len(xy):
                break
            # Cables are only occluded by nearer cables; shapes by anything nearer.
            if isinstance(obj, Cable) and not isinstance(later, Cable):
                continue
            visible = later.sdf(xy) >= OCCLUSION_MARGIN
            xy, n = xy[visible], n[visible]
        if isinstance(obj, Cable):
            line_xy.append(xy)
            line_n.append(n)
            line_w.append(np.full(len(xy), obj.width))
            line_k.append(np.full(len(xy), k))
        else:
            step_xy.append(xy)
            step_n.append(n)
            step_k.append(np.full(len(xy), k))

    def cat(parts: list, cols: int | None = None, dtype=np.float32) -> np.ndarray:
        if parts:
            return np.concatenate(parts).astype(dtype)
        return np.zeros((0, cols) if cols else (0,), dtype)

    sxy, sn = cat(step_xy, 2), cat(step_n, 2)
    lxy, ln, lw = cat(line_xy, 2), cat(line_n, 2), cat(line_w)

    def step_contrast(luma: np.ndarray) -> np.ndarray:
        if not len(sxy):
            return np.zeros(0, np.float32)
        a = _sample_bilinear(luma, sxy + CONTRAST_PROBE * sn)
        b = _sample_bilinear(luma, sxy - CONTRAST_PROBE * sn)
        return np.abs(a - b).astype(np.float32)

    def line_contrast(luma: np.ndarray) -> np.ndarray:
        if not len(lxy):
            return np.zeros(0, np.float32)
        off = (lw / 2 + CONTRAST_PROBE)[:, None] * ln
        side = 0.5 * (_sample_bilinear(luma, lxy + off) + _sample_bilinear(luma, lxy - off))
        return np.abs(_sample_bilinear(luma, lxy) - side).astype(np.float32)

    return Truth(w, h, sxy, sn, step_contrast(luma_clean), step_contrast(luma_water), cat(step_k, dtype=np.int16),
                 lxy, ln, lw, line_contrast(luma_clean), line_contrast(luma_water), cat(line_k, dtype=np.int16))


def write_scene(scene: Scene, out: Path, name: str) -> list[Path]:
    """Writes NAME.png (the camera's frame), NAME_clean.png, NAME_water.png (before noise), NAME_truth.npz and
    NAME.json; returns the paths. PNG is lossless, so a JPEG-degraded frame is stored exactly as decoded."""
    paths = [out / f"{name}.png", out / f"{name}_clean.png", out / f"{name}_water.png"]
    for p, img in zip(paths, (scene.degraded, scene.clean, scene.degraded_clean)):
        if not cv2.imwrite(str(p), img):
            raise OSError(f"cannot write {p}")
    truth_path = out / f"{name}_truth.npz"
    scene.truth.save(truth_path)
    json_path = out / f"{name}.json"
    json_path.write_text(json.dumps(scene.record) + "\n")
    return [*paths, truth_path, json_path]
