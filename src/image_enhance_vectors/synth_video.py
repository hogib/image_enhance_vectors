"""Synthetic underwater video with exact per-frame edge truth (docs/PLAN.md, section 3: M0b).

The scenes of synth.py, laid out on a world plane WORLD_SCALE frames wide and high, seen by a moving camera. Each
frame's camera is a similarity, image = s R(theta) (world - c) + frame centre: zoom, roll and pan along a smooth
random path, with an occasional fast pan. Polygons, ellipses and cables map exactly under a similarity, so every
frame is rendered analytically as in synth.py, and the true motion between any two frames is known. Textures are
attached to the world (warped per frame), so they move with their shapes.

Truth is sampled once, in world coordinates, with stable ids: step-edge samples along every boundary not hidden by
a nearer shape, and cable centrelines. The scene is planar, so which boundary hides which does not change from
frame to frame; per frame only what lies inside the picture changes, and the contrast (lighting, exposure and noise
level vary). Stable ids let a stability metric follow one edge point through the clip.

Per clip, fixed: the water (attenuation, veil, blur), the light (a spot that moves with the camera, or uniform),
and the camera's JPEG quality. Per frame: auto-exposure (smoothed over ~0.5 s, as a camera does), fresh sensor
noise, and marine snow: small bright blobs drifting in front of the scene, close to the camera. Snow is not part of
the truth; scoring treats it as don't-care (`dont_care`).

Every frame is JPEG-encoded, as an MJPEG camera delivers it (eeye's usual input), and the JPEG bytes are what is
stored: the stored file is exactly the camera's frame.

Simplifications, recorded: the scene is planar (no parallax); an object's range, which sets its attenuation, does
not change with zoom; no motion blur.

Profile "seabed" (2027-01-01; docs/PLAN.md, section 11) is the second set, made because the first one's clean
shapes on smooth water let a contrast-only detector score 0.97 and say nothing about real seabed. It differs in:
  texture     background and objects carry texture whose contrast is of the order of the objects' own (several
              scales of smooth noise plus fine noise), and patches of sand ripples (stripes) on the background;
              most objects are close to the background in colour;
  soft edges  the water's blur is 1.2 to 3.0 px (0.4 to 1.5 before);
  caustics    in most clips, bright filaments of light that drift over the scene (where two drifting smooth
              fields cross). They are in the picture and in the sharp reference; they are not edges of anything,
              so they are not in the truth, and what a method draws on them counts against it;
  snow        up to 300 blobs (120 before);
  parallax    objects that have room (no other object within their travel) slide against the background as the
              camera pans, nearer ones more: world position = base + k (c(t) - c(0)), k recorded per object and
              per truth sample. The rest of the scene stays planar, so what hides what still never changes;
  reference   every frame is also stored sharp: the same scene, light, water and exposure, before the blur and
              without sensor noise (sharp/NNNNNN.jpg). It is what a sharpened frame should move toward.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import synth
from .synth import Cable, Truth

# Seed ranges, fixed in splits/synthetic.json before the first run.
VIDEO_DEV_SEEDS = range(2_000_000, 3_000_000)
VIDEO_TEST_SEEDS = range(3_000_000, 4_000_000)
SEABED_DEV_SEEDS = range(4_000_000, 5_000_000)     # profile "seabed"
SEABED_TEST_SEEDS = range(5_000_000, 6_000_000)
PROFILES = ("clean", "seabed")

WORLD_SCALE = 2.5           # the world is this many frames wide and high
EXPOSURE_TAU_S = 0.5        # auto-exposure smoothing
SNOW_RADIUS_SIGMAS = 2.5    # a snow blob's don't-care radius, in its Gaussian sigmas


# --- Camera ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Camera:
    """Per frame t: image = s[t] R(theta[t]) (world - c[t]) + centre."""
    s: np.ndarray      # (T,)
    theta: np.ndarray  # (T,)
    c: np.ndarray      # (T, 2)
    centre: np.ndarray  # (2,)

    def A(self, t: int) -> np.ndarray:
        return self.s[t] * synth._rot(float(self.theta[t]))

    def shift(self, t: int) -> np.ndarray:
        return self.centre - self.A(t) @ self.c[t]

    def to_image(self, t: int, w: np.ndarray) -> np.ndarray:
        return w @ self.A(t).T + self.shift(t)

    def to_world(self, t: int, p: np.ndarray) -> np.ndarray:
        return (p - self.shift(t)) @ np.linalg.inv(self.A(t)).T

    def motion(self, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
        """(M, b) with image_t1 = M image_t0 + b for every point of the (planar) scene."""
        m = self.A(t1) @ np.linalg.inv(self.A(t0))
        return m, self.shift(t1) - m @ self.shift(t0)


def _wave(rng: np.random.Generator, t: np.ndarray, amp: float, fmin: float, fmax: float, k: int = 3) -> np.ndarray:
    """A smooth random signal: k sinusoids whose amplitudes sum to amp."""
    a = rng.uniform(0.2, 1.0, k)
    a *= amp / a.sum()
    f = rng.uniform(fmin, fmax, k)
    ph = rng.uniform(0, 2 * math.pi, k)
    return (a[:, None] * np.sin(2 * math.pi * f[:, None] * t[None, :] + ph[:, None])).sum(axis=0)


def _camera_path(rng: np.random.Generator, n: int, fps: float, w: int, h: int, world: tuple[int, int]) -> tuple[Camera, dict]:
    t = np.arange(n) / fps
    ww, wh = world
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    for _ in range(100):
        cx = ww / 2 + _wave(rng, t, rng.uniform(0.05, 0.25) * w, 0.02, 0.25)
        cy = wh / 2 + _wave(rng, t, rng.uniform(0.05, 0.25) * h, 0.02, 0.25)
        theta = _wave(rng, t, math.radians(rng.uniform(0.0, 6.0)), 0.02, 0.2)
        s = np.exp(_wave(rng, t, rng.uniform(0.0, 0.12), 0.02, 0.2))
        fast = None
        if rng.random() < 0.5:  # a fast pan: dist world px over dur s, smoothstep
            start, dur = rng.uniform(0.1, 0.75) * t[-1], rng.uniform(0.3, 0.8)
            dist, ang = rng.uniform(100, 300), rng.uniform(0, 2 * math.pi)
            u = np.clip((t - start) / dur, 0, 1)
            step = u * u * (3 - 2 * u)
            cx = cx + dist * math.cos(ang) * step
            cy = cy + dist * math.sin(ang) * step
            fast = {"start_s": round(start, 3), "duration_s": round(dur, 3), "distance_px": round(dist, 2),
                    "angle_rad": round(ang, 4)}
        cam = Camera(s, theta, np.column_stack([cx, cy]), np.array([w / 2, h / 2]))
        inside = all(((cw := cam.to_world(i, corners)) >= 8).all() and (cw[:, 0] <= ww - 8).all()
                     and (cw[:, 1] <= wh - 8).all() for i in range(n))
        if inside:
            return cam, {"fast_pan": fast, "scale_range": [round(float(s.min()), 4), round(float(s.max()), 4)],
                         "roll_range_deg": [round(math.degrees(float(theta.min())), 3),
                                            round(math.degrees(float(theta.max())), 3)]}
    raise RuntimeError("no camera path inside the world in 100 tries")


# --- Truth -----------------------------------------------------------------------------------------------------------

@dataclass
class VideoTruth:
    """World-frame truth with stable ids, the camera, and per-frame visibility, contrast and snow."""
    width: int
    height: int
    fps: float
    cam_s: np.ndarray
    cam_theta: np.ndarray
    cam_c: np.ndarray
    step_xy_w: np.ndarray       # (N, 2) world
    step_n_w: np.ndarray        # (N, 2)
    step_obj: np.ndarray        # (N,)
    line_xy_w: np.ndarray       # (M, 2) world
    line_n_w: np.ndarray        # (M, 2)
    line_width_w: np.ndarray    # (M,) nominal width (image px at zoom 1)
    line_obj: np.ndarray        # (M,)
    step_off: np.ndarray        # (T + 1,) per frame, slice into the next three
    step_ids: np.ndarray        # ids of the step samples inside frame t
    step_c_clean: np.ndarray    # float16, their contrast in frame t, clean scene
    step_c_water: np.ndarray    # float16, degraded scene before noise
    line_off: np.ndarray
    line_ids: np.ndarray
    line_c_clean: np.ndarray
    line_c_water: np.ndarray
    snow_xy: np.ndarray         # (T, K, 2) image
    snow_r: np.ndarray          # (K,) don't-care radius, px
    step_par: np.ndarray | None = None   # (N,) parallax factor of each step sample's object; None: planar scene

    def step_world(self, t: int, ids: np.ndarray) -> np.ndarray:
        """World positions of step samples in frame t (objects with parallax have moved)."""
        xy = self.step_xy_w[ids].astype(np.float64)
        if self.step_par is None:
            return xy
        return xy + self.step_par[ids].astype(np.float64)[:, None] * (self.cam_c[t] - self.cam_c[0])

    @property
    def n_frames(self) -> int:
        return len(self.cam_s)

    def camera(self) -> Camera:
        return Camera(self.cam_s, self.cam_theta, self.cam_c, np.array([self.width / 2, self.height / 2]))

    def frame(self, t: int) -> tuple[Truth, np.ndarray, np.ndarray]:
        """Frame t's truth in image coordinates (a synth.Truth, so synth's metrics apply), with the step and line
        ids of its samples."""
        cam = self.camera()
        rot = synth._rot(float(self.cam_theta[t]))
        s0, s1 = self.step_off[t], self.step_off[t + 1]
        l0, l1 = self.line_off[t], self.line_off[t + 1]
        sid, lid = self.step_ids[s0:s1], self.line_ids[l0:l1]
        truth = Truth(
            self.width, self.height,
            cam.to_image(t, self.step_world(t, sid)).astype(np.float32),
            (self.step_n_w[sid].astype(np.float64) @ rot.T).astype(np.float32),
            self.step_c_clean[s0:s1].astype(np.float32), self.step_c_water[s0:s1].astype(np.float32),
            self.step_obj[sid].astype(np.int16),
            cam.to_image(t, self.line_xy_w[lid].astype(np.float64)).astype(np.float32),
            (self.line_n_w[lid].astype(np.float64) @ rot.T).astype(np.float32),
            (self.line_width_w[lid] * self.cam_s[t]).astype(np.float32),
            self.line_c_clean[l0:l1].astype(np.float32), self.line_c_water[l0:l1].astype(np.float32),
            self.line_obj[lid].astype(np.int16))
        return truth, sid, lid

    def dont_care(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Snow in frame t: centres (K, 2) and radii (K,)."""
        return self.snow_xy[t].astype(np.float64), self.snow_r.astype(np.float64)

    def save(self, path: Path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, meta=np.array([self.width, self.height, self.fps]), **arrays)

    @classmethod
    def load(cls, path: Path) -> "VideoTruth":
        with np.load(path) as z:
            w, h, fps = z["meta"]
            return cls(width=int(w), height=int(h), fps=float(fps), **{k: z[k] for k in z.files if k != "meta"})


def interior_mask(objects: list[dict], cam: Camera, t: int, w: int, h: int) -> np.ndarray:
    """Pixels of frame t whose centre lies inside a shape (not a cable), from the clip record's `objects`: where
    an object's surface texture is, which the truth does not list as edges."""
    s, theta, shift = float(cam.s[t]), float(cam.theta[t]), cam.shift(t)
    mask = np.zeros((h, w), bool)
    for rec in objects:
        if rec["kind"] == "polygon":
            shape = synth.Polygon(np.asarray(rec["vertices"], np.float64))
        elif rec["kind"] == "ellipse":
            shape = synth.Ellipse(*rec["center"], *rec["axes"], rec["theta"])
        else:
            continue
        o = shape.moved(s, theta, shift + cam.A(t) @ (rec.get("parallax", 0.0) * (cam.c[t] - cam.c[0])))
        x0, y0, x1, y1 = synth._clip_box(o.bbox(), w, h, 2)
        if x1 <= x0 or y1 <= y0:
            continue
        mask[y0:y1, x0:x1] |= (o.sdf(synth._grid(x0, y0, x1, y1)) < 0).reshape(y1 - y0, x1 - x0)
    return mask


# --- Generation ------------------------------------------------------------------------------------------------------

def _warp(tex: np.ndarray, origin: tuple[float, float], A: np.ndarray, shift: np.ndarray,
          box: tuple[int, int, int, int]) -> np.ndarray:
    """The world texture `tex` (its pixel (0, 0) covers world [origin, origin + 1)) as seen in the image box
    (x0, y0, x1, y1) under image = A world + shift. Bilinear."""
    x0, y0, x1, y1 = box
    a_inv = np.linalg.inv(A)
    off = a_inv @ (np.array([x0 + 0.5, y0 + 0.5]) - shift) - (np.asarray(origin, float) + 0.5)
    m = np.hstack([a_inv, off[:, None]]).astype(np.float64)
    return cv2.warpAffine(tex, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


@dataclass
class _Scene:
    world: tuple[int, int]
    bg_lin: np.ndarray
    bg_tex: np.ndarray
    z_bg: float
    shapes: list          # (object, colour_lin, texture, texture origin, range)
    cables: list          # (Cable, colour_lin, range)
    record: dict
    parallax: list | None = None   # per shape, its factor k; None: planar


def _seabed_texture(rng: np.random.Generator, th: int, tw: int) -> tuple[np.ndarray, list]:
    """Texture of the order of the objects' own contrast: smooth noise at three scales plus fine noise."""
    amps = [rng.uniform(0.08, 0.22), rng.uniform(0.06, 0.18), rng.uniform(0.04, 0.14)]
    cells = [rng.uniform(40, 120), rng.uniform(12, 35), rng.uniform(4, 10)]
    fine = rng.uniform(0.03, 0.10)
    t = 1 + fine * synth._fine_noise(rng, th, tw)
    for a, c in zip(amps, cells):
        t += a * synth._smooth_noise(rng, th, tw, c)
    return np.clip(t, 0.2, None).astype(np.float32), [*[round(a, 4) for a in amps], *[round(c, 2) for c in cells],
                                                       round(fine, 4)]


def _scene(rng: np.random.Generator, w: int, h: int, profile: str = "clean") -> _Scene:
    ww, wh = round(WORLD_SCALE * w), round(WORLD_SCALE * h)
    seabed = profile == "seabed"
    bg_srgb = rng.uniform(0.15, 0.75, 3)
    grad = rng.uniform(0.0, 0.4)
    yy = (np.arange(wh, dtype=np.float32)[:, None] + 0.5) / wh
    ripples = None
    if seabed:
        tex, bg_tex_rec = _seabed_texture(rng, wh, ww)
        amp, lam, phi = rng.uniform(0.0, 0.14), rng.uniform(8, 20), rng.uniform(0, np.pi)
        xx = np.arange(ww, dtype=np.float32)[None, :] + 0.5
        phase = 2 * np.pi * (xx * np.cos(phi) + (yy * wh) * np.sin(phi)) / lam
        phase = phase + 3.0 * synth._smooth_noise(rng, wh, ww, rng.uniform(60, 150))      # the stripes wander
        patch = np.clip(2.0 * synth._smooth_noise(rng, wh, ww, rng.uniform(150, 400)), 0, 1)  # in patches only
        tex = tex * (1 + amp * patch * np.sin(phase))
        ripples = {"amplitude": round(amp, 4), "wavelength_px": round(lam, 2), "direction_rad": round(phi, 4)}
    else:
        tex = 1 + rng.uniform(0.0, 0.12) * synth._smooth_noise(rng, wh, ww, rng.uniform(40, 160))
        tex += rng.uniform(0.0, 0.05) * synth._fine_noise(rng, wh, ww)
    bg_tex = ((1 - grad * yy) * tex).astype(np.float32)
    z_bg = rng.uniform(6.0, 15.0)
    area = WORLD_SCALE ** 2
    n_shapes = int(round(rng.integers(6, 15) * area))
    ranges = np.sort(rng.uniform(1.0, 8.0, n_shapes))[::-1]
    shapes, records = [], []
    for k in range(n_shapes):
        shape = synth._random_shape(rng, ww, wh, size_ref=min(w, h))
        colour = synth._random_colour(rng, bg_srgb, low=bool(rng.random() < (0.7 if seabed else 0.3)))
        bx0, by0, bx1, by1 = shape.bbox()
        ox, oy = math.floor(bx0) - 4, math.floor(by0) - 4
        tw, th = math.ceil(bx1) + 4 - ox, math.ceil(by1) + 4 - oy
        if seabed:
            t, tex_rec = _seabed_texture(rng, th, tw)
        else:
            amp_lo, amp_hi, cell = rng.uniform(0.0, 0.15), rng.uniform(0.0, 0.06), rng.uniform(15, 80)
            t = 1 + amp_lo * synth._smooth_noise(rng, th, tw, cell) + amp_hi * synth._fine_noise(rng, th, tw)
            tex_rec = [round(amp_lo, 4), round(amp_hi, 4), round(cell, 2)]
        shapes.append((shape, synth.srgb_to_linear(colour).astype(np.float32), t.astype(np.float32), (ox, oy),
                       float(ranges[k])))
        records.append({**shape.record(), "colour_srgb": colour.round(4).tolist(), "range_m": round(float(ranges[k]), 3),
                        "texture": tex_rec})
    cables = []
    for _ in range(int(rng.integers(1, 4))):
        cable = synth._random_cable(rng, ww, wh)
        colour = synth._random_colour(rng, bg_srgb, low=bool(rng.random() < 0.3))
        z = rng.uniform(0.8, 4.0)
        cables.append((cable, synth.srgb_to_linear(colour).astype(np.float32), float(z)))
        records.append({**cable.record(), "colour_srgb": colour.round(4).tolist(), "range_m": round(float(z), 3)})
    record = {"world": [ww, wh], "background": {"colour_srgb": bg_srgb.round(4).tolist(), "gradient": round(grad, 4),
              "range_m": round(z_bg, 3)}, "objects": records}
    if seabed:
        record["background"].update(texture=bg_tex_rec, ripples=ripples)
    return _Scene((ww, wh), synth.srgb_to_linear(bg_srgb).astype(np.float32), bg_tex, z_bg, shapes, cables, record)


def _render(scene: _Scene, cam: Camera, t: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame t of the clean scene (linear RGB) and its range map."""
    A, shift = cam.A(t), cam.shift(t)
    s, theta = float(cam.s[t]), float(cam.theta[t])
    img = scene.bg_lin[None, None, :] * _warp(scene.bg_tex, (0, 0), A, shift, (0, 0, w, h))[..., None]
    zmap = np.full((h, w), scene.z_bg, np.float32)
    for k, (shape, colour, tex, origin, z) in enumerate(scene.shapes):
        own = shift if scene.parallax is None else shift + A @ (scene.parallax[k] * (cam.c[t] - cam.c[0]))
        o = shape.moved(s, theta, own)
        x0, y0, x1, y1 = synth._clip_box(o.bbox(), w, h, 2)
        if x1 <= x0 or y1 <= y0:
            continue
        cov = synth.coverage_edge(o.sdf(synth._grid(x0, y0, x1, y1))).reshape(y1 - y0, x1 - x0).astype(np.float32)
        if not cov.any():
            continue
        fill = colour[None, None, :] * _warp(tex, origin, A, own, (x0, y0, x1, y1))[..., None]
        sub = img[y0:y1, x0:x1]
        sub += (fill - sub) * cov[..., None]
        zsub = zmap[y0:y1, x0:x1]
        zsub += (z - zsub) * cov
    for cable, colour, z in scene.cables:
        c = cable.moved(s, theta, shift)
        cov = np.zeros((h, w), np.float32)
        for a, b in zip(c.p[:-1], c.p[1:]):
            box = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
            x0, y0, x1, y1 = synth._clip_box(box, w, h, c.width / 2 + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            cc = synth.coverage_band(c.distance(synth._grid(x0, y0, x1, y1)), c.width).reshape(y1 - y0, x1 - x0)
            np.maximum(cov[y0:y1, x0:x1], cc.astype(np.float32), out=cov[y0:y1, x0:x1])
        img += (colour[None, None, :] - img) * cov[..., None]
        zmap += (z - zmap) * cov
    return img.astype(np.float32), zmap


def _world_truth(scene: _Scene, s_min: float, s_max: float) -> dict:
    """Truth samples in world coordinates, spaced so that they are at most SAMPLE_STEP apart in any frame, with
    boundaries hidden by a nearer object (by OCCLUSION_MARGIN image px at the smallest zoom) dropped."""
    objects = [sh[0] for sh in scene.shapes] + [c[0] for c in scene.cables]
    margin = synth.OCCLUSION_MARGIN / s_min
    step_xy, step_n, step_k, line_xy, line_n, line_w, line_k = [], [], [], [], [], [], []
    for k, obj in enumerate(objects):
        # at the finest spacing any frame needs: SAMPLE_STEP image px at the largest zoom
        step = synth.SAMPLE_STEP / s_max
        xy, n = obj.centreline(step) if isinstance(obj, Cable) else obj.boundary(step)
        bx = obj.bbox() if not isinstance(obj, Cable) else (*obj.p.min(0), *obj.p.max(0))
        for later in objects[k + 1:]:
            if not len(xy):
                break
            if isinstance(obj, Cable) and not isinstance(later, Cable):
                continue
            lb = later.bbox() if not isinstance(later, Cable) else (*later.p.min(0), *later.p.max(0))
            pad = margin + (later.width if isinstance(later, Cable) else 0)
            if lb[0] - pad > bx[2] or lb[2] + pad < bx[0] or lb[1] - pad > bx[3] or lb[3] + pad < bx[1]:
                continue
            visible = later.sdf(xy) >= margin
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

    def cat(parts, cols=None, dtype=np.float64):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros((0, cols) if cols else (0,), dtype)

    return {"step_xy_w": cat(step_xy, 2), "step_n_w": cat(step_n, 2, np.float32), "step_obj": cat(step_k, dtype=np.int16),
            "line_xy_w": cat(line_xy, 2), "line_n_w": cat(line_n, 2, np.float32),
            "line_width_w": cat(line_w, dtype=np.float32), "line_obj": cat(line_k, dtype=np.int16)}


@dataclass
class Clip:
    seed: int
    jpegs: list[bytes]                   # the camera's frames
    truth: VideoTruth
    record: dict
    clean: list[np.ndarray] | None       # BGR uint8, only with keep_clean (tests, previews)
    sharp: list[bytes] | None = None     # profile "seabed": each frame before the blur and without sensor noise


def _assign_parallax(rng: np.random.Generator, scene: _Scene, cam: Camera) -> float:
    """Gives objects that have room a parallax factor (nearer: larger), in place; returns the clip's strength g.

    An object's world position is base + k (c(t) - c(0)) with k = -g (1 - range / background range): as the camera
    pans, it moves across the picture 1 + |k| times as fast as the background. Only objects whose bounding box,
    grown by the largest travel in the clip, meets no other object's get k != 0, so what hides what never changes."""
    g = float(rng.uniform(0.0, 0.2))
    travel = g * float(np.abs(cam.c - cam.c[0]).max()) + 4.0
    boxes = [sh[0].bbox() for sh in scene.shapes] + [(*c[0].p.min(0) - c[0].width, *c[0].p.max(0) + c[0].width)
                                                      for c in scene.cables]
    scene.parallax = []
    for k, sh in enumerate(scene.shapes):
        b = boxes[k]
        alone = all(o[0] - travel > b[2] + travel or o[2] + travel < b[0] - travel
                    or o[1] - travel > b[3] + travel or o[3] + travel < b[1] - travel
                    for j, o in enumerate(boxes) if j != k)
        factor = -g * (1 - sh[4] / scene.z_bg) if alone else 0.0
        scene.parallax.append(float(factor))
        scene.record["objects"][k]["parallax"] = round(float(factor), 5)
    return g


def generate_clip(seed: int, n_frames: int, fps: float = 30.0, width: int = 1280, height: int = 720, *,
                  keep_clean: bool = False, profile: str = "clean") -> Clip:
    """One clip, entirely determined by its arguments (keep_clean only adds outputs)."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'")
    seabed = profile == "seabed"
    rng = np.random.default_rng(seed)
    w, h = width, height
    scene = _scene(rng, w, h, profile)
    cam, cam_rec = _camera_path(rng, n_frames, fps, w, h, scene.world)
    parallax_g = _assign_parallax(rng, scene, cam) if seabed else None

    # Water and light, fixed for the clip (synth._water's draws, applied per frame below).
    beta = np.array([rng.uniform(0.25, 0.6), rng.uniform(0.04, 0.15), rng.uniform(0.04, 0.15)])
    veil = np.array([rng.uniform(0.01, 0.08), rng.uniform(0.10, 0.40), rng.uniform(0.12, 0.45)])
    if rng.random() < 0.5:
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        sp = rng.uniform(0.35, 0.9) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        light = (0.35 + 0.65 * np.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (2 * sp * sp))).astype(np.float32)
        light_rec = {"kind": "spot, moves with the camera", "center": [round(cx, 2), round(cy, 2)], "sigma": round(sp, 2)}
    else:
        light = np.ones((h, w), np.float32)
        light_rec = {"kind": "uniform"}
    sigma = rng.uniform(1.2, 3.0) if seabed else rng.uniform(0.4, 1.5)
    photons, read = rng.uniform(300, 3000), rng.uniform(0.001, 0.006)
    quality = int(rng.integers(80, 96))

    # Caustics (seabed): filaments where two smooth fields, drifting opposite ways over the world, cross.
    caustics = None
    if seabed:
        amp = float(rng.uniform(0.0, 0.4)) if rng.random() < 0.7 else 0.0
        cell, width_c = float(rng.uniform(50, 110)), float(rng.uniform(0.10, 0.22))
        drift = rng.uniform(-2.0, 2.0, 2)          # world px per frame
        if amp > 0:
            ww, wh = scene.world
            pad = int(np.abs(drift).max() * n_frames) + 4
            f1 = synth._smooth_noise(rng, wh + 2 * pad, ww + 2 * pad, cell).astype(np.float32)
            f2 = synth._smooth_noise(rng, wh + 2 * pad, ww + 2 * pad, cell).astype(np.float32)
            caustics = (amp, width_c, drift, pad, f1, f2)
        caustics_rec = {"amplitude": round(amp, 4), "cell_px": round(cell, 2), "width": round(width_c, 4),
                        "drift_world_px_per_frame": drift.round(4).tolist()}

    # Marine snow: blobs in image coordinates, drifting, wrapping at the borders.
    n_snow = int(rng.integers(0, 300 if seabed else 120))
    snow_p0 = rng.uniform(0, 1, (n_snow, 2)) * [w, h]
    snow_v = np.column_stack([rng.uniform(-1.5, 1.5, n_snow), rng.uniform(-0.5, 1.5, n_snow)])
    snow_sigma = rng.uniform(0.5, 1.5, n_snow)
    snow_amp = rng.uniform(0.03, 0.25, n_snow)
    snow_col = (veil / veil.max()).astype(np.float32)
    snow_xy = np.stack([(snow_p0 + snow_v * t) % [w, h] for t in range(n_frames)]) if n_snow else np.zeros((n_frames, 0, 2))

    wt = _world_truth(scene, float(cam.s.min()), float(cam.s.max()))
    jpegs, clean_frames, sharp_frames = [], [], []
    step_par = None
    if seabed:
        step_par = np.asarray(scene.parallax, np.float32)[np.clip(wt["step_obj"], 0, len(scene.parallax) - 1)]
    step_ids, step_cc, step_cw, line_ids, line_cc, line_cw = [], [], [], [], [], []
    step_off, line_off = [0], [0]
    exposure = None
    alpha = 1 - math.exp(-1 / (fps * EXPOSURE_TAU_S))
    for t in range(n_frames):
        img, zmap = _render(scene, cam, t, w, h)
        if caustics is not None:
            amp, width_c, drift, pad, f1, f2 = caustics
            A_t, shift_t = cam.A(t), cam.shift(t)
            a = _warp(f1, (-pad + drift[0] * t, -pad + drift[1] * t), A_t, shift_t, (0, 0, w, h))
            b = _warp(f2, (-pad - drift[0] * t, -pad - drift[1] * t), A_t, shift_t, (0, 0, w, h))
            fil = np.exp(-((a - b) ** 2) / (2 * width_c * width_c))
            img = img * (1 + amp * (fil - 0.35))[..., None].astype(np.float32)
        tr = np.exp(-beta[None, None, :] * zmap[..., None]).astype(np.float32)
        out = img * light[..., None] * tr + veil[None, None, :].astype(np.float32) * (1 - tr)
        for (x, y), sg, amp in zip(snow_xy[t], snow_sigma, snow_amp):
            r = int(math.ceil(4 * sg))
            x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
            y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            blob = amp * np.exp(-((gx + 0.5 - x) ** 2 + (gy + 0.5 - y) ** 2) / (2 * sg * sg))
            out[y0:y1, x0:x1] += blob[..., None].astype(np.float32) * snow_col
        unblurred = out
        out = cv2.GaussianBlur(out, (0, 0), sigma)
        k_now = float(np.clip(0.85 / max(float(np.percentile(out, 99.5)), 1e-6), 0.5, 20.0))
        exposure = k_now if exposure is None else exposure + alpha * (k_now - exposure)
        lin = np.clip(out * exposure, 0.0, 1.0)
        if seabed:
            ref = synth.to_bgr_u8(synth.linear_to_srgb(np.clip(unblurred * exposure, 0.0, 1.0)))
            ok, buf = cv2.imencode(".jpg", ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            sharp_frames.append(buf.tobytes())
        noisy = rng.poisson(lin * photons).astype(np.float32) / photons
        noisy += rng.normal(0.0, read, lin.shape).astype(np.float32)
        ok, buf = cv2.imencode(".jpg", synth.to_bgr_u8(synth.linear_to_srgb(noisy)), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        jpegs.append(buf.tobytes())

        # Truth of this frame: samples inside the picture, their contrast now.
        clean_srgb = synth.linear_to_srgb(img).astype(np.float32)
        water_srgb = synth.linear_to_srgb(lin).astype(np.float32)
        if keep_clean:
            clean_frames.append(synth.to_bgr_u8(clean_srgb))
        lc, lw = synth.luma_255(clean_srgb), synth.luma_255(water_srgb)
        rot = synth._rot(float(cam.theta[t]))
        step_w = wt["step_xy_w"]
        if step_par is not None:
            step_w = step_w + step_par.astype(np.float64)[:, None] * (cam.c[t] - cam.c[0])
        sxy = cam.to_image(t, step_w)
        sin = np.nonzero(synth._in_frame(sxy, w, h))[0]
        sxy, sn = sxy[sin], wt["step_n_w"][sin].astype(np.float64) @ rot.T
        for luma, dst in ((lc, step_cc), (lw, step_cw)):
            a = synth._sample_bilinear(luma, sxy + synth.CONTRAST_PROBE * sn)
            b = synth._sample_bilinear(luma, sxy - synth.CONTRAST_PROBE * sn)
            dst.append(np.abs(a - b).astype(np.float16))
        step_ids.append(sin.astype(np.int32))
        step_off.append(step_off[-1] + len(sin))
        lxy = cam.to_image(t, wt["line_xy_w"])
        lin_ids = np.nonzero(synth._in_frame(lxy, w, h))[0]
        lxy, ln = lxy[lin_ids], wt["line_n_w"][lin_ids].astype(np.float64) @ rot.T
        lwid = wt["line_width_w"][lin_ids] * cam.s[t]
        off = (lwid / 2 + synth.CONTRAST_PROBE)[:, None] * ln
        for luma, dst in ((lc, line_cc), (lw, line_cw)):
            side = 0.5 * (synth._sample_bilinear(luma, lxy + off) + synth._sample_bilinear(luma, lxy - off))
            dst.append(np.abs(synth._sample_bilinear(luma, lxy) - side).astype(np.float16))
        line_ids.append(lin_ids.astype(np.int32))
        line_off.append(line_off[-1] + len(lin_ids))

    def cat(parts, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

    truth = VideoTruth(
        w, h, fps, cam.s.astype(np.float64), cam.theta.astype(np.float64), cam.c.astype(np.float64),
        wt["step_xy_w"], wt["step_n_w"], wt["step_obj"], wt["line_xy_w"], wt["line_n_w"], wt["line_width_w"],
        wt["line_obj"], np.array(step_off, np.int64), cat(step_ids, np.int32), cat(step_cc, np.float16),
        cat(step_cw, np.float16), np.array(line_off, np.int64), cat(line_ids, np.int32), cat(line_cc, np.float16),
        cat(line_cw, np.float16), snow_xy.astype(np.float32),
        (SNOW_RADIUS_SIGMAS * snow_sigma).astype(np.float32), step_par)
    record = {"seed": seed, "width": w, "height": h, "fps": fps, "n_frames": n_frames, **scene.record,
              "camera": cam_rec,
              "water": {"beta_per_m": beta.round(4).tolist(), "veil_linear": veil.round(4).tolist(), "light": light_rec,
                        "blur_sigma_px": round(sigma, 4), "exposure_tau_s": EXPOSURE_TAU_S},
              "sensor": {"photons_full_scale": round(photons, 2), "read_noise_linear": round(read, 6),
                         "jpeg_quality": quality},
              "snow": {"n": n_snow},
              "n_step_samples_world": int(len(wt["step_xy_w"])), "n_line_samples_world": int(len(wt["line_xy_w"]))}
    if seabed:
        record.update(profile="seabed", caustics=caustics_rec, parallax_strength=round(parallax_g, 5),
                      n_objects_with_parallax=int(sum(k != 0 for k in scene.parallax)))
    return Clip(seed, jpegs, truth, record, clean_frames if keep_clean else None, sharp_frames if seabed else None)


def write_clip(clip: Clip, out: Path) -> None:
    """out/frames/NNNNNN.jpg (the camera's frames), out/truth.npz, out/clip.json, out/preview.jpg."""
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(clip.jpegs):
        (out / "frames" / f"{i:06d}.jpg").write_bytes(b)
    if clip.sharp is not None:
        (out / "sharp").mkdir(exist_ok=True)
        for i, b in enumerate(clip.sharp):
            (out / "sharp" / f"{i:06d}.jpg").write_bytes(b)
    clip.truth.save(out / "truth.npz")
    (out / "clip.json").write_text(json.dumps(clip.record) + "\n")
    picks = sorted({0, len(clip.jpegs) // 2, len(clip.jpegs) - 1})
    tiles = [cv2.imdecode(np.frombuffer(clip.jpegs[i], np.uint8), cv2.IMREAD_COLOR) for i in picks]
    preview = np.hstack(tiles)
    scale = min(1.0, 1920 / preview.shape[1])
    if scale < 1:
        preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "preview.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 85])


def read_frames(clip_dir: Path) -> list[np.ndarray]:
    files = sorted((clip_dir / "frames").glob("*.jpg"))
    frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
    if not frames or any(f is None for f in frames):
        raise ValueError(f"cannot read the frames of {clip_dir}")
    return frames
