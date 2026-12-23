import math

import cv2
import numpy as np
import pytest

from image_enhance_vectors import refine, synth, vectorize
from image_enhance_vectors.synth import Ellipse, Polygon

W, H = 240, 160


def render(shape, lo=40.0, hi=160.0, blur=0.8, noise=0.0, seed=0):
    """A shape on a flat background in linear luma (float32), blurred, with Gaussian noise."""
    cov = synth.coverage_edge(shape.sdf(synth._grid(0, 0, W, H))).reshape(H, W)
    img = cv2.GaussianBlur((lo + (hi - lo) * cov).astype(np.float32), (0, 0), blur)
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape).astype(np.float32)
    return img


def coarse(img, s, low=20):
    """Canny at 1/s on the 8-bit picture, as chains of control points at full resolution."""
    small = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (W // s, H // s), interpolation=cv2.INTER_AREA)
    return vectorize.control_points(vectorize.trace_chains(cv2.Canny(small, low, 2 * low) > 0), s)


def half_plane(x_edge, angle_deg=0.0):
    th = math.radians(angle_deg)
    n = np.array([math.cos(th), math.sin(th)])
    t = np.array([-n[1], n[0]])
    c = np.array([x_edge, H / 2])
    return Polygon(np.array([c - 400 * t, c + 400 * t, c + 400 * t + 800 * n, c - 400 * t + 800 * n])), c, n


def test_trace_chains_orders_a_path_and_splits_at_a_junction():
    m = np.zeros((40, 40), bool)
    m[20, 5:35] = True
    chains = vectorize.trace_chains(m)
    assert len(chains) == 1 and len(chains[0]) == 30
    assert np.abs(np.diff(chains[0], axis=0)).max() <= 1  # consecutive pixels are neighbours
    m[5:20, 20] = True  # a T junction
    assert len(vectorize.trace_chains(m)) == 3


def test_trace_chains_closed_loop():
    m = np.zeros((60, 60), np.uint8)
    cv2.circle(m, (30, 30), 15, 1, 1)
    chains = vectorize.trace_chains(m > 0)
    assert len(chains) == 1 and len(chains[0]) > 70


@pytest.mark.parametrize("measurement", ["model", "peak"])
@pytest.mark.parametrize("s", [2, 4])
@pytest.mark.parametrize("angle", [0.0, 17.0])
def test_straight_edge_is_placed_to_a_fraction_of_a_pixel(measurement, s, angle):
    shape, c, n = half_plane(120.37, angle)
    img = render(shape)
    ch = coarse(img, s)
    start = np.abs((ch.xy - c) @ n)
    if angle == 0:
        assert 0.3 < np.median(start) < s + 1      # an axis-aligned coarse chain is off by about s / 2
    r = refine.refine(img, ch, refine.Params(radius=s + 1.0), measurement)
    pts = np.concatenate(r.polylines)
    inner = (pts[:, 1] > 15) & (pts[:, 1] < H - 15)
    err = np.abs((pts[inner] - c) @ n)
    # the peak baseline keeps a phase-dependent bias on axis-aligned edges (parabola on interpolated samples)
    assert len(err) > 20 and np.median(err) < (0.05 if measurement == "model" else 0.15) and err.max() < 0.25


def test_model_measurement_survives_noise_better_than_peaks():
    shape, c, n = half_plane(120.37, 17.0)
    errs = {}
    for meas in ("model", "peak"):
        e = []
        for seed in range(5):
            img = render(shape, lo=60, hi=75, noise=4.0, seed=seed)  # a 15-level step under noise of 4
            clean = render(shape)
            r = refine.refine(img, coarse(clean, 2), refine.Params(radius=3.0), meas)
            pts = np.concatenate(r.polylines) if r.polylines else np.zeros((0, 2))
            pts = pts[(pts[:, 1] > 15) & (pts[:, 1] < H - 15)]
            e.append(np.sqrt(np.mean(((pts - c) @ n) ** 2)) if len(pts) > 20 else 3.0)
        errs[meas] = float(np.mean(e))
    assert errs["model"] < 0.3
    assert errs["model"] < errs["peak"]


def test_circle_follows_the_curve():
    circ = Ellipse(120.3, 80.6, 45.0, 45.0, 0.0)
    img = render(circ)
    r = refine.refine(img, coarse(img, 2), refine.Params(radius=3.0))
    pts = np.concatenate(r.polylines)
    err = np.abs(np.hypot(pts[:, 0] - 120.3, pts[:, 1] - 80.6) - 45.0)
    assert len(pts) > 100 and np.median(err) < 0.08 and np.percentile(err, 95) < 0.3


def test_chain_without_an_edge_is_dropped():
    flat = np.full((H, W), 100, np.float32) + np.random.default_rng(1).normal(0, 3, (H, W)).astype(np.float32)
    fake = np.column_stack([np.linspace(20, 100, 41), np.full(41, 30.25)]) / 2  # a made-up chain at 1/2
    r = refine.refine(flat, vectorize.control_points([fake], 2), refine.Params(radius=3.0))
    assert r.polylines == [] and not r.kept.any()


def test_polarity_minority_is_rejected():
    shape, c, n = half_plane(120.37)
    img = render(shape)
    ch = coarse(img, 2)
    r = refine.refine(img, ch, refine.Params(radius=3.0))
    signs = np.sign(r.tstat[r.significant])
    assert len(signs) > 20 and (signs == signs[0]).all()


def test_two_sides_of_a_band_are_not_swapped():
    # A 5 px bright band: each side's chain stays on its own side (nearest significant step, not the strongest).
    band = Polygon(np.array([[117.8, -50], [122.8, -50], [122.8, 300], [117.8, 300]]))
    img = render(band, blur=0.6)
    ys = np.arange(20, 140, 1.0)
    left = np.column_stack([np.full_like(ys, 117.0), ys]) / 2
    right = np.column_stack([np.full_like(ys, 124.0), ys]) / 2
    r = refine.refine(img, vectorize.control_points([left, right], 2, smooth=0), refine.Params(radius=3.0))
    assert len(r.polylines) == 2
    xs = sorted(float(np.median(pl[:, 0])) for pl in r.polylines)
    assert abs(xs[0] - 117.8) < 0.1 and abs(xs[1] - 122.8) < 0.1


def test_rasterize_is_thin_and_in_place():
    pl = np.array([[10.3, 20.6], [60.8, 35.2]])
    m = refine.rasterize([pl], 80, 60)
    assert 50 <= m.sum() <= 53  # one pixel per column
    ys, xs = np.nonzero(m)
    d = np.abs((xs + 0.5 - 10.3) * (35.2 - 20.6) - (ys + 0.5 - 20.6) * (60.8 - 10.3)) / np.hypot(50.5, 14.6)
    assert d.max() < 0.75


def test_linear_luma_range():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[0, 0] = 255
    lum = refine.linear_luma(bgr)
    assert lum[0, 0] == pytest.approx(255, abs=0.01) and lum[1, 1] == 0


def camera_noise(seed=0, sigma=4.0):
    """Flat picture with noise as a camera leaves it: blurred, then JPEG (correlated, with block edges)."""
    rng = np.random.default_rng(seed)
    img = 100 + cv2.GaussianBlur(rng.normal(0, sigma * 2.5, (H, W)).astype(np.float32), (0, 0), 1.0)
    ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)


@pytest.mark.parametrize("measurement", ["model", "peak", "ridge"])
def test_correlated_noise_does_not_pass_as_edges(measurement):
    flat = camera_noise()
    ys = np.arange(10, 150, 12.0)
    fakes = [np.column_stack([np.linspace(20, 220, 101), np.full(101, y + 0.25)]) / 2 for y in ys]
    ch = vectorize.control_points(fakes, 2)
    r = refine.refine(flat, ch, refine.Params(radius=3.0), measurement)
    assert r.kept.mean() < 0.03


def test_calibrated_threshold_rises_with_correlated_noise_and_keeps_real_edges():
    p = refine.Params(radius=3.0)
    white = np.full((H, W), 100, np.float32) + np.random.default_rng(2).normal(0, 4, (H, W)).astype(np.float32)
    t_white = refine.null_threshold(white, p, "model", refine.estimate_noise(white))
    t_cam = refine.null_threshold(camera_noise(), p, "model", 1.0)
    assert t_cam > t_white >= p.t_min
    shape, c, n = half_plane(120.37, 17.0)
    img = render(shape, lo=60, hi=90) + (camera_noise(3) - 100)
    r = refine.refine(img, coarse(render(shape), 2), p)
    pts = np.concatenate(r.polylines)
    pts = pts[(pts[:, 1] > 15) & (pts[:, 1] < H - 15)]
    assert len(pts) > 40 and np.sqrt(np.mean(((pts - c) @ n) ** 2)) < 0.35


def thin_band(x_centre, width, angle_deg=0.0):
    th = math.radians(angle_deg)
    n = np.array([math.cos(th), math.sin(th)])
    t = np.array([-n[1], n[0]])
    c = np.array([x_centre, H / 2])
    a, b = c - width / 2 * n, c + width / 2 * n
    return Polygon(np.array([a - 400 * t, a + 400 * t, b + 400 * t, b - 400 * t])), c, n


@pytest.mark.parametrize("width", [1.0, 1.5])
@pytest.mark.parametrize("s,angle", [(2, 0.0), (4, 0.0), (4, 20.0)])
def test_thin_line_is_placed_on_its_centreline(width, s, angle):
    # A dark line narrower than the blur: the coarse detector marks its two sides, both chains land on the middle.
    shape, c, n = thin_band(120.37, width, angle)
    img = render(shape, lo=120, hi=40, noise=4.0, seed=5)
    ch = coarse(img, s)
    assert len(ch) >= 2
    r = refine.refine(img, ch, refine.Params(radius=s + 1.0), "ridge")
    assert r.line[r.kept].all() and r.kept.mean() > 0.8
    pts = np.concatenate(r.polylines)
    inner = (pts[:, 1] > 20) & (pts[:, 1] < H - 20)
    err = np.abs((pts[inner] - c) @ n)
    assert len(err) > 10 and np.median(err) < 0.1 and err.max() < 0.3
    assert (r.tstat[r.kept] < 0).all()  # a dark line


def test_step_model_alone_does_not_find_a_thin_line():
    # What the line model is for: a step fitted to a bump lands a pixel to one side, where it is kept at all.
    shape, c, n = thin_band(120.37, 1.0)
    img = render(shape, lo=120, hi=40, noise=4.0, seed=5)
    r = refine.refine(img, coarse(img, 2), refine.Params(radius=3.0), "model")
    pts = np.concatenate(r.polylines) if r.polylines else np.zeros((0, 2))
    assert len(pts) < 0.5 * len(r.xy) or np.median(np.abs((pts - c) @ n)) > 0.7


@pytest.mark.parametrize("s", [2, 4])
def test_ridge_measurement_leaves_step_edges_as_they_were(s):
    for shape in (half_plane(120.37, 17.0)[0], Ellipse(120.3, 80.6, 60.0, 45.0, 0.3)):
        img = render(shape, noise=3.0, seed=1)
        ch = coarse(img, s)
        a = refine.refine(img, ch, refine.Params(radius=s + 1.0), "model")
        b = refine.refine(img, ch, refine.Params(radius=s + 1.0), "ridge")
        assert not b.line.any() and a.kept.sum() > 20
        np.testing.assert_array_equal(a.kept, b.kept)
        np.testing.assert_allclose(a.xy, b.xy, atol=1e-9)


def test_short_chain_does_not_run_into_the_next_one():
    # Two chains on two edges far apart, the first with fewer points than the support window: no polyline may join
    # them (the support test once read past the end of a short chain).
    a, _, _ = half_plane(60.3)
    img = render(a) + render(Polygon(np.array([[-50, 119.6], [300, 119.6], [300, 300], [-50, 300]])), lo=0, hi=60)
    short = np.column_stack([np.full(4, 59.0), np.arange(40.0, 47.0, 2.0)]) / 2
    long = np.column_stack([np.arange(100.0, 200.0, 2.0), np.full(50, 121.0)]) / 2
    ch = vectorize.control_points([short, long], 2, smooth=0)
    assert ch.offsets[1] < 5
    r = refine.refine(img, ch, refine.Params(radius=3.0))
    assert r.kept.all()
    for pl in r.polylines:
        assert np.linalg.norm(np.diff(pl, axis=0), axis=1).max() < 4


def two_discs():
    cov = sum(synth.coverage_edge(Ellipse(cx, 80.0, 30.0, 30.0, 0.0).sdf(synth._grid(0, 0, W, H))).reshape(H, W)
              for cx in (60.0, 180.0))
    img = cv2.GaussianBlur((40.0 + 120.0 * cov).astype(np.float32), (0, 0), 0.8)
    return img + np.random.default_rng(0).normal(0, 1.0, img.shape).astype(np.float32)


def test_refine_with_the_callers_calibration_is_the_same():
    from dataclasses import replace
    img = two_discs()
    chains = coarse(img, 2)
    p = refine.Params(radius=3.0)
    noise = refine.estimate_noise(img)
    base = replace(p, t_floor=p.t_min)
    cal = (refine._calibrated(img, base, "ridge", noise),
           refine._calibrated(img, replace(base, radius=base.radius2), "ridge", noise), noise)
    a = refine.refine(img, chains, p, "ridge")
    b = refine.refine(img, chains, p, "ridge", calibrated=cal)
    assert np.array_equal(a.xy, b.xy) and np.array_equal(a.kept, b.kept) and np.array_equal(a.tstat, b.tstat)


def test_refine_leaves_the_chains_the_caller_does_not_want():
    img = two_discs()
    chains = coarse(img, 2)
    p = refine.Params(radius=3.0)
    full = refine.refine(img, chains, p, "ridge")
    left_disc = chains.xy[:, 0] < 120
    assert full.kept[left_disc].sum() > 50 and full.kept[~left_disc].sum() > 50
    seen = []
    def right_only(q):
        seen.append(q.copy())
        return q[:, 0] > 120
    part = refine.refine(img, chains, p, "ridge", wanted=right_only)
    # asked once, with the positions after the first pass: already close to the final ones
    assert len(seen) == 1 and np.abs(seen[0] - full.xy)[full.kept].max() < 0.5
    # the left disc is left after the first pass, the right one comes out as before (the weights are relative to
    # the median of the points measured together, so not to the last digit)
    assert not part.kept[left_disc].any() and not part.significant[left_disc].any()
    assert np.array_equal(part.kept[~left_disc], full.kept[~left_disc])
    assert np.abs(part.xy - full.xy)[~left_disc & full.kept].max() < 0.02
    assert len(part.polylines) < len(full.polylines)
    # nothing wanted: nothing kept, and no error
    none = refine.refine(img, chains, p, "ridge", wanted=lambda q: np.zeros(len(q), bool))
    assert not none.kept.any() and none.polylines == []
