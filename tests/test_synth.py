import math

import numpy as np
import pytest

from image_enhance_vectors import synth
from image_enhance_vectors.synth import Cable, Ellipse, Polygon, Truth, coverage_band, coverage_edge

W, H = 320, 192  # small scenes keep the tests fast


@pytest.fixture(scope="module")
def scenes():
    return [synth.generate(s, W, H) for s in (0, 1, 2)]


def test_coverage_edge():
    np.testing.assert_allclose(coverage_edge(np.array([-1.0, -0.5, -0.2, 0.0, 0.3, 0.5, 2.0])),
                               [1, 1, 0.7, 0.5, 0.2, 0, 0])


@pytest.mark.parametrize("width,d,expected", [
    (0.5, 0.0, 0.5), (1.0, 0.0, 1.0), (4.0, 0.0, 1.0), (4.0, 2.0, 0.5), (4.0, 3.0, 0.0), (1.0, 0.5, 0.5),
    (1.5, 1.0, 0.25),
])
def test_coverage_band(width, d, expected):
    assert coverage_band(np.array([d, -d]), width) == pytest.approx([expected, expected])


def test_polygon_subpixel_edge_coverage():
    # A rectangle whose left edge is at x = 10.3: column 10 (centre 10.5) is 70 % covered.
    poly = Polygon(np.array([[10.3, -5], [50, -5], [50, 50], [10.3, 50]]))
    p = np.array([[9.5, 20.5], [10.5, 20.5], [11.5, 20.5]])
    np.testing.assert_allclose(coverage_edge(poly.sdf(p)), [0.0, 0.7, 1.0], atol=1e-12)


def test_polygon_orientation_and_normals():
    for verts in ([[0, 0], [40, 0], [40, 30], [0, 30]], [[0, 0], [0, 30], [40, 30], [40, 0]]):
        poly = Polygon(np.array(verts, float) + 5)
        xy, n = poly.boundary()
        np.testing.assert_allclose(np.abs(poly.sdf(xy)), 0, atol=1e-9)
        assert (poly.sdf(xy + 0.5 * n) > 0).all() and (poly.sdf(xy - 0.5 * n) < 0).all()
        assert np.diff(xy, axis=0).__abs__().sum(axis=1).max() <= synth.SAMPLE_STEP * 2 + 1e-9


def test_circle_sdf_is_exact():
    c = Ellipse(50, 40, 20, 20, 0.3)
    p = np.random.default_rng(0).uniform(0, 100, (500, 2))
    np.testing.assert_allclose(c.sdf(p), np.hypot(p[:, 0] - 50, p[:, 1] - 40) - 20, atol=1e-9)


def test_ellipse_boundary_and_normals():
    e = Ellipse(60, 50, 40, 18, 0.7)
    xy, n = e.boundary()
    np.testing.assert_allclose(e.sdf(xy), 0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-9)
    # first-order distance is accurate within the half pixel that sets coverage
    np.testing.assert_allclose(e.sdf(xy + 0.5 * n), 0.5, atol=0.02)
    np.testing.assert_allclose(e.sdf(xy - 0.5 * n), -0.5, atol=0.02)
    spacing = np.hypot(*np.diff(xy, axis=0).T)
    assert spacing.max() <= synth.SAMPLE_STEP * 1.01


def test_cable_distance():
    cab = Cable(np.array([[0.0, 10.0], [100.0, 10.0]]), 2.0)
    np.testing.assert_allclose(cab.distance(np.array([[50, 13.0], [50, 10.0], [-3, 14.0]])), [3, 0, 5])
    assert cab.sdf(np.array([[50, 10.5]]))[0] == pytest.approx(-0.5)


def test_generate_is_deterministic():
    a, b = synth.generate(7, W, H), synth.generate(7, W, H)
    assert np.array_equal(a.degraded, b.degraded) and np.array_equal(a.clean, b.clean)
    assert np.array_equal(a.truth.step_xy, b.truth.step_xy)
    assert a.record == b.record
    assert not np.array_equal(a.degraded, synth.generate(8, W, H).degraded)


def test_scene_shapes_and_types(scenes):
    for s in scenes:
        for img in (s.degraded, s.clean, s.degraded_clean):
            assert img.shape == (H, W, 3) and img.dtype == np.uint8
        t = s.truth
        assert len(t.step_xy) > 1000
        assert len(t.step_xy) == len(t.step_normal) == len(t.step_contrast_clean) == len(t.step_shape)
        assert ((t.step_xy[:, 0] >= 0) & (t.step_xy[:, 0] < W) & (t.step_xy[:, 1] >= 0) & (t.step_xy[:, 1] < H)).all()
        assert set(np.unique(t.line_width)) <= set(synth.CABLE_WIDTHS)
        assert 1 <= sum(o["kind"] == "cable" for o in s.record["objects"]) <= 3


def test_truth_is_not_occluded(scenes):
    for s in scenes:
        t = s.truth
        for k in np.unique(t.step_shape):
            xy = t.step_xy[t.step_shape == k].astype(np.float64)
            for later in s.objects[k + 1:]:
                assert (later.sdf(xy) >= synth.OCCLUSION_MARGIN - 1e-4).all()


def test_truth_lies_on_the_rendered_step(scenes):
    # Coverage is composited in linear light, so there a truth sample sits halfway between the two sides of its edge.
    # (In sRGB it does not: gamma bends the step towards the bright side, as it does in a real camera. The truth is
    # the geometric edge.) Bilinear sampling of a one-pixel ramp, textures and nearby edges add scatter, so the
    # median over clear edges is tested.
    for s in scenes:
        t = s.truth
        lin = synth.srgb_to_linear(s.clean[..., ::-1].astype(np.float64) / 255)
        luma = 255 * (0.299 * lin[..., 0] + 0.587 * lin[..., 1] + 0.114 * lin[..., 2])
        sel = t.step_contrast_clean > 40
        assert sel.sum() > 500
        xy, n = t.step_xy[sel].astype(np.float64), t.step_normal[sel].astype(np.float64)
        mid = synth._sample_bilinear(luma, xy)
        a = synth._sample_bilinear(luma, xy + synth.CONTRAST_PROBE * n)
        b = synth._sample_bilinear(luma, xy - synth.CONTRAST_PROBE * n)
        rel = np.abs(mid - (a + b) / 2) / np.abs(a - b)
        assert np.median(rel) < 0.06


def test_water_attenuates_red_and_strong_edges(scenes):
    # Auto-exposure can raise a faint edge in a dim scene, so the property tested is that strong edges lose
    # contrast to the veil and attenuation, not that every edge does.
    for s in scenes:
        clean = s.clean.reshape(-1, 3).astype(np.float64).mean(0)  # B G R
        water = s.degraded_clean.reshape(-1, 3).astype(np.float64).mean(0)
        assert water[2] / water[0] < clean[2] / clean[0]
        t = s.truth
        strong = t.step_contrast_clean > 40
        assert np.median(t.step_contrast_water[strong] / t.step_contrast_clean[strong]) < 0.9


def test_luma_contrast_is_mostly_visible(scenes):
    # Colours are drawn by luma difference, so most of the truth is visible in luma in the clean scene.
    for s in scenes:
        assert np.median(s.truth.step_contrast_clean) > 15


def test_jpeg_flag():
    assert synth.generate(3, W, H, jpeg=True).record["camera"]["jpeg_quality"] is not None
    assert synth.generate(3, W, H, jpeg=False).record["camera"]["jpeg_quality"] is None


def test_truth_round_trip(tmp_path, scenes):
    t = scenes[0].truth
    t.save(tmp_path / "t.npz")
    u = Truth.load(tmp_path / "t.npz")
    assert (u.width, u.height) == (t.width, t.height)
    for k, v in t.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(u, k)), k


def test_write_scene(tmp_path, scenes):
    paths = synth.write_scene(scenes[0], tmp_path, "x")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_seed_ranges_are_disjoint():
    assert synth.DEV_SEEDS.stop <= synth.TEST_SEEDS.start
    assert not math.isinf(synth.SAMPLE_STEP)
