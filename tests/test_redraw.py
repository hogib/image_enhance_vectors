import cv2
import numpy as np
import pytest

from image_enhance_vectors import native, redraw

IMPLS = ["python", pytest.param("native", marks=pytest.mark.skipif(not native.built(), reason="make -C native"))]


def _step(w=80, h=60, x0=40.0, blur=2.5, lo=60, hi=180):
    """A vertical step at x = x0 (pixel j centred at j + 0.5), blurred."""
    x = np.arange(w) + 0.5
    row = np.where(x > x0, hi, lo).astype(np.float32)
    img = np.tile(row, (h, 1))
    img = cv2.GaussianBlur(img, (0, 0), blur)
    return np.dstack([img] * 3).round().astype(np.uint8)


def _width(img):
    """Columns the middle row needs to go from 10 % to 90 % of its step."""
    r = img[img.shape[0] // 2, :, 0].astype(float)
    a, b = r.min(), r.max()
    return int(((r > a + 0.1 * (b - a)) & (r < a + 0.9 * (b - a))).sum())


def test_displacement_is_zero_at_the_edge_and_far_away():
    d = np.array([0.0, 1.0, 2.0, 30.0])
    out = redraw.displacement(d, sigma=2.0, strength=0.99)
    assert out[0] == 0 and out[3] < 1e-6 and out[1] > 0 and out[2] > 0


def test_warp_to_a_line_steepens_a_blurred_step_and_keeps_the_plateaus():
    img = _step()
    lines = redraw.Lines([np.array([[40.0, y] for y in np.arange(0.0, 60.5, 1.0)])])
    out = redraw.warp_to_edges(img, lines.canvas(80, 60), sigma=2.5, strength=0.99)
    assert _width(out) <= _width(img) - 3
    assert np.abs(out[:, :25].astype(int) - img[:, :25]).max() <= 1      # farther than 3 sigma: untouched
    assert np.abs(out[:, 55:].astype(int) - img[:, 55:]).max() <= 1
    assert out.min() >= img.min() and out.max() <= img.max() + 1         # values moved, none invented
    mid = out[30, :, 0].astype(int)
    assert abs(int(np.argmax(np.diff(mid))) + 1 - 40) <= 1               # the step stays where the line is


def test_warp_from_raw_edge_pixels_also_steepens():
    img = _step()
    mask = np.zeros((60, 80), np.uint8)
    mask[:, 40] = 1
    out = redraw.warp_to_edges(img, redraw.mask_canvas(mask), sigma=2.5, strength=0.99)
    assert _width(out) < _width(img)


def test_no_edges_or_no_strength_returns_the_picture():
    img = _step()
    assert np.array_equal(redraw.warp_to_edges(img, np.zeros((60, 80), np.uint8), 2.0, 0.99), img)
    lines = redraw.Lines([np.array([[40.0, 0.0], [40.0, 60.0]])])
    assert np.array_equal(redraw.warp_to_edges(img, lines.canvas(80, 60), 2.0, 0.0), img)


def test_a_bridge_pulls_less_than_a_line():
    img = _step()
    seg = np.array([[40.0, 0.0], [40.0, 60.0]])
    as_line = redraw.warp_to_edges(img, redraw.Lines([seg]).canvas(80, 60), 2.5, 0.99)
    as_bridge = redraw.warp_to_edges(img, redraw.Lines([], [seg]).canvas(80, 60), 2.5, 0.99)
    assert _width(as_line) < _width(as_bridge) <= _width(img)


def test_unsharp_raises_contrast_at_a_step_and_overshoots():
    img = _step()
    out = redraw.unsharp(img, 2.0, 1.5)
    assert out.max() > img.max() and out.min() < img.min()


def _ridge_map(h=64, w=96, gap=None):
    """A probability ridge along a gently curved line, optionally with a gap between two columns."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    centre = 30 + 6 * np.sin(xx / 30)
    p = 0.8 * np.exp(-((yy + 0.5 - centre) ** 2) / (2 * 1.5 ** 2))
    if gap:
        p[:, gap[0]:gap[1]] *= 0.12
    return p


def test_lines_follow_a_ridge_smoothly():
    lines = redraw.lines_from_probability(_ridge_map())
    assert len(lines.lines) == 1 and not lines.bridges
    xy = lines.lines[0]
    assert np.abs(xy[:, 1] - (30 + 6 * np.sin((xy[:, 0] - 0.5) / 30))).max() < 0.8
    turn = np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))))
    assert turn.max() < 0.35   # no pixel staircase left


def test_a_gap_with_faint_support_is_bridged_and_one_without_is_not():
    with_support = redraw.lines_from_probability(_ridge_map(gap=(45, 53)))
    assert len(with_support.lines) == 2 and len(with_support.bridges) == 1
    b = with_support.bridges[0]
    assert 8 <= np.hypot(*(b[-1] - b[0])) <= 16
    p = _ridge_map(gap=(45, 53))
    p[:, 45:53] = 0
    assert not redraw.lines_from_probability(p).bridges


def test_lines_scale_to_full_resolution():
    lines = redraw.lines_from_probability(_ridge_map(), s=2)
    assert lines.lines[0][:, 0].max() > 150


def test_the_picture_border_is_not_a_line():
    p = _ridge_map()
    p[:2] = 0.9
    p[:, -2:] = 0.9
    lines = redraw.lines_from_probability(p)
    assert len(lines.lines) == 1
    xy = lines.lines[0]
    assert xy[:, 1].min() > 20 and xy[:, 0].max() < 96 - 5


def test_the_three_line_finders():
    from dataclasses import replace
    p = _ridge_map()
    p[:, 48:] *= 0.25                       # the right half of the ridge peaks at 0.2: below `high`, above `low`
    lp = redraw.LineParams()
    reach = lambda lines: max((l[:, 0].max() for l in lines.lines), default=0)
    assert reach(redraw.lines_from_probability(p, 1, lp)) > 85                              # carried by the strong half
    assert reach(redraw.lines_from_probability(p[:, 48:], 1, lp)) == 0                      # alone, it is no line
    assert reach(redraw.lines_from_probability(p[:, 48:], 1, replace(lp, finder="single"))) > 35
    dyn = redraw.lines_from_probability(p, 1, replace(lp, finder="dynamic"))
    assert 30 < reach(dyn) < 55             # the mean crest lies between the halves: only the strong half
    import pytest
    with pytest.raises(ValueError):
        redraw.lines_from_probability(p, 1, replace(lp, finder="other"))


def test_rectangles_cover_the_marked_cells_exactly_once():
    rng = np.random.default_rng(3)
    for _ in range(20):
        active = rng.random((7, 9)) < 0.45
        count = np.zeros(active.shape, int)
        for r0, r1, c0, c1 in redraw._rects(active):
            count[r0:r1, c0:c1] += 1
        assert np.array_equal(count, active.astype(int))


def test_the_warp_done_only_near_edges_is_the_whole_picture_warp_pixel_for_pixel():
    rng = np.random.default_rng(11)
    cases = 0
    for h, w, ss, colour in ((60, 80, 3, True), (70, 101, 3, False), (64, 96, 1, True), (45, 50, 5, True)):
        img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3)).astype(np.uint8), (0, 0), 1.5)
        img = img if colour else img[..., 0].copy()
        for lines in (1, 6, 40):
            canvas = np.zeros((h * ss, w * ss), np.uint8)
            for _ in range(lines):      # curved strokes of mixed weight, some across the picture's border
                pts = np.cumsum(rng.normal(0, 6 * ss, (8, 2)), axis=0) + rng.uniform(-10, [w * ss + 10, h * ss + 10])
                cv2.polylines(canvas, [pts.astype(np.int32).reshape(-1, 1, 2)], False, int(rng.integers(1, 256)), 1)
            for sigma in (1.0, 2.0, 3.5):
                whole = redraw.warp_to_edges_whole(img, canvas, sigma, 0.99)
                for tile in (8, 32):
                    assert np.array_equal(redraw.warp_to_edges(img, canvas, sigma, 0.99, tile), whole)
                    cases += 1
                assert canvas.any() and (whole != img).any()
    assert cases == 72


@pytest.mark.parametrize("impl", IMPLS)
def test_the_warp_from_line_points_steepens_a_step_and_stays_close_to_the_canvas_warp(impl):
    img = _step()
    line = np.array([[40.0, y] for y in np.arange(0.0, 60.5, 2.0)])
    full = np.ones(len(line))
    out = redraw.warp_to_lines(img, [line], [full], sigma=2.5, strength=0.99, impl=impl)
    assert _width(out) <= _width(img) - 3
    assert np.array_equal(out[:, :30], img[:, :30]) and np.array_equal(out[:, 50:], img[:, 50:])   # beyond 3 sigma
    assert out.min() >= img.min() and out.max() <= img.max() + 1
    # the canvas holds a line to the nearest third of a pixel (here a sixth of a pixel off, which is 7 grey levels
    # on this step); on a line that lies on the canvas's grid the two warps agree
    on_grid = line + [1 / 6, 0]
    by_canvas = redraw.warp_to_edges(img, redraw.Lines([on_grid]).canvas(80, 60), sigma=2.5, strength=0.99)
    assert np.abs(redraw.warp_to_lines(img, [on_grid], [full], 2.5, 0.99, impl).astype(int) - by_canvas).max() <= 2
    assert np.array_equal(redraw.warp_to_lines(img, [line], [full], 2.5, 0.0, impl), img)
    assert np.array_equal(redraw.warp_to_lines(img, [line], [0 * full], 2.5, 0.99, impl), img)
    assert np.array_equal(redraw.warp_to_lines(img, [], [], 2.5, 0.99, impl), img)
    assert np.array_equal(redraw.warp_to_lines(img, [line + [200, 0]], [full], 2.5, 0.99, impl), img)   # off the picture
    half = redraw.warp_to_lines(img, [line], [0.5 * full], 2.5, 0.99, impl)
    assert _width(out) < _width(half) <= _width(img)


@pytest.mark.parametrize("impl", IMPLS)
def test_the_warp_from_line_points_pulls_toward_the_nearer_of_two_lines_and_where_a_line_pulls(impl):
    rng = np.random.default_rng(2)
    img = cv2.GaussianBlur(rng.integers(0, 256, (60, 80, 3)).astype(np.uint8), (0, 0), 2.0)
    a = np.array([[20.0, y] for y in np.arange(5.0, 55.5, 2.0)])
    b = np.array([[60.0, y] for y in np.arange(5.0, 55.5, 2.0)])
    fade = np.where(a[:, 1] < 30, 1.0, 0.0)               # the first line pulls on its upper half only
    out = redraw.warp_to_lines(img, [a, b], [fade, np.ones(len(b))], 2.0, 0.99, impl)
    assert np.array_equal(out, redraw.warp_to_lines(img, [b, a], [np.ones(len(b)), fade], 2.0, 0.99, impl))
    changed = (out != img).any(axis=2)
    assert changed[10:25, 15:25].any() and not changed[40:, :40].any() and changed[40:, 55:65].any()
    assert not changed[:, 30:50].any()


@pytest.mark.skipif(not native.built(), reason="make -C native")
def test_the_native_warp_from_line_points_agrees_with_the_python_one():
    rng = np.random.default_rng(4)
    close = []
    for h, w, colour in ((120, 160, True), (90, 131, False)):
        img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3)).astype(np.uint8), (0, 0), 2.0)
        img = img if colour else np.ascontiguousarray(img[..., 0])
        lines, values = [], []
        for _ in range(12):             # smooth lines about 2 pixels between points, some leaving the picture
            turn = np.cumsum(rng.normal(0, 0.08, 60)) + rng.uniform(0, 2 * np.pi)
            lines.append(rng.uniform([0, 0], [w, h]) + 2 * np.cumsum(np.stack([np.cos(turn), np.sin(turn)], axis=1), axis=0))
            values.append(np.clip(rng.uniform(-0.3, 1.2, 60), 0, 1))
        py = redraw.warp_to_lines(img, lines, values, 2.0, 0.99, "python")
        for _ in range(2):              # the second call finds the library's workspace as the first left it
            c = redraw.warp_to_lines(img, lines, values, 2.0, 0.99, "native")
            moved = (py != img) | (c != img)
            assert moved.any()
            close.append(float((np.abs(py.astype(int) - c)[moved] <= 1).mean()))
    assert close[0] == close[1] and close[2] == close[3] and min(close) > 0.97


def test_which_implementation_runs_is_said_and_can_be_chosen(monkeypatch):
    monkeypatch.setenv("IEV_NATIVE", "0")
    assert native.choice() == "python" and native.status()["choice"] == "python"
    monkeypatch.setenv("IEV_NATIVE", "maybe")
    with pytest.raises(ValueError):
        native.choice()
    monkeypatch.delenv("IEV_NATIVE")
    assert native.choice() == ("native" if native.built() else "python")
    if native.built():
        assert len(native.status()["sha256"]) == 64


def test_warp_luma_sharpens_the_luma_plane_and_leaves_the_chroma_planes_alone():
    from image_enhance_vectors.frames import to_yuv422
    img = _step()
    img[:, :, 0] = np.clip(img[:, :, 0].astype(int) + 25, 0, 255)          # some colour, so chroma is not flat
    h, w = img.shape[:2]
    line = [np.stack([np.full(h, 40.0), np.arange(h) + 0.5], axis=1)]
    out = redraw.warp_luma(img, line, [np.ones(h)], 2.0, 0.99)
    assert _width(out) < _width(img)
    a, b = to_yuv422(img), to_yuv422(out)
    assert a[w * h:] == b[w * h:] and a[:w * h] != b[:w * h]               # chroma as it was, luma changed
    luma = redraw.warp_to_lines(redraw.luma(img), line, [np.ones(h)], 2.0, 0.99)
    assert np.abs(np.frombuffer(b[:w * h], np.uint8).reshape(h, w).astype(int) - luma).max() <= 1
    still = redraw.warp_luma(img, line, [np.zeros(h)], 2.0, 0.99)          # nothing pulls: there and back only
    assert np.abs(still.astype(int) - img).max() <= 2
