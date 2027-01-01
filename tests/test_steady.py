import cv2
import numpy as np
import pytest

from image_enhance_vectors import redraw, steady


def _scene(shift=0.0, w=160, h=120, streak=False, step=True, seed=0):
    """Texture, a blurred vertical step at x = 80 + shift, and optionally a thin dark streak at x = 40 + shift."""
    rng = np.random.default_rng(seed)
    big = rng.normal(0, 1, (h, w + 40)).astype(np.float32)
    big = cv2.GaussianBlur(big, (0, 0), 3) * 25 + 110
    for _ in range(40):                                   # corners for the motion to hold on to
        c = (int(rng.integers(0, w + 40)), int(rng.integers(0, h)))
        cv2.circle(big, c, 2, float(rng.integers(60, 170)), -1)
    x = np.arange(w + 40) + 0.5
    if step:
        big += np.where(x > 100, 45.0, 0.0)[None, :]
    if streak:
        big -= 30 * np.exp(-((x - 60) ** 2) / (2 * 1.0 ** 2))[None, :]
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    m = np.float32([[1, 0, shift - 20], [0, 1, 0]])
    return np.clip(cv2.warpAffine(big, m, (w, h), flags=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)


def _vline(x, h=120):
    return np.array([[x, y] for y in np.arange(6.0, h - 6, 1.0)])


def test_measure_finds_the_step_and_its_strength():
    gray = _scene().astype(np.float32)
    xy = steady.resample(_vline(81.5), 2.0)              # 1.5 px off the step at x = 80
    offset, weight = steady.measure(gray, xy, steady.SteadyParams())
    n = steady.normals(xy)
    moved = xy + n * offset[:, None]
    assert np.abs(moved[:, 0] - 80).mean() < 0.6
    assert weight.mean() > 0.8


def test_a_streak_gets_almost_no_weight_and_a_flat_place_none():
    gray = _scene(streak=True).astype(np.float32)
    sp = steady.SteadyParams()
    assert steady.measure(gray, steady.resample(_vline(40.0), 2.0), sp)[1].mean() < 0.25
    assert steady.measure(gray, steady.resample(_vline(125.0), 2.0), sp)[1].mean() < 0.25


def test_a_line_fades_in_follows_the_picture_without_the_detector_and_fades_out():
    # corners found every frame: with the default (every 5th) the motion differs by a few hundredths of a pixel
    # and, in this picture, a last 5-point remnant of the fading line comes to rest on a blob of the texture that
    # measures as a weak step (weight 0.24), where it stays, since no detector ever runs again here to miss it
    st = steady.Steady(steady.SteadyParams(corners_every=1))
    w, h = 160, 120
    tracks = st.step(_scene(0.0), [_vline(80.0)])
    assert len(tracks) == 1 and np.allclose(tracks[0].gain, 1 / 5)
    gains = []
    for t in range(1, 9):                                # the picture moves 1.5 px a frame; no detector after frame 0
        tracks = st.step(_scene(1.5 * t), None)
        assert len(tracks) == 1 and tracks[0].ident == 0
        gains.append(round(float(tracks[0].gain.mean()), 6))
        assert abs(tracks[0].xy[:, 0].mean() - (80 + 1.5 * t)) < 1.0
    assert gains[:4] == sorted(gains[:4]) and gains[3] == 1.0 and gains[-1] == 1.0
    full = st.canvas(w, h).max()
    assert full > 200
    # the step disappears from the picture: the line fades over the ramp, it does not pop
    seen = []
    for t in range(9, 25):
        tracks = st.step(_scene(1.5 * 8, step=False), None)
        seen.append(round(float(tracks[0].gain.max()), 6) if tracks else 0.0)
    # the weight follows the vanished step down over a few frames, then the line fades by 1 / 5 a frame
    drops = -np.diff(seen)
    assert seen[0] == 1.0 and seen[-1] == 0.0 and not st.tracks
    # (a last short remnant, its weight near 0 by then, may go in one step)
    assert np.all(drops >= 0) and drops.max() <= 0.4 + 1e-9


def test_a_detected_line_already_tracked_is_not_born_twice_and_a_new_one_is():
    st = steady.Steady()
    st.step(_scene(0.0, streak=True), [_vline(80.0)])
    tracks = st.step(_scene(0.0, streak=True), [_vline(80.6), _vline(40.0)])
    assert len(tracks) == 2 and st.stats["born"] == 1
    assert sorted(round(float(tr.xy[:, 0].mean()) / 10) for tr in tracks) == [4, 8]


def test_a_tracked_line_the_detector_no_longer_sees_fades_even_if_a_step_is_there():
    st = steady.Steady()
    for _ in range(5):
        st.step(_scene(0.0), [_vline(80.0)])
    assert np.all(st.tracks[0].gain == 1.0)
    gains = [round(float(st.step(_scene(0.0), [])[0].gain.max()), 6) for _ in range(4)]
    assert gains == [0.8, 0.6, 0.4, 0.2]


def test_a_line_the_detector_stops_confirming_goes_with_the_detector_on_every_fifth_frame():
    gone_at = {}
    for confirmed in (True, False):
        st = steady.Steady(steady.SteadyParams(confirmed=confirmed))
        for t in range(6):                               # seen at frames 0 and 5, at full strength by then
            st.step(_scene(0.0), [_vline(80.0)] if t % 5 == 0 else None)
        assert np.all(st.tracks[0].gain == 1.0)
        for t in range(6, 40):                           # the step stays in the picture; the detector sees nothing
            st.step(_scene(0.0), [] if t % 5 == 0 else None)
            if not st.tracks:
                gone_at[confirmed] = t
                break
    assert gone_at == {True: 14}                         # five frames of fading from frame 10; without: never


def test_with_two_misses_allowed_one_missed_detector_run_costs_nothing_and_two_end_the_line():
    st = steady.Steady(steady.SteadyParams(misses=2))
    for t in range(6):
        st.step(_scene(0.0), [_vline(80.0)] if t % 5 == 0 else None)
    for t in range(6, 15):                               # the run at frame 10 misses the line
        st.step(_scene(0.0), [] if t == 10 else None)
        assert np.all(st.tracks[0].gain == 1.0)
    gone = None
    for t in range(15, 40):                              # so do those at 15 and after
        st.step(_scene(0.0), [] if t % 5 == 0 else None)
        if not st.tracks:
            gone = t
            break
    assert gone == 19


def test_redraw_strength_follows_gain_and_weight():
    st = steady.Steady()
    img = _scene(0.0, streak=True)
    st.step(img, [_vline(80.0), _vline(40.0)])
    for _ in range(5):
        st.step(img, [_vline(80.0), _vline(40.0)])
    canvas = st.canvas(160, 120)
    cols = np.nonzero(canvas.max(axis=0))[0] / 3
    assert canvas[:, 3 * 78:3 * 83].max() > 200          # the step: full strength
    assert canvas[:, 3 * 36:3 * 44].max(axis=1).mean() < 50   # the streak: little or none along most of it
    out = redraw.warp_to_edges(np.dstack([img] * 3), canvas, 2.0, 0.99)
    changed = np.abs(out[..., 0].astype(int) - img)
    assert changed[:, 74:86].mean() > 4 * changed[:, 34:46].mean()
    assert len(cols) > 0


def _disc(w=160, h=120, r=30.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    rng = np.random.default_rng(3)
    img = 90 + 50 * (np.hypot(xx - 80, yy - 60) < r) + cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2) * 12
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.8), 0, 255).astype(np.uint8)


def _circle(r, n=200):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([80 + r * np.cos(a), 60 + r * np.sin(a)], axis=1)


def test_a_curved_line_keeps_its_shape_over_many_frames():
    st = steady.Steady()
    img = _disc()
    st.step(img, [_circle(30.0)])
    for _ in range(40):
        st.step(img, None)
    assert len(st.tracks) == 1
    radius = np.hypot(st.tracks[0].xy[:, 0] - 80, st.tracks[0].xy[:, 1] - 60)
    assert abs(radius.mean() - 30) < 0.7 and radius.std() < 0.7   # no shrinking, no rounding off the edge


def test_two_tracks_of_one_edge_become_one():
    st = steady.Steady()
    img = _disc()
    st.step(img, [_circle(30.0)])
    xy = steady.resample(_circle(31.5), 2.0)
    st.tracks.append(steady.Track(xy, np.ones(len(xy)), np.ones(len(xy)), 0, 99))
    st.step(img, None)
    assert [tr.ident for tr in st.tracks] == [0]


def test_a_newly_detected_stretch_joins_the_line_it_continues_and_fades_in():
    st = steady.Steady()
    img = _scene(0.0)
    upper = np.array([[80.0, y] for y in np.arange(6.0, 60.0, 1.0)])
    for _ in range(5):
        st.step(img, [upper])
    assert len(st.tracks) == 1 and np.all(st.tracks[0].gain == 1.0)
    n_before = len(st.tracks[0].xy)
    st.step(img, [_vline(80.0)])                           # the detector now sees the whole edge
    assert len(st.tracks) == 1 and st.stats["joined"] == 1 and st.stats["born"] == 0
    tr = st.tracks[0]
    assert len(tr.xy) > n_before + 15
    order = np.argsort(tr.xy[:, 1])
    assert np.all(tr.gain[order][:n_before - 2] == 1.0)    # the old part keeps its strength
    assert np.allclose(tr.gain[order][-10:], 0.2)          # the new part starts its fade
    assert np.abs(np.diff(tr.xy[order], axis=0)).max() < 4 # one chain, no jump at the join


def test_part_of_a_line_can_fade_while_the_rest_stays():
    st = steady.Steady()
    img = _scene(0.0)
    for _ in range(5):
        st.step(img, [_vline(80.0)])
    upper = np.array([[80.0, y] for y in np.arange(6.0, 60.0, 1.0)])
    for _ in range(5):
        st.step(img, [upper])                              # the lower half is no longer detected
    assert len(st.tracks) == 1
    tr = st.tracks[0]
    assert tr.xy[:, 1].max() < 80 and np.all(tr.gain[tr.xy[:, 1] < 40] == 1.0)


def test_the_weight_follows_the_measurement_slowly():
    st = steady.Steady()
    st.step(_scene(0.0), [_vline(80.0)])
    w0 = st.tracks[0].weight.mean()
    st.step(_scene(0.0, step=False), None)                 # the step is gone at once
    w1 = st.tracks[0].weight.mean()
    assert w0 > 0.8 and 0.5 < w1 < w0                      # one frame takes a third of the way down


def test_measuring_all_lines_in_one_pass_gives_each_line_its_own_numbers_exactly():
    rng = np.random.default_rng(5)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (120, 160)).astype(np.float32), (0, 0), 3.0) * 4 % 256
    sp = steady.SteadyParams()
    lines = []
    for n in (2, 3, 4, 5, 6, 9, 17, 40, 120, 5, 2, 33):     # short ones, and ones running out of the picture
        walk = np.cumsum(rng.normal(0, 1.0, (n, 2)) + rng.normal(0, 1.5, 2), axis=0)
        lines.append(walk + rng.uniform([0, 0], [160, 120]))
    together = steady.measure_all(gray, lines, sp, "python")
    assert len(together) == len(lines)
    for xy, (offset, weight, across) in zip(lines, together):
        alone = steady.measure(gray, xy, sp)
        assert np.array_equal(offset, alone[0]) and np.array_equal(weight, alone[1])
        assert np.array_equal(across, steady.normals(xy))
    assert max(w.max() for _, w, _ in together) > 0
    assert steady.measure_all(gray, [], sp, "python") == []


def _passing(t, w=160, h=120, seed=1):
    """Texture sliding left 3 pixels a frame with a blurred vertical step at x = 175 - 3 t (outside until t = 5)."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.normal(0, 1, (h, w + 200)).astype(np.float32), (0, 0), 3) * 25 + 110
    for _ in range(90):
        cv2.circle(big, (int(rng.integers(0, w + 200)), int(rng.integers(0, h))), 2, float(rng.integers(60, 170)), -1)
    big += np.where(np.arange(w + 200) + 0.5 > 250, 45.0, 0.0)[None, :]
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    m = np.float32([[1, 0, -75 - 3 * t], [0, 1, 0]])
    return np.clip(cv2.warpAffine(big, m, (w, h), flags=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)


def test_late_lines_are_carried_to_the_current_frame_by_the_motion_since():
    where = {}
    for carried in (True, False):
        st = steady.Steady(remember=8)
        for t in range(13):
            late = [_vline(175.0 - 3 * 8)] if t == 12 else None      # fitted to frame 8, handed over at frame 12
            st.step(_passing(t), late, 4 if late and carried else 0)
        assert len(st.tracks) == 1
        where[carried] = float(np.median(st.tracks[0].xy[:, 0]))
    assert abs(where[True] - (175.0 - 3 * 12)) < 1.0                 # on the step as it is now
    assert abs(where[False] - (175.0 - 3 * 8)) < 1.0                 # not carried: where the step was


def test_a_late_result_from_before_a_line_came_into_the_picture_is_not_a_miss_for_it():
    left = {}
    for age in (8, 2):
        st = steady.Steady(remember=8)
        for t in range(21):
            if t == 10:
                st.step(_passing(t), [_vline(175.0 - 3 * 8)], 2)     # seen in frame 8, handed over at 10
            elif t == 12:
                st.step(_passing(t), [], age)    # a run that saw nothing: of frame 4 (step still outside), or 10
            else:
                st.step(_passing(t), None)
        left[age] = len(st.tracks)
        if age == 8:
            assert np.all(st.tracks[0].gain == 1.0) and abs(np.median(st.tracks[0].xy[:, 0]) - 115.0) < 1.0
    assert left == {8: 1, 2: 0}


def test_a_result_older_than_the_motions_kept_is_refused():
    st = steady.Steady(remember=2)
    for t in range(4):
        st.step(_passing(t), None)
    with pytest.raises(ValueError):
        st.step(_passing(4), [_vline(100.0)], 3)


@pytest.mark.skipif(not steady.native.built(), reason="make -C native")
def test_the_native_measurement_gives_the_python_numbers_to_rounding():
    rng = np.random.default_rng(6)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (120, 160)).astype(np.float32), (0, 0), 3.0) * 4 % 256
    sp = steady.SteadyParams()
    lines = []
    for n in (3, 5, 6, 9, 17, 40, 120, 5, 2, 33, 64):       # short ones go the Python way in both
        walk = np.cumsum(rng.normal(0, 1.0, (n, 2)) + rng.normal(0, 1.5, 2), axis=0)
        lines.append(walk + rng.uniform([0, 0], [160, 120]))
    py, c = steady.measure_all(gray, lines, sp, "python"), steady.measure_all(gray, lines, sp, "native")
    off = np.abs(np.concatenate([a[0] - b[0] for a, b in zip(py, c)]))
    assert np.abs(np.concatenate([a[1] - b[1] for a, b in zip(py, c)])).max() < 1e-4       # weights
    assert np.abs(np.concatenate([a[2] - b[2] for a, b in zip(py, c)])).max() < 1e-9       # normals
    # the offset is where the steepest slope is: two slopes equal to rounding can change places, rarely
    assert np.median(off) < 1e-5 and (off < 1e-3).mean() > 0.98
    assert max(w.max() for _, w, _ in c) > 0


def test_the_motion_fitted_at_half_size_is_the_full_size_motion_to_a_fraction_of_a_pixel():
    fits = {}
    for scale in (1, 2):
        st = steady.Steady(steady.SteadyParams(motion_scale=scale), remember=4)
        for t in range(4):
            st.step(_passing(t), None)
        fits[scale] = np.array(st.motions)
    centre = np.array([79.5, 59.5, 1.0])                 # pixel indices; the picture is 160 x 120
    for half, full in zip(fits[2], fits[1]):             # 3 pixels to the left a frame, no turn, no zoom
        assert np.abs(half @ centre - [76.5, 59.5]).max() < 0.15 and np.abs(half[:, :2] - np.eye(2)).max() < 0.003
        assert np.abs(half @ centre - full @ centre).max() < 0.15
    late = steady.Steady(steady.SteadyParams(motion_scale=2), remember=8)       # and lines are carried by it
    for t in range(13):
        late.step(_passing(t), [_vline(175.0 - 3 * 8)] if t == 12 else None, 4 if t == 12 else 0)
    assert abs(float(np.median(late.tracks[0].xy[:, 0])) - (175.0 - 3 * 12)) < 1.0


@pytest.mark.parametrize("impl", ["0", pytest.param("1", marks=pytest.mark.skipif(not steady.native.built(),
                                                                                    reason="make -C native"))])
def test_the_bookkeeping_on_all_lines_at_once_gives_the_line_by_line_numbers(impl, monkeypatch):
    monkeypatch.setenv("IEV_NATIVE", impl)
    a, b = steady.Steady(remember=4, together=True), steady.Steady(remember=4, together=False)
    rng = np.random.default_rng(8)
    seen = 0
    for t in range(40):                                  # the step passes through; lines come, go and double
        g = _passing(t)
        lines = None
        if t % 5 == 0:
            x = 175.0 - 3 * t
            lines = [_vline(x), _vline(x + 1.5)[10:60], _vline(x - 40.0), rng.uniform([5, 5], [150, 110], (30, 2))]
        for st in (a, b):
            st.step(g, lines)
        assert [tr.ident for tr in a.tracks] == [tr.ident for tr in b.tracks] and a.stats == b.stats
        for x, y in zip(a.tracks, b.tracks):
            assert np.array_equal(x.xy, y.xy) and np.array_equal(x.weight, y.weight) and np.array_equal(x.gain, y.gain)
            assert x.age == y.age and np.array_equal(x.missed, y.missed if y.missed is not None else 0 * x.missed)
        seen = max(seen, len(a.tracks))
    assert seen >= 2


@pytest.mark.skipif(not steady.native.built(), reason="make -C native")
def test_the_native_mean_along_lines_is_scipys_to_the_last_bit():
    rng = np.random.default_rng(9)
    lens = np.array([1, 2, 5, 14, 15, 16, 40, 3, 100])
    values = rng.uniform(0, 1, lens.sum())
    for size in (15, 6, 1):
        assert np.array_equal(steady.mean_along(values, lens, size, "native"), steady.mean_along(values, lens, size, "python"))


@pytest.mark.parametrize("impl", ["0", pytest.param("1", marks=pytest.mark.skipif(not steady.native.built(),
                                                                                    reason="make -C native"))])
@pytest.mark.parametrize("misses,nearness", [(1, "map"), (2, "map"), (1, "geometry"), (2, "geometry")])
def test_late_lines_handed_to_all_lines_at_once_give_the_line_by_line_numbers(impl, misses, nearness, monkeypatch):
    monkeypatch.setenv("IEV_NATIVE", impl)
    sp = steady.SteadyParams(misses=misses, nearness=nearness)
    a, b = steady.Steady(sp, remember=6, together=True), steady.Steady(sp, remember=6, together=False)
    rng = np.random.default_rng(11)
    joined = born = 0
    for t in range(48):                  # lines of the frame 3 back, in pieces: pieces join, lines come and go
        g = _passing(t)
        lines, age = None, 0
        if t % 4 == 3:
            x, age = 175.0 - 3 * (t - 3), 3
            whole, cut = _vline(x), int(rng.integers(20, 50))
            lines = [whole[:cut] if t % 8 == 3 else whole[5:], whole[cut + 3:] if t % 8 == 3 else whole[:4],
                     _vline(x - 40.0)[::-1], rng.uniform([5, 5], [150, 110], (30, 2)),
                     np.cumsum(rng.normal(0.8, 0.5, (int(rng.integers(2, 40)), 2)), axis=0) + rng.uniform(5, 90, 2)]
        for st in (a, b):
            st.step(g, lines, age)
        assert [tr.ident for tr in a.tracks] == [tr.ident for tr in b.tracks] and a.stats == b.stats
        for x, y in zip(a.tracks, b.tracks):
            assert np.array_equal(x.xy, y.xy) and np.array_equal(x.weight, y.weight) and np.array_equal(x.gain, y.gain)
            assert x.age == y.age and np.array_equal(x.missed, y.missed if y.missed is not None else 0 * x.missed)
        joined, born = joined + a.stats["joined"], born + a.stats["born"]
    assert joined >= 3 and born >= 3


@pytest.mark.skipif(not steady.native.built(), reason="make -C native")
def test_the_native_free_stretches_are_the_python_ones_to_the_last_bit():
    rng = np.random.default_rng(12)
    sp = steady.SteadyParams()
    tracked = [np.cumsum(rng.normal(1.2, 0.8, (60, 2)), axis=0) + rng.uniform(0, 60, 2) for _ in range(6)]
    near = steady._near_map(tracked, 160, 120)
    detected = [np.cumsum(rng.normal(0.9, 0.9, (int(n), 2)), axis=0) + rng.uniform(-5, 80, 2)
                for n in rng.integers(2, 80, 40)]
    detected += [np.array([[10.0, 10.0], [10.0, 10.0], [10.4, 10.0]]), np.array([[50.0, 3.0], [50.0, 3.0]]),
                 np.array([[5.0, 100.0], [5.0, 100.0], [30.0, 100.0], [30.0, 100.0], [30.0, 118.0]])]
    py, c = steady.free_stretches(detected, near, sp, "python"), steady.free_stretches(detected, near, sp, "native")
    assert len(py) == len(c) >= 10
    assert all(np.array_equal(x, y) for x, y in zip(py, c))
    assert steady.free_stretches([], near, sp, "native") == []


@pytest.mark.skipif(not steady.native.built(), reason="make -C native")
def test_the_native_measure_of_short_lines_agrees_with_the_python_one_to_rounding():
    rng = np.random.default_rng(13)
    sp = steady.SteadyParams()
    gray = cv2.GaussianBlur(np.where(np.arange(160)[None, :] + 0 * np.arange(120)[:, None] > 80, 150.0, 60.0)
                            .astype(np.float32), (0, 0), 1.5)
    lines = [np.stack([80.0 + rng.normal(0, 0.7, n), y0 + 2.0 * np.arange(n)], axis=1)
             for n, y0 in zip([2, 3, 4, 2, 3, 4, 5, 9], rng.uniform(5, 90, 8))]
    py, c = steady.measure_all(gray, lines, sp, "python"), steady.measure_all(gray, lines, sp, "native", short="native")
    for a, b in zip(py, c):
        assert np.abs(a[1] - b[1]).max() < 1e-4 and np.abs(a[2] - b[2]).max() < 1e-9
    # the offset is where the steepest slope is: two slopes equal to rounding can change places (a clean step here)
    off = np.abs(np.concatenate([a[0] - b[0] for a, b in zip(py, c)]))
    assert (off < 1e-3).mean() > 0.8 and off.max() < 0.51
    assert max(a[1].max() for a in py) > 0.5


@pytest.mark.skipif(not steady.native.built(), reason="make -C native")
def test_near_a_line_by_geometry_is_the_same_in_c_and_in_python_and_is_the_true_distance():
    rng = np.random.default_rng(14)
    lines = [np.cumsum(rng.normal(1.0, 1.2, (int(n), 2)), axis=0) + rng.uniform(-10, 120, 2)
             for n in [1, 2, 40, 1, 60, 3, 25]] + [np.array([[30.0, 30.0], [30.0, 30.0], [70.0, 30.0]])]
    xy, lens = np.concatenate(lines), np.array([len(line) for line in lines])
    points = rng.uniform([-20, -20], [180, 140], (4000, 2))
    points = np.vstack([points, [[50.0, 33.0], [50.0, 33.0000001], [73.0, 30.0], [72.0, 32.5], [30.0, 27.0]]])
    py = steady.near_lines(points, xy, lens, 3.0, (160, 120), "python")
    c = steady.near_lines(points, xy, lens, 3.0, (160, 120), "native")
    assert np.array_equal(py, c) and 100 < py.sum() < len(py) - 100
    for impl in ("python", "native"):                    # against the last line alone: a stretch from (30, 30) to (70, 30)
        alone = steady.near_lines(points[-5:], lines[-1], np.array([3]), 3.0, (160, 120), impl)
        assert alone.tolist() == [True, False, True, False, True]
    assert not steady.near_lines(points, np.zeros((0, 2)), np.zeros(0, int), 3.0, (160, 120), "python").any()
    assert not steady.near_lines(points, np.zeros((0, 2)), np.zeros(0, int), 3.0, (160, 120), "native").any()
    assert not steady.near_lines(points, lines[0], np.array([1]), 3.0, (160, 120), "native").any()   # one point: no segment


def test_geometry_and_the_distance_maps_agree_away_from_the_threshold():
    a, b = steady.Steady(steady.SteadyParams(nearness="geometry")), steady.Steady(steady.SteadyParams())
    for t in range(30):
        for st in (a, b):
            st.step(_passing(t), [_vline(175.0 - 3 * t)] if t % 5 == 0 else None)
    assert len(a.tracks) == len(b.tracks) == 1
    assert np.array_equal(a.tracks[0].xy, b.tracks[0].xy) and np.array_equal(a.tracks[0].gain, b.tracks[0].gain)


def test_corners_followed_on_between_finds_give_the_same_motion_with_fewer_finds(monkeypatch):
    calls = {"n": 0}
    find = cv2.goodFeaturesToTrack
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), find(*a, **k))[1])
    fits = {}
    for every in (1, 5):
        calls["n"] = 0
        st = steady.Steady(steady.SteadyParams(corners_every=every), remember=16)
        for t in range(16):
            st.step(_passing(t), None)
        fits[every] = (np.array(st.motions), calls["n"])
    assert fits[1][1] == 15 and fits[5][1] <= 5
    centre = np.array([79.5, 59.5, 1.0])
    for kept, fresh in zip(fits[5][0], fits[1][0]):          # 3 pixels to the left a frame, either way
        assert np.abs(kept @ centre - [76.5, 59.5]).max() < 0.2 and np.abs(kept @ centre - fresh @ centre).max() < 0.2


@pytest.mark.parametrize("together", [True, False])
def test_doubles_looked_for_less_often_are_looked_for_after_a_birth_and_both_ways_agree(together):
    st = steady.Steady(steady.SteadyParams(doubles_every=4), together=together)
    due = []
    for t in range(12):                          # a line is born at frame 5: looked for at 6, then every 4th
        st._fresh = t == 5
        due.append(st._doubles_due())
        st._fresh = False
    assert due == [False, False, False, True, False, True, False, False, False, True, False, False]
    a = steady.Steady(steady.SteadyParams(doubles_every=4, corners_every=3), together=True)
    b = steady.Steady(steady.SteadyParams(doubles_every=4, corners_every=3), together=False)
    for t in range(20):
        for st in (a, b):
            st.step(_passing(t), [_vline(175.0 - 3 * t), _vline(176.5 - 3 * t)[10:60]] if t % 5 == 0 else None)
        assert [tr.ident for tr in a.tracks] == [tr.ident for tr in b.tracks]
        assert all(np.array_equal(x.xy, y.xy) for x, y in zip(a.tracks, b.tracks))
