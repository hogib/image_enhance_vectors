import cv2
import numpy as np
import pytest

from image_enhance_vectors import refine, synth, synth_video, track, vectorize


def random_edges(n, seed=0, w=640, h=360):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(0, w, n), rng.uniform(0, h, n)])
    ang = rng.uniform(0, 2 * np.pi, n)
    return rng, xy, np.column_stack([np.cos(ang), np.sin(ang)]), np.array([w / 2, h / 2])


def similarity(zoom, angle, shift, centre):
    m = zoom * synth._rot(angle)
    return m, centre + np.asarray(shift, float) - m @ centre


CORNERS = np.array([[0.0, 0.0], [640, 0.0], [0.0, 360], [640, 360]])


def corner_error(a, b):
    return np.abs(track.apply(a, CORNERS) - track.apply(b, CORNERS)).max()


def test_fit_recovers_a_similarity_from_normal_offsets_with_noise_and_outliers():
    rng, xy, normal, centre = random_edges(2000)
    true = similarity(1.004, 0.003, (1.5, -0.8), centre)
    offset = ((track.apply(true, xy) - xy) * normal).sum(axis=1) + rng.normal(0, 0.1, len(xy))
    wild = rng.random(len(xy)) < 0.25          # a quarter of the points are on something else
    offset[wild] = rng.uniform(-3, 3, wild.sum())
    fit = track.fit_similarity(xy, normal, offset, np.ones(len(xy)), centre)
    assert fit.ok and fit.used == 2000 and 1300 < fit.inliers < 1700
    assert corner_error(fit.motion, true) < 0.03
    # without the robust weights the outliers pull the fit several times further off
    plain = track.fit_similarity(xy, normal, offset, np.ones(len(xy)), centre, irls=0)
    assert corner_error(plain.motion, true) > 2 * corner_error(fit.motion, true)


def test_fit_ignores_points_without_a_measurement():
    rng, xy, normal, centre = random_edges(500)
    true = similarity(1.0, 0.0, (2.0, 1.0), centre)
    offset = ((track.apply(true, xy) - xy) * normal).sum(axis=1)
    weight = np.ones(len(xy))
    weight[::2] = 0
    offset[::2] = 50.0
    fit = track.fit_similarity(xy, normal, offset, weight, centre)
    assert fit.ok and fit.used == 250 and corner_error(fit.motion, true) < 1e-6


def test_fit_refuses_what_it_cannot_determine():
    rng, xy, normal, centre = random_edges(500)
    one_way = np.tile([1.0, 0.0], (len(xy), 1))   # every edge vertical: the motion along them is not observable
    assert not track.fit_similarity(xy, one_way, np.ones(len(xy)), np.ones(len(xy)), centre).ok
    assert not track.fit_similarity(xy[:5], normal[:5], np.zeros(5), np.ones(5), centre).ok


def test_compose_and_normals():
    c = np.array([10.0, 20.0])
    a, b = similarity(1.1, 0.2, (3, -1), c), similarity(0.9, -0.5, (0, 4), c)
    pts = np.random.default_rng(0).uniform(0, 100, (20, 2))
    np.testing.assert_allclose(track.apply(track.compose(b, a), pts), track.apply(b, track.apply(a, pts)))
    np.testing.assert_allclose(track.rotate_normals(a, np.array([[1.0, 0.0]])), [[np.cos(0.2), np.sin(0.2)]])


@pytest.mark.parametrize("seed", [2_000_000, 2_000_001])
def test_motion_between_frames_of_a_clip_matches_the_camera(seed):
    w, h, s = 480, 270, 2
    clip = synth_video.generate_clip(seed, 6, 30.0, w, h)
    frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in clip.jpegs]
    cam = clip.truth.camera()
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]])
    p = refine.Params(radius=s + 1.0)
    for t in (1, 4):
        small = cv2.resize(cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY), (w // s, h // s), interpolation=cv2.INTER_AREA)
        chains = vectorize.control_points(vectorize.trace_chains(cv2.Canny(cv2.GaussianBlur(small, (0, 0), 0.5), 40, 80) > 0), s)
        r = refine.refine(refine.linear_luma(frames[t]), chains, p, "ridge")
        # predicted: the motion of the frame before (the camera's; a tracker has its own estimate of it)
        fit = track.estimate_motion(refine.linear_luma(frames[t + 1]), r.xy, chains.normal, chains.offsets, p, "ridge",
                                    predicted=cam.motion(t - 1, t))
        true = cam.motion(t, t + 1)
        assert fit.ok and fit.inliers > 100
        # a few hundred points on a small frame: within a quarter of a pixel anywhere in the picture
        assert np.abs(track.apply(fit.motion, corners) - track.apply(true, corners)).max() < 0.25


def test_solve_prior_holds_a_point_in_place():
    offsets = np.array([0, 5])
    m, w = np.full(5, 1.0), np.ones(5)
    p = refine.Params()
    free = refine.solve_offsets(m, w, offsets, p)
    held = refine.solve_offsets(m, w, offsets, p, prior=np.full(5, 3.0))
    np.testing.assert_allclose(free, 1.0, atol=0.03)
    np.testing.assert_allclose(held, 0.25, atol=0.01)   # 1 of measurement against 3 of history


def test_tracker_follows_a_clip_without_the_detector():
    from scipy.spatial import cKDTree
    w, h = 480, 270
    clip = synth_video.generate_clip(2_000_001, 12, 30.0, w, h)   # the camera speeds up to 14 px a frame
    frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in clip.jpegs]
    cam = clip.truth.camera()
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]])
    tp = track.TrackParams(keyframe=100)   # the detector runs on frame 0 only
    fitted, oracle = track.Tracker(2, 0.5, 40, "ridge", tp), track.Tracker(2, 0.5, 40, "ridge", tp)
    for t, f in enumerate(frames):
        luma, gray = refine.linear_luma(f), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        true = cam.motion(t - 1, t) if t else None
        pts = np.concatenate(fitted.step(luma, gray))
        ref = np.concatenate(oracle.step(luma, gray, true))
        assert fitted.stats["keyframe"] == (t == 0) and not fitted.stats["reset"]
        if t:
            # the fitted motion is the camera's, to within what the points' own errors and a corner with few
            # edges allow; each point's update takes up the rest
            assert np.abs(track.apply(fitted.motion, corners) - track.apply(true, corners)).max() < 1.0
        # as many points followed as with the true motion (the rest have left the picture), and on the truth's edges
        assert abs(len(pts) - len(ref)) <= 0.05 * len(ref)
        truth, _, _ = clip.truth.frame(t)
        known = np.concatenate([truth.step_xy, truth.line_xy]).astype(float)
        assert np.mean(cKDTree(known).query(pts, k=1)[0] < 1.5) > 0.9


def test_tracker_drops_what_is_no_longer_there():
    # a bright square that vanishes: its outline is followed while it is there and gone a few frames after
    rng = np.random.default_rng(0)
    def frame(with_square):
        img = np.full((120, 160), 60.0)
        if with_square:
            img[40:80, 50:110] = 150.0
        img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 1.5, img.shape)
        return np.clip(img, 0, 255).astype(np.float32), np.clip(img, 0, 255).astype(np.uint8)
    tp = track.TrackParams(keyframe=100, max_miss=3)
    tr = track.Tracker(2, 0.5, 40, "model", tp)
    counts = []
    for t in range(10):
        luma, gray = frame(t < 4)
        if t == 4:
            # keep the detector from running when the state empties: this test is about deaths only
            tr.tp = track.TrackParams(keyframe=10**6, max_miss=3)
        if t >= 4 and not len(tr.xy):
            counts.append(0)
            continue
        counts.append(sum(len(pl) for pl in tr.step(luma, gray)))
    assert min(counts[:4]) > 60
    assert counts[-1] == 0


def blurred_squares(t, second=False, w=200, h=140):
    rng = np.random.default_rng(t)
    img = np.full((h, w), 50.0)
    img[30:100, 40 + 2 * t:120 + 2 * t] = 160.0
    if second:
        img[20:60, 140 + 2 * t:180 + 2 * t] = 120.0
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 1.5, img.shape), 0, 255)
    return img.astype(np.float32), img.astype(np.uint8)


def test_tracker_calibrates_rarely_and_not_on_a_detector_frame():
    tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=3, calibrate=5))
    calibrated, detector = [], []
    for t in range(14):
        tr.step(*blurred_squares(t))
        calibrated.append(tr.stats["calibrated"])
        detector.append(tr.stats["keyframe"])
        assert not tr.stats["reset"]
    assert [t for t, d in enumerate(detector) if d] == [0, 3, 6, 9, 12]
    # the first frame has to; after that, the first frame after a detector frame that is 5 or more frames later
    assert [t for t, c in enumerate(calibrated) if c] == [0, 7, 13]
    # with the detector on every frame there is no other frame to put it on
    tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=1, calibrate=5))
    calibrated = []
    for t in range(7):
        tr.step(*blurred_squares(t))
        calibrated.append(tr.stats["calibrated"])
    assert [t for t, c in enumerate(calibrated) if c] == [0, 5]


def test_detector_frame_refines_only_what_is_not_tracked(monkeypatch):
    seen = []
    real = refine.refine
    def spy(luma, chains, *args, **kwargs):
        seen.append(len(chains.xy))
        return real(luma, chains, *args, **kwargs)
    monkeypatch.setattr(refine, "refine", spy)
    counts = {}
    for margin in (0.5, -1.0):
        seen.clear()
        tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=4, mask_margin=margin))
        shown = []
        for t in range(9):
            shown.append(sum(len(pl) for pl in tr.step(*blurred_squares(t, second=t >= 3))))
        counts[margin] = (list(seen), shown)
    (masked, shown), (unmasked, shown_all) = counts[0.5], counts[-1.0]
    # frame 0: everything is new. Frame 4: the second square is new and the first is tracked; frame 8: nothing is
    assert len(masked) == len(unmasked) == 3 and masked[0] == unmasked[0] > 100
    assert 40 < masked[1] < 0.6 * unmasked[1] and masked[2] < 0.15 * unmasked[2]
    # and the outcome is the same picture: both squares are followed either way
    assert shown[3] < 0.75 * shown[5] and abs(shown[-1] - shown_all[-1]) <= 0.05 * shown_all[-1]


def test_calibration_is_spread_over_frames_and_ends_where_a_whole_one_would():
    luma, gray = blurred_squares(0)
    tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=10, calibrate=3))
    parts = []
    for t in range(9):
        tr.step(luma, gray)          # the same frame every time: nothing moves, the calibration cannot change
        parts.append(len(tr._cal_parts))
    # frame 0 calibrates whole; the next starts on frame 11 at the earliest (after a detector frame)... with the
    # detector every 10 frames, frame 1 is the frame after one, but only 1 frame after the calibration: not due
    assert parts == [0] * 9
    tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=4, calibrate=3))
    whole, parts, started = None, [], []
    for t in range(11):
        tr.step(luma, gray)
        whole = tr.cal if t == 0 else whole
        parts.append(len(tr._cal_parts))
        started.append(tr.stats["calibrated"])
    # due from frame 3, started on frame 5 (the frame after the detector's), five parts on frames 5 to 9
    assert [t for t, c in enumerate(started) if c] == [0, 5]
    assert parts[4:11] == [0, 4, 3, 2, 1, 0, 0]
    assert tr.cal == whole and not tr._cal_parts


def test_motion_is_fitted_once_when_one_round_settles_it(monkeypatch):
    calls = []
    real = track.fit_similarity
    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(track, "fit_similarity", spy)
    rounds = {}
    for tol in (1.0, 0.02):
        tr = track.Tracker(2, 0.5, 40, "ridge", track.TrackParams(keyframe=100, motion_tol=tol))
        per_frame = []
        for t in range(6):
            calls.clear()
            pts = np.concatenate(tr.step(*blurred_squares(t)))
            per_frame.append(len(calls))
            assert not tr.stats["reset"]
        rounds[tol] = per_frame
        # the square moves 2 px a frame to the right; its left side is followed either way
        left = pts[(np.abs(pts[:, 0] - (40 + 2 * 5)) < 3) & (pts[:, 1] > 40) & (pts[:, 1] < 90)]
        assert len(left) > 15 and np.abs(left[:, 0] - 50.0).max() < 0.5
    # frame 1 starts from no motion and is 2 px off: fitted again; from then on the prediction is right
    assert rounds[1.0][0] == 0 and rounds[1.0][1] == 2 and rounds[1.0][2:] == [1, 1, 1, 1]
    assert all(a >= b for a, b in zip(rounds[0.02], rounds[1.0])) and sum(rounds[0.02]) > sum(rounds[1.0])
