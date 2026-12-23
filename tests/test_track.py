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
