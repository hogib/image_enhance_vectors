import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_enhance_vectors import synth, synth_video
from image_enhance_vectors.synth import Cable, Ellipse, Polygon
from image_enhance_vectors.synth_video import VideoTruth

W, H, N = 160, 96, 10


@pytest.fixture(scope="module")
def clip():
    return synth_video.generate_clip(2_000_000, N, 30.0, W, H, keep_clean=True)


def test_objects_move_exactly_under_a_similarity():
    s, th, sh = 1.3, 0.4, np.array([5.0, -7.0])
    pts = np.random.default_rng(0).uniform(0, 100, (200, 2))
    moved_pts = pts @ (s * synth._rot(th)).T + sh
    poly = Polygon(np.array([[10, 10], [60, 15], [40, 70]], float))
    np.testing.assert_allclose(poly.moved(s, th, sh).sdf(moved_pts), s * poly.sdf(pts), atol=1e-9)
    circ = Ellipse(50, 40, 20, 20, 0.0)
    np.testing.assert_allclose(circ.moved(s, th, sh).sdf(moved_pts), s * circ.sdf(pts), atol=1e-9)
    ell = Ellipse(50, 40, 30, 12, 0.3)
    xy, _ = ell.boundary()
    np.testing.assert_allclose(ell.moved(s, th, sh).sdf(xy @ (s * synth._rot(th)).T + sh), 0, atol=1e-9)
    cab = Cable(np.array([[0, 0], [100, 50.0]]), 2.0)
    m = cab.moved(s, th, sh)
    assert m.width == pytest.approx(2.6)
    np.testing.assert_allclose(m.distance(moved_pts), s * cab.distance(pts), atol=1e-9)


def test_camera_round_trip_and_motion(clip):
    cam = clip.truth.camera()
    w = np.random.default_rng(1).uniform(0, 300, (50, 2))
    for t in (0, 4, N - 1):
        np.testing.assert_allclose(cam.to_world(t, cam.to_image(t, w)), w, atol=1e-9)
    m, b = cam.motion(2, 7)
    np.testing.assert_allclose(cam.to_image(2, w) @ m.T + b, cam.to_image(7, w), atol=1e-9)


def test_view_stays_inside_the_world(clip):
    cam = clip.truth.camera()
    ww, wh = clip.record["world"]
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float)
    for t in range(N):
        c = cam.to_world(t, corners)
        assert (c >= 0).all() and (c[:, 0] <= ww).all() and (c[:, 1] <= wh).all()


def test_frames_follow_the_true_motion(clip):
    # The clean frame t, moved by the true motion, is frame t + 1 where both see the scene (textures move with
    # their shapes; bilinear resampling leaves a small residual).
    cam = clip.truth.camera()
    worst = 0.0
    for t in range(N - 1):
        m, b = cam.motion(t, t + 1)
        off = m @ np.array([0.5, 0.5]) + b - 0.5
        a = clip.clean[t].astype(np.float32)
        warped = cv2.warpAffine(a, np.hstack([m, off[:, None]]), (W, H), flags=cv2.INTER_LINEAR, borderValue=-1)
        mask = cv2.erode((warped >= 0).all(axis=2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if mask.mean() < 0.5:
            continue
        err = np.abs(warped - clip.clean[t + 1].astype(np.float32))[mask].mean()
        worst = max(worst, err)
    assert worst < 2.0


def test_truth_is_in_frame_and_on_the_rendered_step(clip):
    vt = clip.truth
    for t in (0, N // 2, N - 1):
        truth, sid, lid = vt.frame(t)
        assert len(truth.step_xy) > 300 and len(sid) == len(truth.step_xy)
        assert ((truth.step_xy >= 0).all() and (truth.step_xy[:, 0] < W).all() and (truth.step_xy[:, 1] < H).all())
        lin = synth.srgb_to_linear(clip.clean[t][..., ::-1].astype(np.float64) / 255)
        luma = 255 * (0.299 * lin[..., 0] + 0.587 * lin[..., 1] + 0.114 * lin[..., 2])
        sel = truth.step_contrast_clean > 40
        if sel.sum() < 100:
            continue
        xy, n = truth.step_xy[sel].astype(np.float64), truth.step_normal[sel].astype(np.float64)
        mid = synth._sample_bilinear(luma, xy)
        a = synth._sample_bilinear(luma, xy + synth.CONTRAST_PROBE * n)
        b = synth._sample_bilinear(luma, xy - synth.CONTRAST_PROBE * n)
        assert np.median(np.abs(mid - (a + b) / 2) / np.abs(a - b)) < 0.08


def test_truth_ids_are_stable(clip):
    # A sample seen in two frames is the same world point: its image positions differ by exactly the motion.
    vt = clip.truth
    cam = vt.camera()
    t0, s0, _ = vt.frame(1)
    t1, s1, _ = vt.frame(6)
    common, i0, i1 = np.intersect1d(s0, s1, return_indices=True)
    assert len(common) > 100
    m, b = cam.motion(1, 6)
    np.testing.assert_allclose(t0.step_xy[i0].astype(np.float64) @ m.T + b, t1.step_xy[i1], atol=1e-3)


def test_snow_and_jpeg(clip):
    vt = clip.truth
    assert vt.snow_xy.shape == (N, clip.record["snow"]["n"], 2)
    for b in clip.jpegs:
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (H, W, 3)


def test_deterministic():
    a = synth_video.generate_clip(2_000_003, 4, 30.0, W, H)
    b = synth_video.generate_clip(2_000_003, 4, 30.0, W, H)
    assert a.jpegs == b.jpegs and a.record == b.record
    assert np.array_equal(a.truth.step_ids, b.truth.step_ids)


def test_write_and_load(tmp_path, clip):
    synth_video.write_clip(clip, tmp_path / "c")
    assert len(list((tmp_path / "c" / "frames").glob("*.jpg"))) == N
    assert (tmp_path / "c" / "preview.jpg").exists()
    json.loads((tmp_path / "c" / "clip.json").read_text())
    vt = VideoTruth.load(tmp_path / "c" / "truth.npz")
    for k, v in clip.truth.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(vt, k)), k
    frames = synth_video.read_frames(tmp_path / "c")
    assert len(frames) == N
    np.testing.assert_array_equal(frames[3], cv2.imdecode(np.frombuffer(clip.jpegs[3], np.uint8), cv2.IMREAD_COLOR))


def test_seed_ranges_match_the_split_record():
    j = json.loads((Path(__file__).resolve().parents[1] / "splits" / "synthetic.json").read_text())
    assert j["video"]["dev_seeds"] == [synth_video.VIDEO_DEV_SEEDS.start, synth_video.VIDEO_DEV_SEEDS.stop - 1]
    assert j["video"]["test_seeds"] == [synth_video.VIDEO_TEST_SEEDS.start, synth_video.VIDEO_TEST_SEEDS.stop - 1]
