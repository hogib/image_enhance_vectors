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


# --- profile "seabed" -------------------------------------------------------------------------------------------------

SW, SH, SN = 320, 192, 12


@pytest.fixture(scope="module")
def seabed():
    # the first dev seed whose small clip has objects with parallax and caustics
    for seed in range(synth_video.SEABED_DEV_SEEDS.start, synth_video.SEABED_DEV_SEEDS.start + 40):
        c = synth_video.generate_clip(seed, SN, 30.0, SW, SH, keep_clean=True, profile="seabed")
        if c.record["n_objects_with_parallax"] >= 2 and c.record["caustics"]["amplitude"] > 0.1 \
                and c.record["parallax_strength"] > 0.08:
            return c
    raise AssertionError("no small seabed clip with parallax and caustics among the first 40 seeds")


def _grad(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def test_seabed_is_deterministic_and_recorded(seabed):
    again = synth_video.generate_clip(seabed.seed, SN, 30.0, SW, SH, profile="seabed")
    assert again.jpegs == seabed.jpegs and again.sharp == seabed.sharp and again.record == seabed.record
    r = seabed.record
    assert r["profile"] == "seabed" and 1.2 <= r["water"]["blur_sigma_px"] <= 3.0
    assert "ripples" in r["background"] and len(r["background"]["texture"]) == 7
    assert all("parallax" in o for o in r["objects"] if o["kind"] != "cable")


def test_seabed_has_a_sharp_reference_of_every_frame(seabed):
    assert len(seabed.sharp) == SN
    cam = cv2.imdecode(np.frombuffer(seabed.jpegs[5], np.uint8), cv2.IMREAD_COLOR)
    ref = cv2.imdecode(np.frombuffer(seabed.sharp[5], np.uint8), cv2.IMREAD_COLOR)
    assert ref.shape == cam.shape
    assert _grad(ref) > 1.3 * _grad(cv2.GaussianBlur(cam, (0, 0), 1.0))          # sharper, grain aside
    assert abs(float(ref.mean()) - float(cam.mean())) < 6                          # same light, water, exposure
    blurred = cv2.GaussianBlur(ref, (0, 0), seabed.record["water"]["blur_sigma_px"])
    assert np.abs(blurred.astype(float) - cam).mean() < np.abs(ref.astype(float) - cam).mean()


def test_seabed_is_more_textured_than_the_first_set(seabed, clip):
    first = synth_video.generate_clip(2_000_000, 4, 30.0, SW, SH, keep_clean=True)
    assert _grad(seabed.clean[0]) > 1.5 * _grad(first.clean[0])


def test_parallax_truth_follows_its_object(seabed):
    vt = seabed.truth
    assert vt.step_par is not None and (vt.step_par != 0).any() and (vt.step_par == 0).any()
    cam = vt.camera()
    moved = np.abs(vt.cam_c[-1] - vt.cam_c[0]).max()
    assert moved > 5                                             # the camera pans in this clip
    par = vt.step_par != 0
    # a parallax sample's place in the last frame differs from the planar place by s * |k| * the camera's travel
    t = SN - 1
    ids = np.nonzero(par)[0][:200]
    planar = cam.to_image(t, vt.step_xy_w[ids].astype(np.float64))
    actual = cam.to_image(t, vt.step_world(t, ids))
    expect = vt.cam_s[t] * np.abs(vt.step_par[ids])[:, None] * np.abs(vt.cam_c[t] - vt.cam_c[0])[None, :]
    np.testing.assert_allclose(np.abs(actual - planar), np.abs(expect @ np.abs(synth._rot(float(vt.cam_theta[t]))).T),
                               atol=0.35 * float(np.abs(expect).max()) + 1e-6)
    # and the truth lies on the step of the rendered clean frame, for parallax objects as for the others
    truth, sid, _ = vt.frame(t)
    lin = synth.srgb_to_linear(seabed.clean[t][..., ::-1].astype(np.float64) / 255)
    luma = 255 * (0.299 * lin[..., 0] + 0.587 * lin[..., 1] + 0.114 * lin[..., 2])
    for which in (vt.step_par[sid] != 0, vt.step_par[sid] == 0):
        sel = which & (truth.step_contrast_clean > 40)
        if sel.sum() < 30:
            continue
        xy, n = truth.step_xy[sel].astype(np.float64), truth.step_normal[sel].astype(np.float64)
        mid = synth._sample_bilinear(luma, xy)
        a = synth._sample_bilinear(luma, xy + synth.CONTRAST_PROBE * n)
        b = synth._sample_bilinear(luma, xy - synth.CONTRAST_PROBE * n)
        assert np.median(np.abs(mid - (a + b) / 2) / np.abs(a - b)) < 0.2


def test_seabed_writes_sharp_frames_and_parallax_in_the_truth_file(tmp_path, seabed):
    synth_video.write_clip(seabed, tmp_path / "c")
    assert len(list((tmp_path / "c" / "sharp").glob("*.jpg"))) == SN
    vt = VideoTruth.load(tmp_path / "c" / "truth.npz")
    assert np.array_equal(vt.step_par, seabed.truth.step_par)
    objects = json.loads((tmp_path / "c" / "clip.json").read_text())["objects"]
    mask = synth_video.interior_mask(objects, vt.camera(), SN - 1, SW, SH)
    truth, sid, _ = vt.frame(SN - 1)
    par = vt.step_par[sid] != 0
    if par.sum() > 20:      # the interiors follow parallax objects too: their truth lies on the mask's border
        xy = truth.step_xy[par] + 2.0 * truth.step_normal[par]
        inside = mask[np.clip(xy[:, 1].astype(int), 0, SH - 1), np.clip(xy[:, 0].astype(int), 0, SW - 1)]
        xy2 = truth.step_xy[par] - 2.0 * truth.step_normal[par]
        inside2 = mask[np.clip(xy2[:, 1].astype(int), 0, SH - 1), np.clip(xy2[:, 0].astype(int), 0, SW - 1)]
        assert np.mean(inside != inside2) > 0.8


def test_the_first_profile_is_unchanged_and_unknown_profiles_are_refused():
    a = synth_video.generate_clip(2_000_003, 4, 30.0, W, H)
    assert a.sharp is None and a.truth.step_par is None and "profile" not in a.record
    with pytest.raises(ValueError):
        synth_video.generate_clip(2_000_003, 4, 30.0, W, H, profile="other")


def test_seabed_seed_ranges_match_the_split_record():
    j = json.loads((Path(__file__).resolve().parents[1] / "splits" / "synthetic.json").read_text())
    assert j["video_seabed"]["dev_seeds"] == [synth_video.SEABED_DEV_SEEDS.start, synth_video.SEABED_DEV_SEEDS.stop - 1]
    assert j["video_seabed"]["test_seeds"] == [synth_video.SEABED_TEST_SEEDS.start,
                                               synth_video.SEABED_TEST_SEEDS.stop - 1]
