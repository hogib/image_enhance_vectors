import csv
import json
import os

import numpy as np
import pytest

from image_enhance_vectors import cli, correct, metrics, score_video, synth_video
from image_enhance_vectors.synth import Truth

needs_ee_vis = pytest.mark.skipif(not os.access(correct.DEFAULT_EE_VIS, os.X_OK),
                                  reason="native/build/ee_vis not built (make -C native)")
NO_SNOW = (np.zeros((0, 2)), np.zeros(0))


def test_flicker_zero_for_edges_that_follow_the_motion():
    rng = np.random.default_rng(0)
    prev = np.floor(rng.uniform(10, 90, (300, 2))) + 0.5
    m, b = np.eye(2), np.array([3.0, -2.0])
    cur = prev @ m.T + b
    assert score_video.flicker_counts(prev, cur, (m, b), 100, 100, 4, NO_SNOW, NO_SNOW)[0] == 0
    # the same edges, but the motion ignored: most pixels lose their counterpart
    u, n = score_video.flicker_counts(prev, cur, (np.eye(2), np.zeros(2)), 100, 100, 4, NO_SNOW, NO_SNOW)
    assert u / n > 0.5


def test_flicker_counts_appearing_and_vanishing_edges():
    prev = np.array([[20.5, 20.5], [50.5, 50.5]])
    cur = np.array([[20.5, 20.5], [70.5, 30.5]])
    assert score_video.flicker_counts(prev, cur, (np.eye(2), np.zeros(2)), 100, 100, 4, NO_SNOW, NO_SNOW) == (2, 4)
    # snow over the vanished and the new pixel: neither counts
    snow = (np.array([[50.5, 50.5], [70.5, 30.5]]), np.array([2.0, 2.0]))
    assert score_video.flicker_counts(prev, cur, (np.eye(2), np.zeros(2)), 100, 100, 4, snow, snow) == (0, 2)


def test_score_steps_dont_care_discs():
    ys = np.arange(10.1, 90, 0.2)
    xy = np.column_stack([np.full_like(ys, 50.3), ys]).astype(np.float32)
    n = len(xy)
    z2, z1 = np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    t = Truth(100, 100, xy, np.tile(np.float32([1, 0]), (n, 1)), np.full(n, 99, np.float32),
              np.full(n, 99, np.float32), np.zeros(n, np.int16), z2, z2, z1, z1, z1, np.zeros(0, np.int16))
    mask = np.zeros((100, 100), bool)
    mask[10:90, 50] = True
    mask[30, 20] = True  # a snow speck found as an edge
    base = metrics.score_steps(mask, t, d=1, min_contrast=8)
    assert base == metrics.Counts(80, 81, 80)
    # a disc on the speck excuses it, and nothing else changes
    speck = metrics.score_steps(mask, t, d=1, min_contrast=8, dont_care_xy=np.array([[20.5, 30.5]]),
                                dont_care_r=np.array([1.5]))
    assert speck == metrics.Counts(80, 80, 80)
    # a disc on the edge: the 5 truth pixels within r + 1 = 2.5 px are no longer required, and the output pixels
    # there are not counted against precision
    on_edge = metrics.score_steps(mask, t, d=1, min_contrast=8, dont_care_xy=np.array([[50.5, 60.5]]),
                                  dont_care_r=np.array([1.5]))
    assert on_edge.n_truth == 75 and on_edge.recall == 1 and on_edge.n_pred <= 77


def test_score_steps_object_interior():
    ys = np.arange(10.1, 90, 0.2)
    xy = np.column_stack([np.full_like(ys, 50.3), ys]).astype(np.float32)
    n = len(xy)
    z2, z1 = np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    t = Truth(100, 100, xy, np.tile(np.float32([1, 0]), (n, 1)), np.full(n, 99, np.float32),
              np.full(n, 99, np.float32), np.zeros(n, np.int16), z2, z2, z1, z1, z1, np.zeros(0, np.int16))
    mask = np.zeros((100, 100), bool)
    mask[10:90, 50] = True
    mask[30:40, 70] = True   # texture inside the object (the object is the half plane x > 50)
    mask[30:40, 20] = True   # the same outside it
    mask[50:60, 52] = True   # a doubled edge just inside the object, 2 px from the true edge
    interior = np.zeros((100, 100), bool)
    interior[:, 51:] = True
    assert metrics.score_steps(mask, t, d=2, min_contrast=8) == metrics.Counts(80, 110, 80)
    c = metrics.score_steps(mask, t, d=2, min_contrast=8, interior=interior)
    # the texture inside is set aside and counted on its own; outside it and the doubled edge stay false
    assert c == metrics.Counts(80, 100, 80, 10)
    assert c + c == metrics.Counts(160, 200, 160, 20)


def test_interior_mask_follows_the_camera():
    objects = [{"kind": "ellipse", "center": [60.0, 40.0], "axes": [20.0, 10.0], "theta": 0.0},
               {"kind": "polygon", "vertices": [[100, 10], [120, 10], [120, 30], [100, 30]]},
               {"kind": "cable", "points": [[0, 80], [160, 80]], "width": 3.0}]
    centre = np.array([80.0, 50.0])
    cam = synth_video.Camera(np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([centre, centre + [10.0, 0.0]]),
                             centre)
    m0 = synth_video.interior_mask(objects, cam, 0, 160, 100)
    assert m0[40, 60] and m0[40, 45] and not m0[40, 38] and not m0[52, 60]   # the ellipse
    assert m0[20, 110] and not m0[20, 98] and not m0[32, 110]                # the square
    assert not m0[80].any()                                                  # no cable
    assert abs(int(m0.sum()) - (np.pi * 20 * 10 + 400)) < 40
    # the camera moves 10 px to the right in the world: the picture moves 10 px to the left
    m1 = synth_video.interior_mask(objects, cam, 1, 160, 100)
    assert np.array_equal(m1[:, :-10], m0[:, 10:])


@pytest.fixture(scope="module")
def tiny_video_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("sv") / "set"
    assert cli.main(["synth-video", "--out", str(out), "--split", "dev", "--n", "2", "--seconds", "0.2",
                     "--fps", "30", "--width", "160", "--height", "96", "--workers", "2"]) == 0
    return out


def test_synth_video_cli(tiny_video_set):
    assert (tiny_video_set / "DONE").exists()
    prov = json.loads((tiny_video_set / "provenance.json").read_text())
    assert prov["n_written"] == 2 and prov["parameters"]["n_frames"] == 6
    assert len(list((tiny_video_set / "c2000000" / "frames").glob("*.jpg"))) == 6


@needs_ee_vis
def test_score_video_cli(tiny_video_set, tmp_path):
    best = tmp_path / "best.csv"
    with open(best, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "arm", "scale", "d", "sigma", "low"])
        w.writerow(["degraded", "A", 1, 1.0, 1.0, 28])
        w.writerow(["eeye", "C", 2, 2.0, 0.0, 80])
    out = tmp_path / "run"
    assert cli.main(["score-video", "--set", str(tiny_video_set), "--settings", str(best), "--out", str(out),
                     "--workers", "2"]) == 0
    assert (out / "DONE").exists()
    with open(out / "per_frame.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 6 * 2
    assert all(int(r["blink_pairs"]) == 0 for r in rows if r["frame"] == "0")
    assert any(int(r["blink_pairs"]) > 0 for r in rows if r["frame"] != "0")
    with open(out / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 2
    for r in summary:
        assert 0 <= float(r["f"]) <= 1 and 0 <= float(r["blink"]) <= 1 and 0 <= float(r["flicker"]) <= 1
        assert float(r["inside"]) >= 0
    assert all("n_inside" in r for r in rows)
    assert "inside px/frame" in (out / "summary.md").read_text()
    # counting the interiors as false, as before: no output is set aside, and precision cannot be higher
    old = tmp_path / "old"
    assert cli.main(["score-video", "--set", str(tiny_video_set), "--settings", str(best), "--out", str(old),
                     "--workers", "2", "--count-interiors"]) == 0
    with open(old / "summary.csv") as f:
        before = list(csv.DictReader(f))
    for r, b in zip(summary, before):
        assert float(b["inside"]) == 0 and float(b["precision"]) <= float(r["precision"]) + 1e-12
        assert float(b["recall"]) == float(r["recall"])


def test_score_video_with_arm_e_per_frame(tiny_video_set, tmp_path):
    canny = tmp_path / "canny.csv"
    with open(canny, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "arm", "scale", "d", "sigma", "low"])
        w.writerow(["degraded", "A", 1, 2.0, 1.0, 28])
    vectors = tmp_path / "vectors.csv"
    with open(vectors, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "refine_on", "scale", "measurement", "sigma", "low", "d"])
        w.writerow(["degraded", "raw", 2, "ridge", 0.5, 40, 2.0])
        w.writerow(["degraded", "raw", 2, "model", 0.5, 40, 2.0])   # run only when asked for
        w.writerow(["degraded", "input", 2, "ridge", 0.5, 40, 2.0])  # the ablation is never run here
    settings = score_video.load_settings([canny, vectors])
    assert [(s["arm"], s["measurement"]) for s in settings] == [("A", ""), ("E", "ridge")]
    assert len(score_video.load_settings([canny, vectors], ("ridge", "model"))) == 3
    out = tmp_path / "run"
    assert cli.main(["score-video", "--set", str(tiny_video_set), "--settings", str(canny), str(vectors),
                     "--out", str(out), "--workers", "2"]) == 0
    with open(out / "summary.csv") as f:
        summary = {r["arm"]: r for r in csv.DictReader(f)}
    assert set(summary) == {"A", "E"} and summary["E"]["measurement"] == "ridge"
    # vectors refined on the same frames find about what Canny finds
    assert float(summary["E"]["f"]) > 0.5 * float(summary["A"]["f"]) > 0
    assert "| degraded | E | 2 | ridge |" in (out / "summary.md").read_text()


def test_score_video_with_tracked_arm(tiny_video_set, tmp_path):
    vectors = tmp_path / "vectors.csv"
    with open(vectors, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "refine_on", "scale", "measurement", "sigma", "low", "d"])
        w.writerow(["degraded", "raw", 2, "ridge", 0.5, 40, 2.0])
        w.writerow(["degraded", "raw", 4, "ridge", 0.5, 40, 2.0])   # left out by --scales
    out = tmp_path / "run"
    assert cli.main(["score-video", "--set", str(tiny_video_set), "--settings", str(vectors), "--out", str(out),
                     "--workers", "2", "--scales", "2", "--track", "1,3", "--track-motion", "fit,true"]) == 0
    with open(out / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert sorted((r["arm"], r["keyframe"], r["motion"]) for r in summary) == [
        ("E", "0", ""), ("T", "1", "fit"), ("T", "1", "true"), ("T", "3", "fit"), ("T", "3", "true")]
    e = next(r for r in summary if r["arm"] == "E")
    for r in summary:
        assert float(r["ms"]) > 0
        # carried vectors find about what per-frame vectors find
        assert float(r["f"]) > 0.8 * float(e["f"]) > 0
