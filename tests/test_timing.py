import csv

import cv2
import numpy as np

from image_enhance_vectors import cli, refine, timing, track, vectorize


def step_image(w=160, h=96):
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), 60.0)
    img[:, w // 2:] = 150.0
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def test_every_stage_is_timed_and_refine_is_left_as_it_was():
    before = {n: getattr(refine, n) for n in timing._INSIDE}
    img = step_image()
    t, points = timing.time_scene(img, img, 2, 0.5, 40, "ridge", repeats=2)
    assert tuple(t) == timing.STAGES
    assert all(v >= 0 for v in t.values())
    assert t["measure"] > 0 and t["calibrate"] > 0 and t["solve"] > 0
    assert points > 0
    assert all(getattr(refine, n) is fn for n, fn in before.items())


def test_time_stages_command(tmp_path):
    data = tmp_path / "dev"
    assert cli.main(["synth", "--out", str(data), "--split", "dev", "--n", "2", "--width", "160",
                     "--height", "96"]) == 0
    settings = tmp_path / "best.csv"
    with open(settings, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "refine_on", "scale", "measurement", "sigma", "low", "d"])
        w.writeheader()
        for s in (1, 2):
            w.writerow({"input": "degraded", "refine_on": "raw", "scale": s, "measurement": "ridge", "sigma": 0.5,
                        "low": 40.0, "d": 2.0})
    out = tmp_path / "timing"
    args = ["time-stages", "--set", str(data), "--settings", str(settings), "--input", "degraded", "--repeats", "1"]
    assert cli.main([*args, "--out", str(out), "--scales", "1,2"]) == 0
    assert (out / "DONE").exists()
    with open(out / "timing.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["scale"] for r in rows} == {"1", "2"}
    assert {r["stage"] for r in rows} == {*timing.STAGES, "total", "Canny alone"}
    assert all(r["scenes"] == "2" for r in rows)
    total = {r["scale"]: float(r["median_ms"]) for r in rows if r["stage"] == "total"}
    assert all(v > 0 for v in total.values())
    assert "| total, ms (median; max) |" in (out / "timing.md").read_text()
    # a scale the settings file does not have is refused before anything is written
    assert cli.main([*args, "--out", str(tmp_path / "t4"), "--scales", "4"]) == 2
    assert not (tmp_path / "t4").exists()


def moving_square(n=8, w=200, h=140):
    """A square that moves; from frame 3 on a second one is there (new edges for the detector on frame 4)."""
    rng = np.random.default_rng(1)
    frames = []
    for t in range(n):
        img = np.full((h, w, 3), 50.0)
        img[30 + t:100 + t, 40 + 2 * t:120 + 2 * t] = 160.0
        if t >= 3:
            img[20 + t:60 + t, 140 + 2 * t:180 + 2 * t] = 120.0
        img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 2, img.shape)   # a camera's blur
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return frames


def test_stack_clock_gives_time_to_the_innermost_stage():
    clock = timing._StackClock()
    with clock.stage("outer"):
        with clock.stage("motion: rest"):
            assert clock.context() == "motion"
            with clock.stage("inner"):
                assert clock.context() == "motion"
        assert clock.context() == ""
    assert set(clock.t) == {"outer", "motion: rest", "inner"} and all(v >= 0 for v in clock.t.values())
    assert not clock.stack


def test_tracked_frames_are_timed_by_stage_and_the_modules_are_left_as_they_were():
    before = [(owner, name, owner.__dict__[name]) for owner, name, _ in timing._TRACK_PATCHES]
    frames = moving_square()
    rows = timing.time_clip(frames, frames, 2, 0.5, 40, "ridge", keyframe=4)
    assert [r["frame"] for r in rows] == list(range(8))
    assert rows[0]["detector"] and rows[4]["detector"] and not all(r["detector"] for r in rows)
    assert all(tuple(r["seconds"]) == timing.TRACK_STAGES and r["points"] > 0 for r in rows)
    between = next(r for r in rows if not r["detector"])["seconds"]
    detector = next(r for r in rows[1:] if r["detector"] and not r["reset"])["seconds"]
    # a frame between detector runs measures for the motion and for the points, and never runs the detector
    assert between["motion: measure"] > 0 and between["measure"] > 0 and between["solve"] > 0
    assert between["detect: trace chains"] == 0 and between["detect: measure"] == 0 and between["calibrate"] == 0
    # a frame with a detector run does both; the calibration is the first frame's
    assert detector["detect: trace chains"] > 0 and detector["detect: measure"] > 0
    assert detector["motion: measure"] > 0 and detector["measure"] > 0 and detector["calibrate"] == 0
    assert rows[0]["seconds"]["calibrate"] > 0
    assert all(owner.__dict__[name] is fn for owner, name, fn in before)
    assert track.Tracker._track is before[2][2] and vectorize.trace_chains is before[-2][2]


def test_summarize_track_adds_up():
    rows = []
    for frame, det in ((0, 1), (1, 0), (2, 1), (3, 0)):
        for stage in timing.TRACK_STAGES:
            rows.append({"clip": "c", "frame": frame, "scale": 2, "keyframe": 2, "sigma": 0.5, "low": 40.0,
                         "detector": det, "points": 100 + frame, "stage": stage,
                         "ms": (10.0 if det else 1.0) if stage == "measure" else 0.0})
    summary = {r["stage"]: r for r in timing.summarize_track(rows)}
    m = summary["measure"]
    assert (m["between_frames"], m["detector_frames"], m["all_frames"]) == (2, 1, 3)   # frame 0 is left out
    assert m["between_ms"] == 1.0 and m["detector_ms"] == 10.0 and m["all_ms"] == 4.0
    assert summary["total"]["all_ms"] == 4.0 and summary["grow"]["all_ms"] == 0.0
    assert m["between_points"] == 102.0
    assert "| **total** | 1.00 | 10.00 | 4.00 |" in timing.markdown_track(list(summary.values()))
    w = summary["worst frame"]
    assert (w["between_ms"], w["detector_ms"], w["all_ms"]) == (1.0, 10.0, 10.0)


def test_time_track_command(tmp_path):
    data = tmp_path / "video"
    assert cli.main(["synth-video", "--out", str(data), "--split", "dev", "--n", "1", "--seconds", "0.2",
                     "--width", "160", "--height", "96", "--workers", "1"]) == 0
    settings = tmp_path / "best.csv"
    with open(settings, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "refine_on", "scale", "measurement", "sigma", "low", "d"])
        w.writeheader()
        w.writerow({"input": "degraded", "refine_on": "raw", "scale": 2, "measurement": "ridge", "sigma": 0.5,
                    "low": 40.0, "d": 2.0})
    out = tmp_path / "timing"
    args = ["time-track", "--set", str(data), "--settings", str(settings), "--input", "degraded", "--track", "3"]
    assert cli.main([*args, "--out", str(out)]) == 0
    assert (out / "DONE").exists()
    with open(out / "timing.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["stage"] for r in rows} == {*timing.TRACK_STAGES, "total", "worst frame"}
    total = next(r for r in rows if r["stage"] == "total")
    assert total["all_frames"] == "5" and int(total["between_frames"]) + int(total["detector_frames"]) == 5
    assert float(total["all_ms"]) > 0
    assert "| **total** |" in (out / "timing.md").read_text()
    assert cli.main([*args, "--out", str(tmp_path / "t4"), "--scales", "4"]) == 2
    assert not (tmp_path / "t4").exists()
