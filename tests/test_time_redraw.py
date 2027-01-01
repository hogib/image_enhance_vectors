import csv

import cv2
import numpy as np
import pytest

from image_enhance_vectors import cli, detect, redraw, steady, time_redraw, vectorize
from test_detect import export


def _frames(n, w=160, h=120):
    out = []
    for t in range(n):
        g = np.full((h, w), 60, np.uint8)
        g[:, 80 + t:] = 160
        g = cv2.GaussianBlur(g, (0, 0), 1.5)
        out.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    return out


def test_every_stage_is_timed_and_the_modules_are_left_as_they_were(tmp_path):
    before = (detect.ridge, vectorize.trace_chains, redraw.fit_chain, steady.measure, steady.Steady._move)
    model = export(tmp_path, "toy", 160, 120)
    rows = time_redraw.time_clip(_frames(12), model, 1, 3, warmup=2)
    assert (detect.ridge, vectorize.trace_chains, redraw.fit_chain, steady.measure, steady.Steady._move) == before
    assert {r["frame"] for r in rows} == set(range(2, 12))
    assert {r["stage"] for r in rows} == set(time_redraw.STAGES)
    at = lambda f, stage: [r["ms"] for r in rows if r["frame"] == f and r["stage"] == stage][0]
    assert at(3, "detector") > 0 and at(4, "detector") == 0 and at(4, "lines: ridge") == 0
    assert at(4, "warp") > 0 and at(4, "track: measure") > 0
    summary = time_redraw.summarize([{"config": "c", **r} for r in rows])
    tot = [r for r in summary if r["stage"] == "total"][0]
    assert tot["detector_frames_ms"] > tot["other_frames_ms"] > 0
    assert "| warp |" in time_redraw.markdown(summary, 50)


def test_the_command_writes_a_summary_and_takes_an_unfinished_run_up_again(tmp_path):
    images = tmp_path / "frames"
    images.mkdir()
    for i, f in enumerate(_frames(14)):
        cv2.imwrite(str(images / f"frame{i:06d}.png"), f)
    models = tmp_path / "models"
    models.mkdir()
    export(models, "toy", 160, 120)
    argv = ["time-redraw", "--images", str(images), "--frames", "14", "--corrected", "--model", "toy", "--models",
            str(models), "--configs", "1:1", "1:4", "--warmup", "3", "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 0
    out = tmp_path / "out"
    assert (out / "DONE").exists() and "1/1 every 4" in (out / "summary.md").read_text()
    with open(out / "summary.csv", newline="") as f:
        assert {r["config"] for r in csv.DictReader(f)} == {"1/1 every 1", "1/1 every 4"}
    assert cli.main(argv) == 2                       # a finished folder is not written over


def test_live_the_detector_runs_beside_the_frames_and_its_results_arrive_late(tmp_path):
    model = export(tmp_path, "toy", 160, 120)
    rows = time_redraw.time_live(_frames(30), model, 1, 1, fps=50.0, detector_threads=1, warmup=2)
    assert [r["frame"] for r in rows] == list(range(2, 30))
    got = [r for r in rows if r["handed"]]
    assert got and all(r["age"] >= 1 and r["detector_ms"] > 0 and r["turnaround_ms"] >= r["detector_ms"] for r in got)
    assert all(r["age"] == 0 for r in rows if not r["handed"]) and rows[-1]["lines"] >= 1
    summary = time_redraw.summarize_live([{"config": "c", **r} for r in rows], 50.0, 50.0)
    assert summary[0]["results"] == len(got) and summary[0]["age_mean"] >= 1 and summary[0]["frame_ms_mean"] > 0
    assert "| c |" in time_redraw.markdown_live(summary, 50.0, 50.0)


def test_the_live_command_writes_its_summary(tmp_path):
    images = tmp_path / "frames"
    images.mkdir()
    for i, f in enumerate(_frames(20)):
        cv2.imwrite(str(images / f"frame{i:06d}.png"), f)
    models = tmp_path / "models"
    models.mkdir()
    export(models, "toy", 160, 120)
    out = tmp_path / "out"
    assert cli.main(["time-redraw", "--images", str(images), "--frames", "20", "--corrected", "--model", "toy",
                     "--models", str(models), "--configs", "1:2", "--warmup", "3", "--live", "--detector-threads", "1",
                     "--fps", "50", "--out", str(out)]) == 0
    assert (out / "DONE").exists() and "started again after 2 frames" in (out / "summary.md").read_text()


def test_live_with_cores_pinned_runs_and_leaves_this_process_where_it_was(tmp_path):
    import os
    model = export(tmp_path, "toy", 160, 120)
    before = os.sched_getaffinity(0)
    core = min(before)
    rows = time_redraw.time_live(_frames(12), model, 1, 1, fps=50.0, detector_threads=1, warmup=2,
                                 pin=((core,), tuple(sorted(before))))
    assert len(rows) == 10 and os.sched_getaffinity(0) == before


def test_the_correction_a_frame_at_a_time_gives_the_runners_frames_and_the_whole_pipeline_is_timed(tmp_path):
    from image_enhance_vectors import correct
    from image_enhance_vectors.frames import from_yuv422, to_yuv422
    frames = _frames(12)
    h, w = frames[0].shape[:2]
    ref = correct.enhance(frames, still=False, fps=20)
    one = correct.Corrector(w, h, 20)
    for f, r in zip(frames, ref):
        assert np.array_equal(from_yuv422(one.correct(np.frombuffer(to_yuv422(f), np.uint8)), w, h), r)
    one.close()
    model = export(tmp_path, "toy", 160, 120)
    rows = time_redraw.time_live(frames, model, 1, 1, fps=50.0, detector_threads=1, warmup=2, whole=True)
    assert len(rows) == 10
    assert all(r["eeye_ms"] > 0 and r["to_bgr_ms"] > 0 and r["to_yuv_ms"] > 0 for r in rows)
    assert all(r["ms"] > r["eeye_ms"] + r["to_bgr_ms"] + r["to_yuv_ms"] for r in rows)
    summary = time_redraw.summarize_live([{"config": "c", **r} for r in rows], 50.0, 50.0)
    assert summary[0]["eeye_ms_mean"] > 0 and "whole pipeline" in time_redraw.markdown_live(summary, 50.0, 50.0)
    rows = time_redraw.time_live(frames, model, 1, 1, fps=50.0, detector_threads=1, warmup=2, whole=True, luma=True)
    assert len(rows) == 10 and any(r["handed"] for r in rows) and rows[-1]["lines"] >= 1
    assert all(r["eeye_ms"] > 0 and r["to_yuv_ms"] > 0 for r in rows)
    with pytest.raises(ValueError):
        time_redraw.time_live(frames, model, 1, 1, luma=True)
