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
