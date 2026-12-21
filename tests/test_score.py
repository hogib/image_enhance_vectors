import csv
import json
import math
import os

import numpy as np
import pytest

from image_enhance_vectors import cli, correct, metrics, score
from image_enhance_vectors.synth import Truth

needs_ee_vis = pytest.mark.skipif(not os.access(correct.DEFAULT_EE_VIS, os.X_OK),
                                  reason="native/build/ee_vis not built (make -C native)")


@pytest.fixture(scope="module")
def tiny_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("sets") / "dev"
    assert cli.main(["synth", "--out", str(out), "--split", "dev", "--n", "2", "--width", "160",
                     "--height", "96"]) == 0
    return out


def test_upsample_thin_keeps_a_line_registered():
    # A vertical low-res edge in column 10 at s = 4 covers full-res x in [40, 44): after thinning it is one pixel
    # wide, inside that block.
    low = np.zeros((30, 40), bool)
    low[5:25, 10] = True
    full = score.upsample_thin(low, 4)
    assert full.shape == (120, 160)
    cols = np.nonzero(full[30:90].any(axis=0))[0]
    assert len(cols) == 1 and 40 <= cols[0] < 44
    assert full[30:90].sum() == 60
    assert score.upsample_thin(low, 1) is low


def test_downscale_needs_divisible_size():
    assert score.downscale(np.zeros((96, 160), np.uint8), 4).shape == (24, 40)
    with pytest.raises(ValueError):
        score.downscale(np.zeros((90, 160), np.uint8), 4)


def test_low_res_edges_are_displaced_by_half_a_low_res_pixel():
    # A vertical step at x = 80.0. Canny marks the pixel on one side of an edge: at full resolution that is half a
    # pixel off (column 79), within d = 1 of the truth pixel. At 1/s it is half a *low-res* pixel off, s/2 full-res
    # pixels, and thinning the s-wide block back to one column adds up to half a pixel: at s = 2 the line lands in
    # column 78, 1.5 px from the edge. That is the loss refinement has to recover; d = 1 does not forgive it, d = 2
    # does.
    import cv2
    h, w = 96, 160
    img = np.zeros((h, w), np.uint8)
    img[:, 80:] = 200
    ys = np.arange(0.1, h, 0.2)
    xy = np.column_stack([np.full_like(ys, 80.0), ys]).astype(np.float32)
    n = len(xy)
    truth = Truth(w, h, xy, np.tile(np.float32([1, 0]), (n, 1)), np.full(n, 200, np.float32),
                  np.full(n, 200, np.float32), np.zeros(n, np.int16), np.zeros((0, 2), np.float32),
                  np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32),
                  np.zeros(0, np.float32), np.zeros(0, np.int16))

    def edges(s):
        small = score.downscale(img, s)
        return score.upsample_thin(cv2.Canny(cv2.GaussianBlur(small, (0, 0), 1.0), 40, 80) > 0, s)

    assert metrics.score_steps(edges(1), truth, d=1.0, min_contrast=8).f > 0.95
    assert metrics.score_steps(edges(2), truth, d=1.0, min_contrast=8).f < 0.05
    assert metrics.score_steps(edges(2), truth, d=2.0, min_contrast=8).f > 0.95
    assert np.nonzero(edges(2)[10:80].any(axis=0))[0].tolist() == [78]


def test_aggregate_and_best():
    base = {"input": "degraded", "arm": "A", "scale": 1, "sigma": 1.0, "d": 1.0}
    lines = {f"line_{k}_{w:g}": 0 for w in (0.5, 1, 1.5, 2, 3, 4) for k in ("det", "n")}
    rows = [
        {**base, "scene": "a", "low": 10, "matched": 5, "n_pred": 50, "n_truth": 10, **lines},
        {**base, "scene": "b", "low": 10, "matched": 5, "n_pred": 50, "n_truth": 10, **lines},
        {**base, "scene": "a", "low": 40, "matched": 8, "n_pred": 10, "n_truth": 10, **lines},
        {**base, "scene": "b", "low": 40, "matched": 6, "n_pred": 6, "n_truth": 10, **lines},
    ]
    agg = score.aggregate(rows)
    assert len(agg) == 2
    a40 = next(r for r in agg if r["low"] == 40)
    assert (a40["matched"], a40["n_pred"], a40["n_truth"], a40["scenes"]) == (14, 16, 20, 2)
    assert a40["f"] == pytest.approx(metrics.Counts(14, 16, 20).f)
    assert math.isnan(a40["cable_recall_1"])
    grid = score.Grid(sigmas=(1.0,), lows=(10, 40, 80))
    top = score.best(agg, grid)
    assert len(top) == 1 and top[0]["low"] == 40 and top[0]["grid_edge"] == ""
    top_edge = score.best(agg, score.Grid(sigmas=(1.0,), lows=(10, 40)))
    assert top_edge[0]["grid_edge"] == "low"


@needs_ee_vis
def test_score_scene_rows(tiny_set):
    grid = score.Grid(scales=(1, 2, 4), sigmas=(1.0,), lows=(20, 80), tolerances=(1.0, 2.0))
    rows = score.score_scene(tiny_set, "s0000000", ("degraded", "eeye"), grid, 8.0, 4.0)
    assert len(rows) == 2 * 3 * 1 * 2 * 2
    assert {r["arm"] for r in rows} == {"A", "C"}
    for r in rows:
        assert 0 <= r["matched"] <= min(r["n_pred"], r["n_truth"])
        # a looser tolerance never matches fewer
    by = {(r["input"], r["scale"], r["low"], r["d"]): r["matched"] for r in rows}
    for (inp, s, low, d), m in by.items():
        if d == 1.0:
            assert by[(inp, s, low, 2.0)] >= m


@needs_ee_vis
def test_cli_score_end_to_end(tiny_set, tmp_path):
    out = tmp_path / "run"
    assert cli.main(["score", "--set", str(tiny_set), "--out", str(out), "--scales", "1,2", "--sigmas", "1.0",
                     "--lows", "20,80", "--workers", "2"]) == 0
    assert (out / "DONE").exists()
    for f in ("per_image.csv", "settings.csv", "best.csv", "best.md", "run.log", "provenance.json"):
        assert (out / f).exists(), f
    with open(out / "per_image.csv") as f:
        assert len(list(csv.DictReader(f))) == 2 * 2 * 2 * 1 * 2 * 2  # scenes, inputs, scales, sigmas, lows, d
    with open(out / "best.csv") as f:
        assert len(list(csv.DictReader(f))) == 2 * 2 * 2  # inputs, scales, d
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["parameters"]["scenes"] == 2 and len(prov["inputs"]) == 1 + 2 * 2 + 1
    assert all(len(i["sha256"]) == 64 for i in prov["inputs"])


def test_cli_score_refuses_unfinished_set(tmp_path):
    (tmp_path / "set").mkdir()
    assert cli.main(["score", "--set", str(tmp_path / "set"), "--out", str(tmp_path / "o")]) == 2


def test_sigma_zero_is_no_smoothing_and_not_a_grid_edge(tiny_set):
    grid = score.Grid(scales=(1,), sigmas=(0.0, 1.0), lows=(20, 80), tolerances=(1.0,))
    rows = score.score_scene(tiny_set, "s0000000", ("degraded",), grid, 8.0, 4.0)
    assert {r["sigma"] for r in rows} == {0.0, 1.0}
    base = {"input": "degraded", "arm": "A", "scale": 1, "d": 1.0, "scene": "a", "n_truth": 10}
    agg = score.aggregate([{**base, "sigma": 0.0, "low": 40, "matched": 9, "n_pred": 10},
                           {**base, "sigma": 1.0, "low": 40, "matched": 5, "n_pred": 10}])
    assert score.best(agg, score.Grid(sigmas=(0.0, 1.0), lows=(20, 40, 80)))[0]["grid_edge"] == ""
    agg_half = score.aggregate([{**base, "sigma": 0.5, "low": 40, "matched": 9, "n_pred": 10},
                                {**base, "sigma": 1.0, "low": 40, "matched": 5, "n_pred": 10}])
    assert score.best(agg_half, score.Grid(sigmas=(0.5, 1.0), lows=(20, 40, 80)))[0]["grid_edge"] == "sigma"


@needs_ee_vis
def test_cli_score_refine_end_to_end(tiny_set, tmp_path):
    out = tmp_path / "e"
    assert cli.main(["score-refine", "--set", str(tiny_set), "--out", str(out), "--scales", "1,2", "--sigmas", "0",
                     "--lows", "40,80", "--refine-on", "raw,input", "--workers", "2"]) == 0
    assert (out / "DONE").exists()
    with open(out / "per_image.csv") as f:
        rows = list(csv.DictReader(f))
    # scenes, inputs, scales, sigmas, lows, measurements, refine targets, tolerances
    assert len(rows) == 2 * 2 * 2 * 1 * 2 * 2 * 2 * 2
    with open(out / "best.csv") as f:
        top = list(csv.DictReader(f))
    assert len(top) == 2 * 2 * 2 * 2 * 2  # inputs, refine targets, scales, measurements, tolerances
    for r in top:
        assert 0 <= float(r["f_lo"]) <= float(r["f"]) <= float(r["f_hi"]) <= 1


def test_bootstrap_interval_brackets_the_pooled_f():
    from image_enhance_vectors import score_refine
    rng = np.random.default_rng(0)
    truth = rng.integers(500, 2000, 50)
    matched = (truth * rng.uniform(0.6, 0.95, 50)).astype(int)
    pred = (matched / rng.uniform(0.7, 0.99, 50)).astype(int)
    counts = np.column_stack([matched, pred, truth])
    lo, hi = score_refine.bootstrap_f(counts)
    c = metrics.Counts(int(matched.sum()), int(pred.sum()), int(truth.sum()))
    assert lo < c.f < hi and hi - lo < 0.1
    same = np.tile([[80, 100, 100]], (20, 1))
    assert score_refine.bootstrap_f(same) == pytest.approx((c2 := metrics.Counts(80, 100, 100).f, c2))
