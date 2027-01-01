import csv
import json
import os

import cv2
import numpy as np
import pytest

from image_enhance_vectors import cli, correct, gate_real, redraw

needs_ee_vis = pytest.mark.skipif(not os.access(correct.DEFAULT_EE_VIS, os.X_OK),
                                  reason="native/build/ee_vis not built (make -C native)")


def _scene(w=160, h=120, seed=0):
    """A textured picture with a few blurred shapes, larger than the frame so it can be panned."""
    rng = np.random.default_rng(seed)
    big = np.full((h + 60, w + 60), 90, np.float32)
    for _ in range(25):
        c = (int(rng.integers(0, w + 60)), int(rng.integers(0, h + 60)))
        cv2.circle(big, c, int(rng.integers(5, 16)), float(rng.integers(40, 200)), -1)
    big = cv2.GaussianBlur(big, (0, 0), 1.5) + rng.normal(0, 2, big.shape).astype(np.float32)
    return np.clip(big, 0, 255).astype(np.uint8)


def _write_sequence(root, n=24, w=160, h=120):
    images = root / "seq" / "images"
    images.mkdir(parents=True)
    big = _scene(w, h)
    for i in range(n):
        frame = big[10 + i // 2:10 + i // 2 + h, 5 + i:5 + i + w]
        cv2.imwrite(str(images / f"frame{i:06d}.png"), frame)
    split = root / "split.json"
    split.write_text(json.dumps({"local_root": str(root), "sequences": {
        "01": {"split": "dev", "frames": n, "fps": 20, "images": "seq/images"},
        "02": {"split": "test", "frames": n, "fps": 20, "images": "seq/images"}}}))
    return split


def test_method_specs_are_parsed_and_bad_ones_refused():
    assert gate_real.Method.parse("unsharp:2:1.5").args == (2.0, 1.5)
    assert gate_real.Method.parse("lines:pidinet-tiny-l:2:2.5:0.99").args == ("pidinet-tiny-l", 2, 2.5, 0.99, "hysteresis")
    assert gate_real.Method.parse("lines:teed:1:2:0.5:dynamic").args == ("teed", 1, 2.0, 0.5, "dynamic")
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99").args == ("teed", 2, 5, 2.0, 0.99, "hysteresis", 1, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:single").args[5:] == ("single", 1, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:m2").args[5:] == ("hysteresis", 2, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:dynamic:m3").args[5:] == ("dynamic", 3, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:canvas").args[5:] == ("hysteresis", 1, False, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:m2:canvas").args[5:] == ("hysteresis", 2, False, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:direct").args[5:] == ("hysteresis", 1, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:5:2:0.99:dynamic:m3:direct").args[5:] == ("dynamic", 3, True, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5").args[5:] == ("hysteresis", 1, True, 5, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:single:m2:d7:canvas").args[5:] == ("single", 2, False, 7, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5:motion2").args[5:] == ("hysteresis", 1, True, 5, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:motion2:canvas").args[5:] == ("hysteresis", 1, False, 0, 2, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5:motion2:geo").args[5:] == ("hysteresis", 1, True, 5, 2, "geometry", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:geo:canvas").args[5:] == ("hysteresis", 1, False, 0, 2, "geometry", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5:motion1").args[5:] == ("hysteresis", 1, True, 5, 1, "map", False, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5:geo:luma").args[5:] == ("hysteresis", 1, True, 5, 2, "geometry", True, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:luma:direct").args[5:] == ("hysteresis", 1, True, 0, 2, "map", True, 5, 5)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:d5:corners5:doubles4:geo:luma").args[5:] == ("hysteresis", 1, True, 5, 2, "geometry", True, 5, 4)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:motion1:doubles3").args[5:] == ("hysteresis", 1, True, 0, 1, "map", False, 5, 3)
    assert gate_real.Method.parse("steady:teed:2:10:2:0.99:corners1:doubles1").args[12:] == (1, 1)
    for bad in ("unsharp:2", "warp:1:2", "lines:m:x:1:1", "eeye:1", "steady:m:2:0:2:1", "lines:m:1:2:1:direct",
                "steady:m:2:5:2:1:direct:m2", "steady:m:2:5:2:1:canvas:direct", "steady:m:2:5:2:1:d3:m2", "steady:m:2:5:2:1:motion0", "steady:m:2:5:2:1:motion2:d3", "steady:m:2:5:2:1:geo:motion2",
                "lines:m:1:2:1:geo", "steady:m:2:5:2:1:luma:canvas",
                "steady:m:2:5:2:1:luma:geo", "steady:m:2:5:2:1:doubles2:corners2",
                "steady:m:2:5:2:1:corners0"):
        with pytest.raises(ValueError):
            gate_real.Method.parse(bad)


def test_matching_finds_a_shifted_picture_and_not_an_unrelated_one():
    big = _scene(320, 240, seed=1)
    a = cv2.cvtColor(big[:240, :320], cv2.COLOR_GRAY2BGR)
    b = cv2.cvtColor(big[8:248, 12:332], cv2.COLOR_GRAY2BGR)
    other = cv2.cvtColor(_scene(320, 240, seed=7)[:240, :320], cv2.COLOR_GRAY2BGR)
    orb = cv2.ORB_create(nfeatures=500)
    fa, fb, fo = (gate_real.features(orb, x) for x in (a, b, other))
    matches, inliers = gate_real.match(fa, fb)
    assert inliers >= 30 and inliers <= matches
    assert gate_real.match(fa, fo)[1] < inliers / 3


def test_sharpness_rises_with_unsharp_masking():
    img = cv2.cvtColor(_scene()[:120, :160], cv2.COLOR_GRAY2BGR)
    from image_enhance_vectors import redraw
    assert gate_real.sharpness(redraw.unsharp(img, 2.0, 1.0))[0] > gate_real.sharpness(img)[0]


def _step_picture(blur, w=80, h=60):
    x = np.arange(w) + 0.5
    img = np.tile(np.where(x > 40, 180, 60).astype(np.float32), (h, 1))
    return cv2.GaussianBlur(img, (0, 0), blur)


def test_step_width_follows_the_blur_and_overshoot_sees_a_halo():
    xy = np.array([[40.0, y] for y in range(10, 50)], np.float32)
    soft, sharp = _step_picture(3.0), _step_picture(1.0)
    pts, normal = gate_real.reference_points(soft, xy)
    assert len(pts) == 40 and np.allclose(np.abs(normal[:, 0]), 1, atol=1e-3)
    h_soft, w_soft, o_soft = gate_real.step_stats(gate_real.profiles(soft, pts, normal))
    _, w_sharp, _ = gate_real.step_stats(gate_real.profiles(sharp, pts, normal))
    assert np.allclose(h_soft, 120, atol=8)
    # a Gaussian-blurred step's height over its steepest slope is sigma * sqrt(2 pi)
    assert abs(np.median(w_soft) - 3.0 * 2.5066) < 0.8 and abs(np.median(w_sharp) - 2.5066) < 0.6
    assert o_soft.max() < 2.0          # grey levels
    from image_enhance_vectors import redraw
    halo = redraw.unsharp(np.dstack([sharp] * 3).round().astype(np.uint8), 1.5, 1.5)[..., 0]
    assert gate_real.step_stats(gate_real.profiles(halo, pts, normal))[2].mean() > 12   # of a 120 step


def test_step_width_is_not_fooled_by_grain():
    rng = np.random.default_rng(0)
    xy = np.array([[40.0, y] for y in range(10, 50)], np.float32)
    soft = _step_picture(3.0)
    noisy = soft + rng.normal(0, 6, soft.shape).astype(np.float32)
    pts, normal = gate_real.reference_points(soft, xy)
    clean_w = np.median(gate_real.step_stats(gate_real.profiles(soft, pts, normal))[1])
    noisy_w = np.median(gate_real.step_stats(gate_real.profiles(noisy, pts, normal))[1])
    assert noisy_w > 0.75 * clean_w


def test_reference_points_are_thinned_to_the_limit():
    xy = np.stack([np.full(5000, 40.0), np.linspace(5, 55, 5000)], axis=1)
    assert len(gate_real.reference_points(_step_picture(2.0), xy)[0]) == gate_real.REF_MAX


def test_held_out_sequences_are_refused(tmp_path, capsys):
    split = _write_sequence(tmp_path)
    code = cli.main(["gate-real", "--pieces", f"{split}:02:0", "--frames", "24", "--methods", "unsharp:2:1",
                     "--out", str(tmp_path / "out")])
    assert code == 2 and "not a development sequence" in capsys.readouterr().err
    assert not (tmp_path / "out.tmp").exists()


@needs_ee_vis
def test_gate_real_writes_rows_and_ratios(tmp_path):
    split = _write_sequence(tmp_path)
    out = tmp_path / "out"
    code = cli.main(["gate-real", "--pieces", f"{split}:01:0", "--frames", "24", "--samples", "--methods",
                     "unsharp:2:1.5", "cannywarp:1:20:1.5:0.99", "--out", str(out)])
    assert code == 0 and (out / "DONE").exists()
    with open(out / "pieces" / "split_01_0_24.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 24 and {r["method"] for r in rows} == {"eeye", "unsharp:2:1.5", "cannywarp:1:20:1.5:0.99"}
    eeye = [r for r in rows if r["method"] == "eeye"]
    assert all(float(r["changed"]) == 0 for r in eeye)
    assert sum(r["warp_err"] != "" for r in eeye) == 23             # every pair of consecutive frames
    assert eeye[0]["inliers_1"] != "" and eeye[0]["inliers_20"] != "" and eeye[1]["inliers_1"] == ""
    assert any(r["edge_px"] not in ("", "0") for r in rows if r["method"].startswith("cannywarp"))
    with open(out / "summary.csv", newline="") as f:
        summary = {r["method"]: r for r in csv.DictReader(f)}
    assert float(summary["eeye"]["sharp_mean_vs_eeye"]) == 1.0
    assert float(summary["eeye"]["width_canny_vs_eeye"]) == 1.0 and eeye[0]["width_lines"] == ""
    assert int(eeye[0]["n_canny"]) > 0 and float(summary["unsharp:2:1.5"]["over_canny"]) > float(summary["eeye"]["over_canny"])
    assert float(summary["unsharp:2:1.5"]["sharp_mean_vs_eeye"]) > 1.1
    assert float(summary["cannywarp:1:20:1.5:0.99"]["changed"]) > 0
    assert len(list((out / "samples").glob("*.png"))) == 3
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["parameters"]["methods"][0] == "eeye" and prov["n_rows"] == 72


@needs_ee_vis
def test_an_interrupted_run_is_taken_up_again_and_keeps_finished_pieces(tmp_path, monkeypatch, capsys):
    split = _write_sequence(tmp_path, n=50)
    out = tmp_path / "out"
    argv = ["gate-real", "--pieces", f"{split}:01:0", f"{split}:01:24", "--frames", "24", "--methods",
            "unsharp:2:1.5", "--out", str(out)]
    real, calls = gate_real.run_piece, []

    def failing(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("killed")
        return real(*a, **k)

    monkeypatch.setattr(gate_real, "run_piece", failing)
    with pytest.raises(RuntimeError):
        cli.main(argv)
    first = out.with_name("out.tmp") / "pieces" / "split_01_0_24.csv"
    assert first.exists() and not out.exists()
    stamp = first.stat().st_mtime_ns
    monkeypatch.setattr(gate_real, "run_piece", real)
    capsys.readouterr()
    assert cli.main(argv) == 0
    assert "already there, skipped" in capsys.readouterr().out
    assert (out / "pieces" / "split_01_0_24.csv").stat().st_mtime_ns == stamp
    assert (out / "pieces" / "split_01_24_24.csv").exists() and (out / "DONE").exists()
    # other arguments do not take an unfinished run up
    out2 = tmp_path / "out2"
    monkeypatch.setattr(gate_real, "run_piece", failing)
    calls.clear()
    calls.append(1)
    with pytest.raises(RuntimeError):
        cli.main(argv[:-1] + [str(out2)])
    assert cli.main(argv[:-3] + ["unsharp:2:0.5", "--out", str(out2)]) == 2


def test_a_delayed_detector_hands_its_lines_over_that_many_frames_late():
    class Column:                                         # an edge probability: one vertical ridge at x = 80
        def get(self, name, s, frame, t):
            p = np.zeros(frame.shape[:2], np.float32)
            p[:, 80] = 1.0
            return cv2.GaussianBlur(p, (0, 0), 1.0) / cv2.GaussianBlur(p, (0, 0), 1.0).max()

    g = np.full((120, 160), 60, np.uint8)
    g[:, 80:] = 160
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    frame = cv2.cvtColor(np.clip(g + np.random.default_rng(0).integers(0, 6, g.shape), 0, 255).astype(np.uint8),
                         cv2.COLOR_GRAY2BGR)
    first = {}
    for spec in ("steady:toy:1:10:2:0.99", "steady:toy:1:10:2:0.99:d3"):
        run = gate_real.Runner(gate_real.Method.parse(spec), 160, 120, Column(), 0.5, redraw.LineParams())
        for t in range(6):
            run(frame)
            if run.steady.tracks and spec not in first:
                first[spec] = t
        assert abs(np.median(run.steady.tracks[0].xy[:, 0]) - 80.0) < 1.0
    assert first == {"steady:toy:1:10:2:0.99": 0, "steady:toy:1:10:2:0.99:d3": 3}
    run = gate_real.Runner(gate_real.Method.parse("steady:toy:1:10:2:0.99:luma"), 160, 120, Column(), 0.5,
                           redraw.LineParams())                 # the frame path on eeye's planes: the same line
    for t in range(8):
        out = run(frame)
    assert abs(np.median(run.steady.tracks[0].xy[:, 0]) - 80.0) < 1.0
    assert out.shape == frame.shape and np.abs(out.astype(int) - frame).max() > 3


def test_held_out_data_opens_only_when_asked_for_by_name_with_the_freeze_on_record(tmp_path, capsys, monkeypatch):
    import argparse
    split = _write_sequence(tmp_path)
    monkeypatch.setattr(cli, "FREEZE_RECORD", tmp_path / "no-such-FREEZE.md")
    code = cli.main(["gate-real", "--pieces", f"{split}:02:0", "--frames", "24", "--methods", "unsharp:2:1",
                     "--held-out", "--out", str(tmp_path / "out")])
    assert code == 2 and "not a development sequence" in capsys.readouterr().err
    record = tmp_path / "FREEZE.md"
    record.write_text("frozen\n")
    monkeypatch.setattr(cli, "FREEZE_RECORD", record)
    assert cli._held_out_open(argparse.Namespace(held_out=True))
    assert not cli._held_out_open(argparse.Namespace(held_out=False))
