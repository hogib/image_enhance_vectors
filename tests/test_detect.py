import csv

import cv2
import numpy as np
import pytest

from image_enhance_vectors import cli, detect, refine, track

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")


class Outline(torch.nn.Module):
    """A stand-in for a CNN edge detector: the size of the grey picture's Laplacian, squashed to 0..1."""

    def forward(self, bgr):
        g = bgr.mean(dim=1, keepdim=True)
        k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        return torch.tanh(torch.nn.functional.conv2d(g, k, padding=1).abs() / 40.0)


def export(folder, name, width, height):
    path = folder / f"{name}_{width}x{height}.onnx"
    torch.onnx.export(Outline(), (torch.zeros(1, 3, height, width),), str(path), input_names=["bgr"],
                      output_names=["edge"], opset_version=17, dynamo=False)
    return path


def square(w=160, h=96, colour=True):
    img = np.full((h, w, 3), 50, np.uint8)
    img[24:72, 40:120] = 170
    return img if colour else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def test_canny_detector_is_the_detector_of_the_earlier_milestones():
    gray = cv2.GaussianBlur(square(colour=False), (0, 0), 1.0)
    small = cv2.GaussianBlur(cv2.resize(gray, (80, 48), interpolation=cv2.INTER_AREA), (0, 0), 0.5)
    want = cv2.Canny(small, 40, 80) > 0
    assert want.any()
    assert np.array_equal(detect.Canny(2, 0.5, 40)(gray), want)
    # a colour picture is read as its grey version
    assert np.array_equal(detect.Canny(2, 0.5, 40)(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)), want)


def test_onnx_detector_scales_pads_and_cuts_back(tmp_path):
    exact = detect.Onnx(export(tmp_path, "outline", 80, 48), 2, 0.5)
    assert (exact.name, exact.scale, exact.width, exact.height) == ("outline", 2, 80, 48)
    p = exact.probability(square())
    assert p.shape == (48, 80) and p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1
    mask = exact(square())
    # the square's outline at 1/2, nothing in its middle or far outside
    assert mask[12, 30] and mask[24, 20] and not mask[24, 40] and not mask[4, 4]
    # a grey picture gives the same as its colour version
    assert np.array_equal(exact(square(colour=False)), mask)
    # a network that needs a slightly larger input: found by name, padded, and its output cut back
    export(tmp_path, "padded", 80, 56)
    path = detect.model_path("padded", 160, 100, 2, tmp_path)
    assert path.name == "padded_80x56.onnx"
    padded = detect.Onnx(path, 2, 0.5)
    tall = np.full((100, 160, 3), 50, np.uint8)
    tall[24:72, 40:120] = 170
    out = padded(tall)
    assert out.shape == (50, 80) and np.array_equal(out[:46], mask[:46])
    assert not out[-1, 1:-1].any()   # the repeated last row makes no edge (the stand-in marks the picture's sides)
    with pytest.raises(FileNotFoundError):
        detect.model_path("outline", 160, 96, 4, tmp_path)
    with pytest.raises(ValueError):
        exact(np.zeros((200, 160, 3), np.uint8))


def test_tracker_takes_a_detector(tmp_path):
    det = detect.Onnx(export(tmp_path, "outline", 80, 48), 2, 0.5)
    rng = np.random.default_rng(0)
    tr = track.Tracker(2, 0.0, 0.5, "ridge", track.TrackParams(keyframe=3), detector=det)
    for t in range(5):
        img = np.full((96, 160), 50.0)
        img[24:72, 40 + t:120 + t] = 170.0
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 1.5, img.shape), 0, 255)
        bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        pts = np.concatenate(tr.step(refine.linear_luma(bgr), bgr))
    # the square's left side, 4 px to the right of where it started, to a fraction of a pixel
    left = pts[(np.abs(pts[:, 0] - 44) < 3) & (pts[:, 1] > 32) & (pts[:, 1] < 64)]
    assert len(left) > 8 and np.abs(left[:, 0] - 44.0).max() < 0.5
    with pytest.raises(ValueError):
        track.Tracker(4, 0.0, 0.5, "ridge", detector=det)


def test_score_video_with_a_cnn_detector(tmp_path):
    data = tmp_path / "video"
    assert cli.main(["synth-video", "--out", str(data), "--split", "dev", "--n", "1", "--seconds", "0.2",
                     "--width", "160", "--height", "96", "--workers", "1"]) == 0
    models = tmp_path / "models"
    models.mkdir()
    export(models, "outline", 80, 48)
    best = tmp_path / "best.csv"
    with open(best, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "arm", "scale", "d", "sigma", "low"])
        w.writerow(["degraded", "A", 1, 2.0, 1.0, 28])
    out = tmp_path / "run"
    assert cli.main(["score-video", "--set", str(data), "--settings", str(best), "--out", str(out), "--workers", "1",
                     "--inputs", "degraded", "--cnn", "outline:0.5", "--cnn-scales", "2", "--models", str(models),
                     "--track", "3"]) == 0
    with open(out / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    rows = {(r["arm"], r["detector"], r["keyframe"], r["d"]) for r in summary}
    assert rows == {("A", "canny", "0", "2.0")} | {(arm, "outline", k, d) for arm, k in (("D", "0"), ("F", "0"), ("T", "3"))
                                                   for d in ("1.0", "2.0")}
    for r in summary:
        assert 0 <= float(r["f"]) <= 1 and float(r["ms"]) > 0
    assert "| degraded | T | 2 | ridge | 3 | fit | outline |" in (out / "summary.md").read_text()
    import json
    prov = json.loads((out / "provenance.json").read_text())
    assert any(i["path"].endswith("outline_80x48.onnx") for i in prov["inputs"])
    # a network that was not exported is refused before anything is written
    assert cli.main(["score-video", "--set", str(data), "--settings", str(best), "--out", str(tmp_path / "no"),
                     "--inputs", "degraded", "--cnn", "missing:0.5", "--cnn-scales", "2", "--models", str(models)]) == 2
    assert not (tmp_path / "no").exists()


def band_map(lines, width, w=120, h=80):
    """A probability map: Gaussian bands of the given width (sigma) around the lines a x + b y = c."""
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    p = np.zeros((h, w))
    for a, b, c in lines:
        n = np.hypot(a, b)
        p = np.maximum(p, np.exp(-0.5 * (((a * xs + b * ys - c) / n) / width) ** 2))
    return p.astype(np.float32)


def test_ridge_keeps_the_crest_of_a_wide_band():
    line = (2.0, 1.0, 150.3)            # a slanted line
    p = band_map([line], 3.0)           # a band about 12 px wide above 0.15
    assert (p > 0.5).sum() > 5 * 80
    r = detect.ridge(p, 0.5)
    ij = np.argwhere(r)
    ok = (ij[:, 0] > 4) & (ij[:, 0] < 75) & (ij[:, 1] > 4) & (ij[:, 1] < 115)
    dist = np.abs(2.0 * (ij[:, 1] + 0.5) + 1.0 * (ij[:, 0] + 0.5) - 150.3) / np.hypot(2.0, 1.0)
    # on the line to within a pixel, at most two pixels wide, and all along it
    assert dist[ok].max() < 1.0
    assert r[10:70].sum(axis=1).max() <= 2 and r[10:70].any(axis=1).all()
    # below the threshold nothing is kept
    assert not detect.ridge(0.4 * p, 0.5).any()


def test_ridge_keeps_two_close_bands_apart_where_a_threshold_merges_them():
    p = band_map([(1.0, 0.0, 50.0), (1.0, 0.0, 58.0)], 3.0)     # two vertical bands 8 px apart
    row = p[40] > 0.5
    assert row[50:58].all()                                     # one blob under a threshold
    r = detect.ridge(p, 0.5)[40]
    cols = np.flatnonzero(r)
    assert len(cols) and set(np.round((cols + 0.5 - 50.0) / 8.0).astype(int)) == {0, 1}
    assert np.abs(((cols + 0.5 - 50.0 + 4.0) % 8.0) - 4.0).max() <= 1.5


def test_score_video_names_the_suppressed_detector(tmp_path):
    data = tmp_path / "video"
    assert cli.main(["synth-video", "--out", str(data), "--split", "dev", "--n", "1", "--seconds", "0.1",
                     "--width", "160", "--height", "96", "--workers", "1"]) == 0
    models = tmp_path / "models"
    models.mkdir()
    export(models, "outline", 80, 48)
    best = tmp_path / "best.csv"
    with open(best, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "arm", "scale", "d", "sigma", "low"])
        w.writerow(["degraded", "A", 1, 2.0, 1.0, 28])
    out = tmp_path / "run"
    assert cli.main(["score-video", "--set", str(data), "--settings", str(best), "--out", str(out), "--workers", "1",
                     "--inputs", "degraded", "--cnn", "outline:0.3", "outline:0.6", "--cnn-scales", "2", "--cnn-nms",
                     "--models", str(models)]) == 0
    with open(out / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    # one row per threshold, under the suppressed detector's name
    assert {(r["arm"], r["detector"], r["low"]) for r in summary if r["arm"] != "A"} == {
        (arm, "outline+nms", low) for arm in ("D", "F") for low in ("0.3", "0.6")}
