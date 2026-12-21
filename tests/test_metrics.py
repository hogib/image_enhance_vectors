import numpy as np
import pytest

from image_enhance_vectors import metrics
from image_enhance_vectors.metrics import Counts
from image_enhance_vectors.synth import Truth

W, H = 100, 100


def make_truth(step_x=50.3, step_contrast=100.0, low_contrast_x=None, cable_y=None, cable_width=1.0):
    """A vertical step edge at x = step_x from y = 10 to 90, optionally a faint one and a horizontal cable."""
    ys = np.arange(10.1, 90, 0.2)
    xy = [np.column_stack([np.full_like(ys, step_x), ys])]
    con = [np.full(len(ys), step_contrast)]
    if low_contrast_x is not None:
        xy.append(np.column_stack([np.full_like(ys, low_contrast_x), ys]))
        con.append(np.full(len(ys), 1.0))
    sxy = np.concatenate(xy).astype(np.float32)
    scon = np.concatenate(con).astype(np.float32)
    if cable_y is not None:
        xs = np.arange(10.1, 40, 0.2)
        lxy = np.column_stack([xs, np.full_like(xs, cable_y)]).astype(np.float32)
    else:
        lxy = np.zeros((0, 2), np.float32)
    m = len(lxy)
    return Truth(W, H, sxy, np.tile(np.float32([1, 0]), (len(sxy), 1)), scon, scon,
                 np.zeros(len(sxy), np.int16), lxy, np.tile(np.float32([0, 1]), (m, 1)),
                 np.full(m, cable_width, np.float32), np.full(m, 50, np.float32), np.full(m, 50, np.float32),
                 np.zeros(m, np.int16))


def column_mask(*cols, rows=slice(10, 90)):
    m = np.zeros((H, W), bool)
    for c in cols:
        m[rows, c] = True
    return m


def test_perfect_prediction():
    c = metrics.score_steps(column_mask(50), make_truth(), d=1, min_contrast=10)
    assert c.n_truth == 80 and c.precision == 1 and c.recall == 1


def test_tolerance():
    t = make_truth()
    assert metrics.score_steps(column_mask(51), t, d=1, min_contrast=10).f == 1
    assert metrics.score_steps(column_mask(51), t, d=0.5, min_contrast=10).f == 0


def test_one_to_one_matching_penalises_thick_edges():
    c = metrics.score_steps(column_mask(49, 50, 51), make_truth(), d=1, min_contrast=10)
    assert c.recall == 1 and c.precision == pytest.approx(1 / 3)


def test_false_positives_count():
    c = metrics.score_steps(column_mask(50, 20), make_truth(), d=1, min_contrast=10)
    assert c.recall == 1 and c.precision == pytest.approx(0.5)


def test_low_contrast_truth_is_dont_care():
    t = make_truth(low_contrast_x=30.5)
    hit = metrics.score_steps(column_mask(50, 30), t, d=1, min_contrast=10)
    miss = metrics.score_steps(column_mask(50), t, d=1, min_contrast=10)
    assert hit == miss == Counts(80, 80, 80)


def test_cable_is_dont_care_for_steps_and_scored_by_recall():
    t = make_truth(cable_y=70.5, cable_width=1.0)
    mask = column_mask(50)
    mask[70, 10:40] = True  # the cable, found
    assert metrics.score_steps(mask, t, d=1, min_contrast=10) == Counts(80, 80, 80)
    det = metrics.line_detections(mask, t, d=1)
    assert det.recall() == 1
    assert metrics.line_detections(column_mask(50), t, d=1).recall() == 0


def test_border_is_left_out():
    t = make_truth()
    mask = column_mask(50)
    mask[0:3, :] = True  # along the frame's top border
    assert metrics.score_steps(mask, t, d=1, min_contrast=10, border=4) == Counts(80, 80, 80)


def test_localization():
    t = make_truth(step_x=50.3)
    ys = np.arange(20, 80, 0.5)
    on = np.column_stack([np.full_like(ys, 50.3), ys])
    np.testing.assert_allclose(metrics.localization(on, t, d=1), 0, atol=1e-5)
    off = on + [0.3, 0]
    np.testing.assert_allclose(metrics.localization(off, t, d=1), 0.3, atol=1e-5)
    far = on + [5, 0]
    assert len(metrics.localization(far, t, d=1)) == 0


def test_match_is_one_to_one():
    pred = np.array([[10.5, 10.5], [11.5, 10.5]])
    truth = np.array([[11.0, 10.5]])
    assert metrics.match(pred, truth, 1).sum() == 1
    assert metrics.match_counts(pred, truth, 1) == Counts(1, 2, 1)
    assert metrics.match(np.zeros((0, 2)), truth, 1).shape == (0,)


def test_counts_sum_and_f():
    c = Counts(5, 10, 5) + Counts(5, 10, 15)
    assert c == Counts(10, 20, 20)
    assert c.f == pytest.approx(0.5)
    assert Counts(0, 0, 0).f == 1.0  # nothing to find and nothing claimed


def test_points_to_pixels_keeps_max():
    px, v = metrics.points_to_pixels(np.array([[3.2, 4.7], [3.9, 4.1], [7.0, 1.0]]), np.array([1.0, 5.0, 2.0]), 10, 10)
    assert px.tolist() == [[7.5, 1.5], [3.5, 4.5]]
    assert v.tolist() == [2.0, 5.0]
