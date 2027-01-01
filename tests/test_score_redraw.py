import csv
import json
import os

import cv2
import numpy as np
import pytest

from image_enhance_vectors import cli, correct, score_redraw

needs_ee_vis = pytest.mark.skipif(not os.access(correct.DEFAULT_EE_VIS, os.X_OK),
                                  reason="native/build/ee_vis not built (make -C native)")


def test_edge_agreement_counts_invented_and_missed_edges():
    ref = np.full((80, 120), 60, np.uint8)
    ref[:, 60:] = 180
    ref = cv2.GaussianBlur(ref, (0, 0), 1.0)
    from image_enhance_vectors import detect
    ref_edges = detect.Canny(1, *score_redraw.EDGE_CANNY)(ref) > 0
    dist = cv2.distanceTransform((~ref_edges).astype(np.uint8), cv2.DIST_L2, 3)
    p, r, n = score_redraw.edge_agreement(ref, ref_edges, dist)
    assert p == 1.0 and r == 1.0 and n > 50
    extra = ref.copy()
    extra[:, 25:30] = 200                                    # a stripe that is not in the reference
    p, r, _ = score_redraw.edge_agreement(extra, ref_edges, dist)
    assert p < 0.5 and r > 0.95
    flat = np.full_like(ref, 100)
    p, r, n = score_redraw.edge_agreement(flat, ref_edges, dist)
    assert n == 0 and r == 0.0


@pytest.fixture(scope="module")
def seabed_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("sets") / "seabed"
    code = cli.main(["synth-video", "--out", str(out), "--split", "dev", "--n", "2", "--seconds", "0.5", "--fps", "20",
                     "--width", "160", "--height", "120", "--workers", "1", "--profile", "seabed"])
    assert code == 0
    return out


@needs_ee_vis
def test_score_redraw_end_to_end_and_resumes(seabed_set, tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["score-redraw", "--set", str(seabed_set), "--methods", "unsharp:2:1", "cannywarp:1:20:2:0.99",
            "--samples", "--out", str(out)]
    assert cli.main(argv) == 0
    with open(out / "pieces" / "c4000000.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 10
    eeye = [r for r in rows if r["method"] == "eeye"]
    warp = [r for r in rows if r["method"].startswith("cannywarp")]
    assert all(r["line_pred"] == "" for r in eeye)                       # nothing was warped
    assert any(r["line_pred"] not in ("", "0") for r in warp)
    assert all(0 <= float(r["edge_p"]) <= 1 for r in rows if r["edge_p"] not in ("", "nan"))
    assert sum(r["warp_err"] != "" for r in eeye) == 9
    with open(out / "summary.csv", newline="") as f:
        summary = {r["method"]: r for r in csv.DictReader(f)}
    assert float(summary["eeye"]["err_vs_eeye"]) == 1.0
    assert 0 < float(summary["cannywarp:1:20:2:0.99"]["line_precision"]) <= 1
    assert float(summary["unsharp:2:1"]["width_vs_eeye"]) < 1.0           # unsharp masking narrows the steps
    assert float(summary["eeye"]["ref_width"]) < float(summary["eeye"]["width"])   # the reference is sharper
    assert (out / "samples" / "c4000000_reference.png").exists()
    assert json.loads((out / "provenance.json").read_text())["n_rows"] == 60
    # an unfinished run is taken up again
    out2 = tmp_path / "out2"
    tmp2 = out2.with_name("out2.tmp")
    argv2 = argv[:-1] + [str(out2)]
    real, calls = score_redraw.run_clip, []

    def failing(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("killed")
        return real(*a, **k)

    score_redraw.run_clip = failing
    try:
        with pytest.raises(RuntimeError):
            cli.main(argv2)
    finally:
        score_redraw.run_clip = real
    assert (tmp2 / "pieces" / "c4000000.csv").exists() and not out2.exists()
    capsys.readouterr()
    assert cli.main(argv2) == 0 and "1 already there" in capsys.readouterr().out


def test_score_redraw_refuses_sets_that_are_not_seabed_dev(tmp_path, capsys):
    out = tmp_path / "clean"
    assert cli.main(["synth-video", "--out", str(out), "--split", "dev", "--n", "1", "--seconds", "0.2", "--fps", "20",
                     "--width", "160", "--height", "120", "--workers", "1"]) == 0
    assert cli.main(["score-redraw", "--set", str(out), "--methods", "unsharp:2:1", "--out", str(tmp_path / "o")]) == 2
    assert "not a development set of profile seabed" in capsys.readouterr().err
