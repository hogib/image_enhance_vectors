import json
import os

import numpy as np
import pytest

from image_enhance_vectors import cli, correct, synth

needs_ee_vis = pytest.mark.skipif(not os.access(correct.DEFAULT_EE_VIS, os.X_OK),
                                  reason="native/build/ee_vis not built (make -C native)")


@needs_ee_vis
def test_correct_changes_the_frames():
    frames = [synth.generate(s, 322, 182).degraded for s in (0, 1)]
    out = correct.enhance(frames, still=True)
    assert len(out) == 2
    for a, b in zip(frames, out):
        assert b.shape == a.shape and b.dtype == np.uint8
        assert np.abs(a.astype(int) - b.astype(int)).mean() > 1
    # still mode: each frame alone gives what it gives in a batch
    assert np.array_equal(correct.enhance(frames[1:], still=True)[0], out[1])


@needs_ee_vis
def test_correct_odd_width():
    frame = synth.generate(0, 322, 182).degraded[:, :321]
    out = correct.enhance([frame], still=True)[0]
    assert out.shape == frame.shape


def test_cli_synth_writes_set_with_provenance(tmp_path):
    out = tmp_path / "set"
    assert cli.main(["synth", "--out", str(out), "--split", "dev", "--n", "2", "--width", "160",
                     "--height", "96"]) == 0
    assert (out / "DONE").exists() and not (tmp_path / "set.tmp").exists()
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["n_written"] == 2 and prov["parameters"]["seeds"] == [0, 1]
    assert prov["argv"][:2] == ["image-enhance-vectors", "synth"]
    for name in ("s0000000", "s0000001"):
        for suffix in (".png", "_clean.png", "_water.png", "_truth.npz", ".json"):
            assert (out / f"{name}{suffix}").exists()
    assert (out / "run.log").read_text().count("scene ") == 2


def test_cli_synth_test_split_and_offset(tmp_path):
    out = tmp_path / "t"
    assert cli.main(["synth", "--out", str(out), "--split", "test", "--n", "1", "--offset", "5",
                     "--width", "160", "--height", "96"]) == 0
    assert (out / "s1000005.png").exists()


def test_cli_synth_nothing_produced_is_an_error(tmp_path):
    out = tmp_path / "empty"
    assert cli.main(["synth", "--out", str(out), "--split", "dev", "--n", "0"]) == 1
    assert not (out / "DONE").exists()


def test_cli_synth_refuses_nonempty_out(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f").write_text("")
    assert cli.main(["synth", "--out", str(tmp_path / "x"), "--split", "dev", "--n", "1"]) == 2


def test_cli_synth_rejects_odd_size(tmp_path):
    assert cli.main(["synth", "--out", str(tmp_path / "o"), "--split", "dev", "--n", "1", "--width", "161"]) == 2
