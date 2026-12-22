import csv

import numpy as np

from image_enhance_vectors import cli, refine, timing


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
