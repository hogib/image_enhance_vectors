import numpy as np

from image_enhance_vectors import gate_real, intervals, score_redraw


def _rows(seed=0, clips=6, frames=8):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(clips):
        level = rng.uniform(2, 6)                               # clips differ more than frames within one
        for t in range(frames):
            width = level + rng.normal(0, 0.1)
            for method, gain in (("eeye", 1.0), ("a", 0.5), ("a-again", 0.5), ("b", 0.9)):
                rows.append({"clip": f"c{c}", "method": method, "frame": t, "err": 7.0, "edge_p": 0.7, "edge_r": 0.4,
                             "width": "" if (method == "b" and t == 0) else gain * width, "offset": 0.8,
                             "ref_width": 1.4, "warp_err": 0.003, "line_matched": 60 + c, "line_pred": 100,
                             "line_truth": 80, "line_inside": 5, "held_matched": "nan", "held_pred": 0,
                             "held_truth": 0, "held_inside": 0})
    return rows


def test_sums_give_the_summary_and_missing_values_are_left_out():
    rows = _rows()
    s = score_redraw.summarize(rows)
    by = {r["method"]: r for r in s}
    assert [r["method"] for r in s] == ["eeye", "a", "a-again", "b"] and by["a"]["frames"] == 48
    widths = lambda m: [float(r["width"]) for r in rows if r["method"] == m and r["width"] != ""]
    assert abs(by["b"]["width"] - np.mean(widths("b"))) < 1e-12 and len(widths("b")) == 42
    assert abs(by["a"]["width_vs_eeye"] - 0.5) < 1e-12
    assert abs(by["a"]["line_precision"] - np.mean([60 + c for c in range(6)]) / 100) < 1e-12
    assert by["a"]["held_precision"] != by["a"]["held_precision"]          # nothing held: not a number


def test_bootstrap_intervals_hold_the_value_are_paired_and_repeat():
    rows = _rows()
    table = intervals.bootstrap(rows, "clip", score_redraw.summary_of, skip_nan=True, versus="a", draws=300)
    at = {(r["method"], r["number"]): r for r in table}
    w = at[("a", "width")]
    assert w["lo"] < w["value"] < w["hi"] and w["hi"] - w["lo"] > 0.3 and w["units"] == 6
    same = at[("a-again", "width")]                              # the same numbers as the reference: no difference,
    assert same["diff"] == 0 and same["diff_lo"] == 0 and same["diff_hi"] == 0       # though each alone is uncertain
    b = at[("b", "width")]                                       # a paired difference is far tighter than the values
    assert b["diff_lo"] > 0 and b["diff_hi"] - b["diff_lo"] < w["hi"] - w["lo"]
    ratio = at[("a", "width_vs_eeye")]
    assert abs(ratio["lo"] - 0.5) < 1e-9 and abs(ratio["hi"] - 0.5) < 1e-9
    again = intervals.bootstrap(rows, "clip", score_redraw.summary_of, skip_nan=True, versus="a", draws=300)
    assert [(r["lo"], r["hi"]) for r in again if r["lo"] == r["lo"]] == [(r["lo"], r["hi"]) for r in table if r["lo"] == r["lo"]]
    text = intervals.markdown(table, score_redraw.INTERVAL_COLUMNS) + intervals.markdown_versus(table, score_redraw.INTERVAL_COLUMNS)
    assert "| a |" in text and "Difference from `a`" in text and " *" in text


def test_the_real_video_summary_goes_through_the_same_sums():
    rows = [{"piece": p, "method": m, "frame": t, "ms": 1.0, "sharp_mean": 2.0, "sharp_p99": 3.0, "changed": 0.1,
             "warp_err": 0.01, **{f"matches_{g}": 100 for g in gate_real.GAPS},
             **{f"inliers_{g}": 80 * (0.9 if m == "x" else 1.0) for g in gate_real.GAPS},
             "width_canny": 3.0 * (0.8 if m == "x" else 1.0), "over_canny": 0.0, "n_canny": 10}
            for p in ("p1", "p2", "p3") for m in ("eeye", "x") for t in range(4)]
    s = {r["method"]: r for r in gate_real.summarize(rows)}
    assert abs(s["x"]["width_canny_vs_eeye"] - 0.8) < 1e-12 and s["x"]["width_lines"] != s["x"]["width_lines"]
    table = intervals.bootstrap(rows, "piece", gate_real.summary_of, skip_nan=False, draws=100)
    r = next(r for r in table if r["method"] == "x" and r["number"] == f"inliers_{gate_real.GAPS[0]}_vs_eeye")
    assert abs(r["value"] - 0.9) < 1e-12 and abs(r["lo"] - 0.9) < 1e-9
