"""Command line.

  image-enhance-vectors synth ...   a synthetic scene set with its truth (synth.py)
  image-enhance-vectors score ...   arms A and C on a synthetic set (score.py)

Every command writes into OUT.tmp, with provenance.json and a run.log to tail -f, and renames it to OUT with a DONE
file at the end. It exits nonzero if it produced nothing.
"""
from __future__ import annotations

import argparse
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import correct, runinfo, score, synth
from .frames import sha256_file


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(v) for v in text.split(","))


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split(","))


def cmd_synth(args: argparse.Namespace, argv: list[str]) -> int:
    seeds_range = synth.DEV_SEEDS if args.split == "dev" else synth.TEST_SEEDS
    first = seeds_range.start + args.offset
    seeds = range(first, first + args.n)
    if args.n < 0 or seeds.stop > seeds_range.stop:
        print(f"seeds {seeds.start}..{seeds.stop - 1} leave the {args.split} range "
              f"{seeds_range.start}..{seeds_range.stop - 1}", file=sys.stderr)
        return 2
    if args.width % 2 or args.height % 2:
        print("width and height must be even (eeye's 4:2:2 format)", file=sys.stderr)
        return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2

    params = {"split": args.split, "seeds": [seeds.start, seeds.stop - 1] if args.n else [], "n": args.n,
              "width": args.width, "height": args.height, "sample_step_px": synth.SAMPLE_STEP,
              "contrast_probe_px": synth.CONTRAST_PROBE, "occlusion_margin_px": synth.OCCLUSION_MARGIN,
              "cable_widths_px": list(synth.CABLE_WIDTHS)}
    prov = runinfo.provenance(argv, params)  # synthetic: no input files
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    log(f"synth: {args.n} {args.split} scenes, seeds {params['seeds']}, {args.width}x{args.height}, into {tmp}")

    t0 = time.monotonic()
    written = 0
    for seed in seeds:
        ts = time.monotonic()
        scene = synth.generate(seed, args.width, args.height)
        synth.write_scene(scene, tmp, f"s{seed:07d}")
        written += 1
        dt, elapsed = time.monotonic() - ts, time.monotonic() - t0
        eta = elapsed / written * (args.n - written)
        log(f"scene {written}/{args.n} seed {seed}: {dt:.2f} s, {scene.record['n_step_samples']} step and "
            f"{scene.record['n_line_samples']} line samples; elapsed {runinfo.fmt_s(elapsed)}, "
            f"ETA {runinfo.fmt_s(eta)}")

    if written == 0:
        log("synth: nothing produced")
        return 1
    prov["n_written"] = written
    log(f"synth: {written} scenes in {runinfo.fmt_s(time.monotonic() - t0)}")
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def cmd_score(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        names = score.list_scenes(args.set)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    if args.limit:
        names = names[: args.limit]
    grid = score.Grid(scales=args.scales, sigmas=args.sigmas, lows=args.lows, tolerances=args.tolerances)
    for inp in args.inputs:
        if inp not in score.INPUTS:
            print(f"unknown input {inp!r}; have {', '.join(score.INPUTS)}", file=sys.stderr)
            return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2

    params = {"set": str(args.set), "scenes": len(names), "inputs": list(args.inputs), "scales": list(grid.scales),
              "sigmas": list(grid.sigmas), "lows": list(grid.lows), "high_over_low": 2,
              "tolerances_px": list(grid.tolerances), "min_contrast": args.min_contrast,
              "contrast": "water (degraded scene before noise)", "border_px": args.border, "workers": args.workers,
              "upsample": "nearest, then skimage skeletonize", "downscale": "cv2.INTER_AREA",
              "gray": "cv2 BGR2GRAY (BT.601)"}
    inputs = [{"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")}]
    for n in names:
        for suffix in (".png", "_truth.npz"):
            p = args.set / f"{n}{suffix}"
            inputs.append({"path": str(p), "sha256": sha256_file(p)})
    if "eeye" in args.inputs:
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
        build = correct.DEFAULT_EE_VIS.with_name("BUILD")
        params["ee_vis_build"] = build.read_text().strip() if build.exists() else None
    prov = runinfo.provenance(argv, params, inputs)
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    n_settings = len(args.inputs) * len(grid.scales) * len(grid.sigmas) * len(grid.lows)
    log(f"score: {len(names)} scenes from {args.set}, {n_settings} settings x {len(grid.tolerances)} tolerances "
        f"each, {args.workers} workers, into {tmp}")

    job = functools.partial(score.score_scene, args.set, inputs=tuple(args.inputs), grid=grid,
                            min_contrast=args.min_contrast, border=args.border)
    rows: list[dict] = []
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, n): n for n in names}
        for fut in as_completed(futures):
            rows.extend(fut.result())
            done += 1
            elapsed = time.monotonic() - t0
            log(f"scene {done}/{len(names)} {futures[fut]}; elapsed {runinfo.fmt_s(elapsed)}, "
                f"ETA {runinfo.fmt_s(elapsed / done * (len(names) - done))}")

    if not rows:
        log("score: nothing produced")
        return 1
    rows.sort(key=lambda r: (r["scene"], *(r[k] for k in score.KEY_FIELDS)))
    agg = score.aggregate(rows)
    top = score.best(agg, grid)
    score.write_csv(tmp / "per_image.csv", rows)
    score.write_csv(tmp / "settings.csv", agg)
    score.write_csv(tmp / "best.csv", top)
    (tmp / "best.md").write_text(score.best_markdown(top))
    log("best setting per arm, over the whole set:\n" + score.best_markdown(top))
    prov["n_rows"] = len(rows)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="image-enhance-vectors")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write synthetic scenes with exact edge truth")
    s.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    s.add_argument("--split", choices=("dev", "test"), required=True)
    s.add_argument("--n", type=int, required=True, help="number of scenes")
    s.add_argument("--offset", type=int, default=0, help="first seed, counted from the start of the split's range")
    s.add_argument("--width", type=int, default=1280)
    s.add_argument("--height", type=int, default=720)

    g = score.Grid()
    c = sub.add_parser("score", help="arms A and C (Canny, full res and 1/s upsampled) on a synthetic set")
    c.add_argument("--set", type=Path, required=True, help="a finished synthetic set (from synth)")
    c.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    c.add_argument("--inputs", type=lambda t: tuple(t.split(",")), default=score.INPUTS)
    c.add_argument("--scales", type=_ints, default=g.scales)
    c.add_argument("--sigmas", type=_floats, default=g.sigmas)
    c.add_argument("--lows", type=_floats, default=g.lows)
    c.add_argument("--tolerances", type=_floats, default=g.tolerances)
    c.add_argument("--min-contrast", type=float, default=8.0,
                   help="truth fainter than this (8-bit luma levels, degraded scene before noise) is don't-care")
    c.add_argument("--border", type=float, default=4.0)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--limit", type=int, default=0, help="score only the first N scenes (0: all)")

    args = ap.parse_args(argv)
    full_argv = ["image-enhance-vectors", *argv]
    if args.cmd == "synth":
        return cmd_synth(args, full_argv)
    if args.cmd == "score":
        return cmd_score(args, full_argv)
    return 2
