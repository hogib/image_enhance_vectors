"""Command line.

  image-enhance-vectors synth ...         a synthetic scene set with its truth (synth.py)
  image-enhance-vectors score ...         arms A and C on a synthetic set (score.py)
  image-enhance-vectors synth-video ...   synthetic video clips with per-frame truth (synth_video.py)
  image-enhance-vectors score-video ...   arms at fixed settings on synthetic video (score_video.py)
  image-enhance-vectors score-refine ...  arm E on a synthetic set: vectorize and refine (score_refine.py)
  image-enhance-vectors time-stages ...   wall time of each stage of arm E, one setting per scale (timing.py)
  image-enhance-vectors time-track ...    wall time of each stage of the tracked arm over clips (timing.py)
  image-enhance-vectors gate-real ...     ways of sharpening compared on real dev video (gate_real.py)
  image-enhance-vectors score-redraw ...  the same ways against truth on synthetic seabed video (score_redraw.py)
  image-enhance-vectors time-redraw ...   wall time of each stage of the tracked redraw on video (time_redraw.py)

Every command writes into OUT.tmp, with provenance.json and a run.log to tail -f, and renames it to OUT with a DONE
file at the end. It exits nonzero if it produced nothing.
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from . import correct, detect, gate_real, intervals, redraw, refine, runinfo, score, score_redraw, score_refine, score_video, synth, synth_video, time_redraw, timing, track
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


def _clip_job(seed: int, out: str, n_frames: int, fps: float, width: int, height: int,
              profile: str = "clean") -> tuple[int, dict, float]:
    t0 = time.monotonic()
    clip = synth_video.generate_clip(seed, n_frames, fps, width, height, profile=profile)
    synth_video.write_clip(clip, Path(out) / f"c{seed:07d}")
    return seed, {k: clip.record[k] for k in ("n_step_samples_world", "n_line_samples_world", "snow", "camera")}, \
        time.monotonic() - t0


def cmd_synth_video(args: argparse.Namespace, argv: list[str]) -> int:
    if args.profile == "seabed":
        seeds_range = synth_video.SEABED_DEV_SEEDS if args.split == "dev" else synth_video.SEABED_TEST_SEEDS
    else:
        seeds_range = synth_video.VIDEO_DEV_SEEDS if args.split == "dev" else synth_video.VIDEO_TEST_SEEDS
    first = seeds_range.start + args.offset
    seeds = range(first, first + args.n)
    if args.n < 0 or seeds.stop > seeds_range.stop:
        print(f"seeds {seeds.start}..{seeds.stop - 1} leave the {args.split} video range", file=sys.stderr)
        return 2
    if args.width % 4 or args.height % 4:
        print("width and height must be multiples of 4 (eeye's 4:2:2 format, and the 1/4 arms)", file=sys.stderr)
        return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    n_frames = round(args.seconds * args.fps)
    params = {"split": args.split, "seeds": [seeds.start, seeds.stop - 1] if args.n else [], "n": args.n,
              "seconds": args.seconds, "fps": args.fps, "n_frames": n_frames, "width": args.width,
              "height": args.height, "world_scale": synth_video.WORLD_SCALE,
              "exposure_tau_s": synth_video.EXPOSURE_TAU_S, "snow_radius_sigmas": synth_video.SNOW_RADIUS_SIGMAS,
              "sample_step_px": synth.SAMPLE_STEP, "contrast_probe_px": synth.CONTRAST_PROBE,
              "occlusion_margin_px": synth.OCCLUSION_MARGIN, "cable_widths_px": list(synth.CABLE_WIDTHS),
              "workers": args.workers, "profile": args.profile}
    prov = runinfo.provenance(argv, params)  # synthetic: no input files
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    log(f"synth-video: {args.n} {args.split} {args.profile} clips of {n_frames} frames ({args.seconds} s at {args.fps} fps), "
        f"{args.width}x{args.height}, seeds {params['seeds']}, {args.workers} workers, into {tmp}")
    t0 = time.monotonic()
    written = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_clip_job, s, str(tmp), n_frames, args.fps, args.width, args.height, args.profile)
                   for s in seeds]
        for fut in as_completed(futures):
            seed, rec, dt = fut.result()
            written += 1
            elapsed = time.monotonic() - t0
            log(f"clip {written}/{args.n} seed {seed}: {dt:.0f} s ({dt / n_frames * 1000:.0f} ms/frame), "
                f"{rec['n_step_samples_world']} world step samples, {rec['snow']['n']} snow, fast pan "
                f"{'yes' if rec['camera']['fast_pan'] else 'no'}; elapsed {runinfo.fmt_s(elapsed)}, "
                f"ETA {runinfo.fmt_s(elapsed / written * (args.n - written))}")
    if written == 0:
        log("synth-video: nothing produced")
        return 1
    prov["n_written"] = written
    log(f"synth-video: {written} clips in {runinfo.fmt_s(time.monotonic() - t0)}")
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def cmd_score_video(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        names = score_video.list_clips(args.set)
        settings = score_video.load_settings(args.settings, args.measurements)
        settings = [s for s in settings if s["scale"] in args.scales and s["input"] in args.inputs
                    and s["arm"] in args.arms]
        settings = score_video.with_tracked(settings, args.track, args.track_motion)
        cnn = [(name, float(thr)) for name, thr in (c.rsplit(":", 1) for c in args.cnn)]
        used_names = sorted({name for name, _ in cnn})
        if args.cnn_nms:
            cnn = [(name + "+nms", thr) for name, thr in cnn]
        settings = score_video.with_cnn(settings, cnn, args.cnn_scales, args.inputs, args.track, args.track_motion)
        if not settings or any(m not in ("fit", "true") for m in args.track_motion):
            raise ValueError("no settings left after --scales, --inputs and --arms, or an unknown --track-motion")
        truth0 = synth_video.VideoTruth.load(args.set / names[0] / "truth.npz")
        used = sorted({detect.model_path(name, truth0.width, truth0.height, s, args.models)
                       for name in used_names for s in args.cnn_scales})
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    if args.limit:
        names = names[: args.limit]
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    params = {"set": str(args.set), "clips": names, "settings_from": [str(p) for p in args.settings],
              "settings": settings, "arm_e": "per frame, no memory; refined on raw linear luma, radius scale + 1",
              "arm_t": "arm E's settings, vectors carried between frames (track.Tracker)",
              "track_params": {**track.TrackParams().__dict__, "keyframe": list(args.track)},
              "refine_params": {**refine.Params().__dict__, "radius": "scale + 1"},
              "min_contrast": args.min_contrast, "border_px": args.border, "workers": args.workers,
              "flicker_tolerance_px": score_video.FLICKER_TOL, "eeye": "video mode (ee_vis without --still)",
              "object_interiors": "unmatched output inside objects counted as false" if args.count_interiors
              else "unmatched output inside objects (surface texture) not counted as false; reported as inside"}
    inputs = [{"path": str(p), "sha256": sha256_file(p)} for p in args.settings]
    inputs += [{"path": str(p), "sha256": sha256_file(p)} for p in used]
    inputs.append({"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")})
    for n in names:
        p = args.set / n / "truth.npz"
        inputs.append({"path": str(p), "sha256": sha256_file(p)})
    if any(s["input"] == "eeye" for s in settings):
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    log(f"score-video: {len(names)} clips from {args.set}, {len(settings)} settings from {', '.join(map(str, args.settings))}, "
        f"{args.workers} workers, into {tmp}")
    job = functools.partial(score_video.score_clip, args.set, settings=settings, min_contrast=args.min_contrast,
                            border=args.border, interiors=not args.count_interiors, models=args.models)
    rows: list[dict] = []
    t0 = time.monotonic()
    done = 0
    # Workers are started afresh, not forked: a forked copy of a process that has ONNX Runtime's (or PyTorch's)
    # threads can hang on its first inference.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(job, n): n for n in names}
        for fut in as_completed(futures):
            rows.extend(fut.result())
            done += 1
            elapsed = time.monotonic() - t0
            log(f"clip {done}/{len(names)} {futures[fut]}; elapsed {runinfo.fmt_s(elapsed)}, "
                f"ETA {runinfo.fmt_s(elapsed / done * (len(names) - done))}")
    if not rows:
        log("score-video: nothing produced")
        return 1
    rows.sort(key=lambda r: (r["clip"], r["frame"], *(r[k] for k in score_video.GROUP_FIELDS)))
    agg = score_video.aggregate(rows)
    score.write_csv(tmp / "per_frame.csv", rows)
    score.write_csv(tmp / "summary.csv", agg)
    (tmp / "summary.md").write_text(score_video.summary_markdown(agg))
    log("per arm, over all frames of all clips:\n" + score_video.summary_markdown(agg))
    prov["n_rows"] = len(rows)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def _cpu_model() -> str | None:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def cmd_time_track(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        names = score_video.list_clips(args.set)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    names = names[: args.clips] if args.clips else names
    if args.input not in score.INPUTS or args.measurement not in ("model", "peak", "ridge"):
        print("unknown input or measurement", file=sys.stderr)
        return 2
    with open(args.settings, newline="") as f:
        setting = {int(r["scale"]): (float(r["sigma"]), float(r["low"])) for r in csv.DictReader(f)
                   if r["input"] == args.input and r["refine_on"] == "raw" and r["measurement"] == args.measurement
                   and float(r["d"]) == args.d}
    missing = [s for s in args.scales if s not in setting]
    if missing or not names or min(args.track) < 1:
        print(f"{args.settings} has no setting for scale(s) {missing} ({args.input}, {args.measurement}, "
              f"d = {args.d:g}), or no clips, or a keyframe interval below 1", file=sys.stderr)
        return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    params = {"set": str(args.set), "clips": names, "frames": args.frames, "input": args.input,
              "measurement": args.measurement, "d": args.d, "keyframes": list(args.track),
              "settings": {str(s): {"sigma": setting[s][0], "low": setting[s][1]} for s in args.scales},
              "motion": "fitted", "opencv_threads": 1, "cpu": _cpu_model(), "cpus": os.cpu_count(),
              "load_average_at_start": list(os.getloadavg()),
              "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "MKL_NUM_THREADS")},
              "track_params": {**track.TrackParams().__dict__, "keyframe": list(args.track)},
              "refine_params": {**refine.Params().__dict__, "radius": "scale + 1"}}
    inputs = [{"path": str(args.settings), "sha256": sha256_file(args.settings)},
              {"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")}]
    inputs += [{"path": str(args.set / n / "truth.npz"), "sha256": sha256_file(args.set / n / "truth.npz")}
               for n in names]
    if args.input == "eeye":
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    jobs = [(n, s, k) for n in names for s in args.scales for k in args.track]
    log(f"time-track: {len(names)} clips from {args.set}, {args.frames or 'all'} frames each, scales "
        f"{list(args.scales)}, detector every {list(args.track)} frames, one thread, into {tmp}")
    rows: list[dict] = []
    t0 = time.monotonic()
    loaded: tuple = (None, None, None)
    for i, (n, s, k) in enumerate(jobs, 1):
        if loaded[0] != n:
            raw = synth_video.read_frames(args.set / n)
            raw = raw[: args.frames] if args.frames else raw
            fps = synth_video.VideoTruth.load(args.set / n / "truth.npz").fps
            loaded = (n, raw, correct.enhance(raw, still=False, fps=fps) if args.input == "eeye" else raw)
        sigma, low = setting[s]
        for r in timing.time_clip(loaded[1], loaded[2], s, sigma, low, args.measurement, k):
            rows += [{"clip": n, "frame": r["frame"], "scale": s, "keyframe": k, "sigma": sigma, "low": low,
                      "detector": int(r["detector"]), "reset": int(r["reset"]), "points": r["points"],
                      "stage": stage, "ms": 1e3 * sec} for stage, sec in r["seconds"].items()]
        elapsed = time.monotonic() - t0
        log(f"job {i}/{len(jobs)}: clip {n}, scale {s}, detector every {k}; elapsed {runinfo.fmt_s(elapsed)}, "
            f"ETA {runinfo.fmt_s(elapsed / i * (len(jobs) - i))}")
    summary = timing.summarize_track(rows)
    if not summary:
        log("time-track: nothing produced")
        return 1
    score.write_csv(tmp / "per_frame.csv", rows)
    score.write_csv(tmp / "timing.csv", summary)
    (tmp / "timing.md").write_text(timing.markdown_track(summary))
    log("per stage:\n" + timing.markdown_track(summary))
    prov["parameters"]["load_average_at_end"] = list(os.getloadavg())
    prov["n_rows"] = len(rows)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


FREEZE_RECORD = Path(__file__).resolve().parents[2] / "docs" / "FREEZE.md"


def _held_out_open(args: argparse.Namespace) -> bool:
    """Held-out data may be read only when the run asks for it by name and the freeze is on record."""
    return bool(getattr(args, "held_out", False)) and FREEZE_RECORD.exists()


def _real_piece(text: str) -> tuple[Path, str, int]:
    split, seq, start = text.rsplit(":", 2)
    return Path(split), seq, int(start)


def _gate_piece(pc: dict, tmp: Path, methods: list, models: Path, ema: float, lp, samples: bool,
                ref_model: str | None) -> tuple[str, int, str]:
    """One stretch, start to finish, its rows written to its own file (a .part file until complete)."""
    raw = gate_real.read_frames(Path(pc["images"]), pc["start"], pc["frames"])
    digest = hashlib.sha256()
    for fr in raw:
        digest.update(fr.tobytes())
    rows = gate_real.run_piece(raw, pc["fps"], methods, models, ema, lp, tmp / "samples" if samples else None,
                               pc["name"], ref_model)
    rows = [{"piece": pc["name"], **r} for r in rows]
    target = tmp / "pieces" / f"{pc['name']}.csv"
    part = target.with_suffix(".csv.part")
    score.write_csv(part, rows)
    part.rename(target)
    return pc["name"], len(rows), digest.hexdigest()


def cmd_gate_real(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        methods = [gate_real.Method.parse(m) for m in args.methods]
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if "eeye" not in args.methods:
        methods.insert(0, gate_real.Method.parse("eeye"))
    pieces, inputs = [], []
    try:
        roots = dict(r.split("=", 1) for r in args.roots)
    except ValueError:
        print("--roots takes SPLITNAME=FOLDER", file=sys.stderr)
        return 2
    for split, seq, start in args.pieces:
        rec = json.loads(split.read_text())
        info = rec["sequences"].get(seq)
        if info is None or (info["split"] != "dev" and not _held_out_open(args)):
            print(f"{split}: sequence {seq} is not a development sequence; held-out data is not opened before the "
                  "freeze (after it: --held-out, with docs/FREEZE.md in place)", file=sys.stderr)
            return 2
        if start < 0 or args.frames < max(gate_real.GAPS) + 2 or start + args.frames > info["frames"]:
            print(f"{split}:{seq}: frames {start} to {start + args.frames} do not fit ({info['frames']} frames, at "
                  f"least {max(gate_real.GAPS) + 2} needed)", file=sys.stderr)
            return 2
        root = roots.get(split.stem, rec["local_root"])
        images = Path(root).expanduser() / info["images"]
        pieces.append({"name": f"{split.stem}_{seq}_{start}_{args.frames}", "split": str(split), "sequence": seq,
                       "start": start, "frames": args.frames, "fps": info["fps"], "images": str(images)})
        inputs.append({"path": str(split), "sha256": sha256_file(split)})
    lp = redraw.LineParams()
    params = {"pieces": pieces, "methods": [m.spec for m in methods], "ema": args.ema, "samples": args.samples,
              "line_params": lp.__dict__, "gaps": list(gate_real.GAPS), "match_every": gate_real.MATCH_EVERY,
              "orb_features": gate_real.ORB_FEATURES, "ratio": gate_real.RATIO, "ransac_px": gate_real.RANSAC_PX,
              "models": str(args.models), "opencv_threads": 1, "ref_model": args.ref_model,
              "ref_canny": list(gate_real.REF_CANNY), "ref_max": gate_real.REF_MAX,
              "ref_min_height": gate_real.REF_MIN_HEIGHT}
    try:
        tmp, resumed = runinfo.start_or_resume(args.out, params)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    nets = {(m.args[0], m.args[1]) for m in methods if m.kind in ("lines", "steady")}
    if args.ref_model:
        nets.add((args.ref_model, 1))
    for name, scale in sorted(nets):
        for pc in pieces:
            first = cv2.imread(str(Path(pc["images"]) / f"frame{pc['start']:06d}.png"))
            if first is None:
                print(f"cannot read the first frame of {pc['name']}", file=sys.stderr)
                return 2
            try:
                path = detect.model_path(name, first.shape[1], first.shape[0], scale, args.models)
            except FileNotFoundError as e:
                print(e, file=sys.stderr)
                return 2
            inputs.append({"path": str(path), "sha256": sha256_file(path)})
    inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    if resumed:
        prov["resumed_from"] = json.loads((tmp / "provenance.json").read_text()).get("started")
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    (tmp / "pieces").mkdir(exist_ok=True)
    if args.samples:
        (tmp / "samples").mkdir(exist_ok=True)
    log(f"gate-real: {len(pieces)} pieces of {args.frames} frames, {len(methods)} methods, into {tmp}"
        + (" (taken up again: finished pieces are kept)" if resumed else ""))
    t0 = time.monotonic()
    done = 0
    hashes = {}
    todo = []
    for i, pc in enumerate(pieces, 1):
        if (tmp / "pieces" / f"{pc['name']}.csv").exists():
            log(f"piece {i}/{len(pieces)} {pc['name']}: already there, skipped")
        else:
            todo.append(pc)
    job = functools.partial(_gate_piece, tmp=tmp, methods=methods, models=args.models, ema=args.ema, lp=lp,
                            samples=args.samples, ref_model=args.ref_model)

    def record(name: str, n_rows: int, digest: str) -> None:
        nonlocal done
        done += 1
        hashes[name] = digest
        elapsed = time.monotonic() - t0
        log(f"piece {name}: {n_rows} rows ({done}/{len(todo)} of this run); elapsed {runinfo.fmt_s(elapsed)}, "
            f"ETA {runinfo.fmt_s(elapsed / done * (len(todo) - done))}")

    if args.workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for fut in as_completed([ex.submit(job, pc) for pc in todo]):
                record(*fut.result())
    else:
        for pc in todo:
            record(*job(pc))
    rows = []
    for pc in pieces:
        with open(tmp / "pieces" / f"{pc['name']}.csv", newline="") as f:
            rows += list(csv.DictReader(f))
    summary = gate_real.summarize(rows)
    if not rows or not summary:
        log("gate-real: nothing produced")
        return 1
    score.write_csv(tmp / "summary.csv", summary)
    (tmp / "summary.md").write_text(gate_real.markdown(summary))
    log("ratios to eeye:\n" + gate_real.markdown(summary))
    table = intervals.bootstrap(rows, "piece", gate_real.summary_of, skip_nan=False, versus=args.versus)
    score.write_csv(tmp / "intervals.csv", table)
    with_intervals = (intervals.markdown(table, gate_real.INTERVAL_COLUMNS) + "\n"
                      + intervals.markdown_versus(table, gate_real.INTERVAL_COLUMNS))
    (tmp / "summary_intervals.md").write_text(with_intervals)
    log("with intervals:\n" + with_intervals)
    prov["n_rows"] = len(rows)
    prov["intervals"] = {"versus": args.versus, "unit": "piece", "draws": 2000, "seed": 0}
    prov["held_out"] = bool(args.held_out)
    prov["frames_sha256_this_run"] = hashes
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def _redraw_clip(name: str, set_dir: Path, tmp: Path, methods: list, models: Path, ema: float, lp, d: float,
                 min_contrast: float, border: float, frames: int, samples: bool) -> tuple[str, int]:
    rows = score_redraw.run_clip(set_dir / name, methods, models, ema, lp, d=d, min_contrast=min_contrast,
                                 border=border, frames=frames, samples=tmp / "samples" if samples else None)
    rows = [{"clip": name, **r} for r in rows]
    target = tmp / "pieces" / f"{name}.csv"
    part = target.with_suffix(".csv.part")
    score.write_csv(part, rows)
    part.rename(target)
    return name, len(rows)


def cmd_score_redraw(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        methods = [gate_real.Method.parse(m) for m in args.methods]
        names = score_video.list_clips(args.set)
        made = json.loads((args.set / "provenance.json").read_text())["parameters"]
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 2
    if made.get("profile") != "seabed" or (made.get("split") != "dev" and not _held_out_open(args)):
        print(f"{args.set} is not a development set of profile seabed (profile {made.get('profile')}, split "
              f"{made.get('split')}); held-out sets are not scored before the freeze (after it: --held-out, with "
              "docs/FREEZE.md in place)", file=sys.stderr)
        return 2
    if "eeye" not in args.methods:
        methods.insert(0, gate_real.Method.parse("eeye"))
    names = names[: args.clips] if args.clips else names
    lp = redraw.LineParams()
    params = {"set": str(args.set), "clips": names, "frames": args.frames, "methods": [m.spec for m in methods],
              "ema": args.ema, "samples": args.samples, "line_params": lp.__dict__, "d": args.d,
              "min_contrast": args.min_contrast, "border_px": args.border, "pull": score_redraw.PULL,
              "edge_canny": list(score_redraw.EDGE_CANNY), "edge_tol_px": score_redraw.EDGE_TOL,
              "points_max": score_redraw.POINTS_MAX, "models": str(args.models), "opencv_threads": 1}
    if not names:
        print(f"{args.set} has no clips", file=sys.stderr)
        return 2
    try:
        tmp, resumed = runinfo.start_or_resume(args.out, params)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    inputs = [{"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")},
              {"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)}]
    inputs += [{"path": str(args.set / n / "truth.npz"), "sha256": sha256_file(args.set / n / "truth.npz")}
               for n in names]
    for name, scale in sorted({(m.args[0], m.args[1]) for m in methods if m.kind in ("lines", "steady")}):
        try:
            path = detect.model_path(name, made["width"], made["height"], scale, args.models)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            return 2
        inputs.append({"path": str(path), "sha256": sha256_file(path)})
    prov = runinfo.provenance(argv, params, inputs)
    if resumed:
        prov["resumed_from"] = json.loads((tmp / "provenance.json").read_text()).get("started")
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    (tmp / "pieces").mkdir(exist_ok=True)
    if args.samples:
        (tmp / "samples").mkdir(exist_ok=True)
    todo = [n for n in names if not (tmp / "pieces" / f"{n}.csv").exists()]
    log(f"score-redraw: {len(names)} clips ({len(names) - len(todo)} already there), {len(methods)} methods, "
        f"{args.frames or 'all'} frames each, into {tmp}")
    job = functools.partial(_redraw_clip, set_dir=args.set, tmp=tmp, methods=methods, models=args.models,
                            ema=args.ema, lp=lp, d=args.d, min_contrast=args.min_contrast, border=args.border,
                            frames=args.frames, samples=args.samples)
    t0 = time.monotonic()
    done = 0

    def record(name: str, n_rows: int) -> None:
        nonlocal done
        done += 1
        elapsed = time.monotonic() - t0
        log(f"clip {name}: {n_rows} rows ({done}/{len(todo)} of this run); elapsed {runinfo.fmt_s(elapsed)}, "
            f"ETA {runinfo.fmt_s(elapsed / done * (len(todo) - done))}")

    if args.workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for fut in as_completed([ex.submit(job, n) for n in todo]):
                record(*fut.result())
    else:
        for n in todo:
            record(*job(n))
    rows = []
    for n in names:
        with open(tmp / "pieces" / f"{n}.csv", newline="") as f:
            rows += list(csv.DictReader(f))
    summary = score_redraw.summarize(rows)
    if not rows or not summary:
        log("score-redraw: nothing produced")
        return 1
    score.write_csv(tmp / "summary.csv", summary)
    (tmp / "summary.md").write_text(score_redraw.markdown(summary))
    log("summary:\n" + score_redraw.markdown(summary))
    table = intervals.bootstrap(rows, "clip", score_redraw.summary_of, skip_nan=True, versus=args.versus)
    score.write_csv(tmp / "intervals.csv", table)
    with_intervals = (intervals.markdown(table, score_redraw.INTERVAL_COLUMNS) + "\n"
                      + intervals.markdown_versus(table, score_redraw.INTERVAL_COLUMNS))
    (tmp / "summary_intervals.md").write_text(with_intervals)
    log("with intervals:\n" + with_intervals)
    prov["n_rows"] = len(rows)
    prov["intervals"] = {"versus": args.versus, "unit": "clip", "draws": 2000, "seed": 0}
    prov["held_out"] = bool(args.held_out)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def _scale_every(text: str) -> tuple[int, int]:
    s, k = (int(x) for x in text.split(":"))
    if s < 1 or k < 1:
        raise ValueError(text)
    return s, k


def cmd_time_redraw(args: argparse.Namespace, argv: list[str]) -> int:
    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    files = files[args.start: args.start + args.frames]
    if len(files) <= args.warmup + 1:
        print(f"{args.images}: {len(files)} frames from {args.start}, not more than the warm-up", file=sys.stderr)
        return 2
    frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
    if any(f is None for f in frames):
        print(f"{args.images}: a frame cannot be read", file=sys.stderr)
        return 2
    h, w = frames[0].shape[:2]
    try:
        models = {sc: detect.model_path(args.model, w, h, sc, args.models) for sc, _ in args.configs}
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    cv2.setNumThreads(args.threads)
    params = {"images": str(args.images), "first": files[0].name, "last": files[-1].name, "frames": len(files),
              "corrected": args.corrected, "fps": args.fps, "model": args.model,
              "configs": [list(c) for c in args.configs], "sigma": args.sigma, "strength": args.strength,
              "threads": args.threads, "warmup": args.warmup, "budget_ms": args.budget, "direct": not args.canvas,
              "live": args.live, "detector_threads": args.detector_threads, "motion_scale": args.motion_scale, "nearness": args.nearness,
              "pin": args.pin, "whole": args.whole, "luma": args.luma,
              "corners_every": args.corners_every, "doubles_every": args.doubles_every,
              "line_params": redraw.LineParams().__dict__, "cpu": _cpu_model(), "cpus": os.cpu_count(),
              "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "MKL_NUM_THREADS")}}
    try:
        tmp, resumed = runinfo.start_or_resume(args.out, params)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    inputs = [{"path": str(files[0]), "sha256": sha256_file(files[0])},
              {"path": str(files[-1]), "sha256": sha256_file(files[-1])}]
    inputs += [{"path": str(m), "sha256": sha256_file(m)} for m in sorted(set(models.values()))]
    if not args.corrected:
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    prov["load_average_at_start"] = list(os.getloadavg())
    if resumed:
        prov["resumed_from"] = json.loads((tmp / "provenance.json").read_text()).get("started")
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    (tmp / "pieces").mkdir(exist_ok=True)
    log(f"time-redraw: {len(files)} frames {w}x{h} from {args.images}, {args.threads} thread(s), configs "
        f"{[f'1/{sc} every {k}' for sc, k in args.configs]}, into {tmp}")
    tracker = {"corners_every": args.corners_every, "doubles_every": args.doubles_every}
    if (args.whole and (args.corrected or not args.live)) or (args.luma and not args.whole):
        print("--whole needs --live and raw frames (no --corrected); --luma needs --whole", file=sys.stderr)
        return 2
    if args.corrected:
        corrected = frames
    else:
        eeye_file = tmp / "eeye.json"
        if not eeye_file.exists():
            eeye = time_redraw.time_eeye(frames, args.fps, args.threads)
            eeye_file.write_text(json.dumps(eeye, indent=1) + "\n")
        log(f"eeye: {eeye_file.read_text().strip()}")
        corrected = correct.enhance(frames, still=False, fps=args.fps, threads=args.threads)
    t0 = time.monotonic()
    if args.live:
        rows = []
        for i, (sc, k) in enumerate(args.configs, 1):
            config = f"1/{sc}, started again after {k} frames or more"
            target = tmp / "pieces" / f"live_s{sc}_k{k}.csv"
            if not target.exists():
                piece = time_redraw.time_live(frames if args.whole else corrected, models[sc], sc, k, args.sigma, args.strength, fps=args.fps,
                                              threads=args.threads, detector_threads=args.detector_threads,
                                              motion_scale=args.motion_scale, nearness=args.nearness,
                                              pin=args.pin, whole=args.whole, luma=args.luma,
                                              tracker=tracker, warmup=args.warmup)
                part = target.with_suffix(".csv.part")
                score.write_csv(part, [{"config": config, **r} for r in piece])
                os.replace(part, target)
            with open(target, newline="") as f:
                rows += list(csv.DictReader(f))
            log(f"{config}: done ({i}/{len(args.configs)}; elapsed {runinfo.fmt_s(time.monotonic() - t0)})")
        summary = time_redraw.summarize_live(rows, args.fps, args.budget) if rows else []
        if not summary:
            log("time-redraw: nothing produced")
            return 1
        score.write_csv(tmp / "summary.csv", summary)
        text = time_redraw.markdown_live(summary, args.fps, args.budget)
        (tmp / "summary.md").write_text(text)
        log("summary:\n" + text)
        prov["n_rows"] = len(rows)
        runinfo.finish(tmp, args.out, prov, log)
        return 0
    for i, (sc, k) in enumerate(args.configs, 1):
        config = f"1/{sc} every {k}"
        target = tmp / "pieces" / f"s{sc}_k{k}.csv"
        if target.exists():
            log(f"{config}: already there")
            continue
        rows = time_redraw.time_clip(corrected, models[sc], sc, k, args.sigma, args.strength, threads=args.threads,
                                     warmup=args.warmup, direct=not args.canvas,
                                     motion_scale=args.motion_scale, nearness=args.nearness, tracker=tracker)
        rows = [{"config": config, **r} for r in rows]
        part = target.with_suffix(".csv.part")
        score.write_csv(part, rows)
        os.replace(part, target)
        tot = [r for r in time_redraw.summarize(rows) if r["stage"] == "total"][0]
        log(f"{config}: mean {tot['mean_ms']:.1f} ms per frame, detector frames {tot['detector_frames_ms']:.1f}, "
            f"between {tot['other_frames_ms']:.1f} ({i}/{len(args.configs)}; elapsed "
            f"{runinfo.fmt_s(time.monotonic() - t0)})")
    rows = []
    for sc, k in args.configs:
        with open(tmp / "pieces" / f"s{sc}_k{k}.csv", newline="") as f:
            rows += list(csv.DictReader(f))
    summary = time_redraw.summarize(rows)
    if not rows or not summary:
        log("time-redraw: nothing produced")
        return 1
    score.write_csv(tmp / "summary.csv", summary)
    text = time_redraw.markdown(summary, args.budget)
    (tmp / "summary.md").write_text(text)
    log("summary:\n" + text)
    prov["n_rows"] = len(rows)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def cmd_time_stages(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        names = score.list_scenes(args.set)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    if args.limit:
        names = names[: args.limit]
    if args.input not in score.INPUTS or args.measurement not in ("model", "peak", "ridge"):
        print("unknown input or measurement", file=sys.stderr)
        return 2
    with open(args.settings, newline="") as f:
        setting = {int(r["scale"]): (float(r["sigma"]), float(r["low"])) for r in csv.DictReader(f)
                   if r["input"] == args.input and r["refine_on"] == "raw" and r["measurement"] == args.measurement
                   and float(r["d"]) == args.d}
    missing = [s for s in args.scales if s not in setting]
    if missing:
        print(f"{args.settings} has no setting for scale(s) {missing} ({args.input}, {args.measurement}, "
              f"d = {args.d:g})", file=sys.stderr)
        return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    params = {"set": str(args.set), "scenes": len(names), "input": args.input, "measurement": args.measurement,
              "d": args.d, "settings": {str(s): {"sigma": setting[s][0], "low": setting[s][1]} for s in args.scales},
              "repeats": args.repeats, "opencv_threads": 1, "cpu": _cpu_model(), "cpus": os.cpu_count(),
              "load_average_at_start": list(os.getloadavg()),
              "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "MKL_NUM_THREADS")},
              "refine_params": {**refine.Params().__dict__, "radius": "scale + 1"}}
    inputs = [{"path": str(args.settings), "sha256": sha256_file(args.settings)},
              {"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")}]
    inputs += [{"path": str(args.set / f"{n}.png"), "sha256": sha256_file(args.set / f"{n}.png")} for n in names]
    if args.input == "eeye":
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    log(f"time-stages: {len(names)} scenes from {args.set}, scales {list(args.scales)}, {args.repeats} repeats, "
        f"one thread, into {tmp}")
    rows: list[dict] = []
    t0 = time.monotonic()
    for i, n in enumerate(names, 1):
        raw = cv2.imread(str(args.set / f"{n}.png"), cv2.IMREAD_COLOR)
        if raw is None:
            log(f"cannot read {args.set / n}.png")
            return 1
        detect = correct.enhance([raw], still=True)[0] if args.input == "eeye" else raw
        for s in args.scales:
            sigma, low = setting[s]
            t, points = timing.time_scene(raw, detect, s, sigma, low, args.measurement, args.repeats)
            rows += [{"scene": n, "scale": s, "sigma": sigma, "low": low, "width": raw.shape[1],
                      "height": raw.shape[0], "points": points, "stage": stage, "ms": 1e3 * sec}
                     for stage, sec in t.items()]
        elapsed = time.monotonic() - t0
        log(f"scene {i}/{len(names)} {n}; elapsed {runinfo.fmt_s(elapsed)}, "
            f"ETA {runinfo.fmt_s(elapsed / i * (len(names) - i))}")
    if not rows:
        log("time-stages: nothing produced")
        return 1
    summary = timing.summarize(rows)
    score.write_csv(tmp / "per_scene.csv", rows)
    score.write_csv(tmp / "timing.csv", summary)
    (tmp / "timing.md").write_text(timing.markdown(summary))
    log("per stage, over the scenes:\n" + timing.markdown(summary))
    prov["parameters"]["load_average_at_end"] = list(os.getloadavg())
    prov["n_rows"] = len(rows)
    runinfo.finish(tmp, args.out, prov, log)
    return 0


def cmd_score_refine(args: argparse.Namespace, argv: list[str]) -> int:
    try:
        names = score.list_scenes(args.set)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    if args.limit:
        names = names[: args.limit]
    grid = score_refine.Grid(scales=args.scales, sigmas=args.sigmas, lows=args.lows, measurements=args.measurements,
                             refine_on=args.refine_on, tolerances=args.tolerances)
    bad = [i for i in args.inputs if i not in score.INPUTS] + [m for m in grid.measurements if m not in ("model", "peak", "ridge")] \
        + [r for r in grid.refine_on if r not in ("raw", "input")]
    if bad:
        print(f"unknown value(s): {', '.join(bad)}", file=sys.stderr)
        return 2
    try:
        tmp = runinfo.start(args.out)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 2
    params = {"set": str(args.set), "scenes": len(names), "inputs": list(args.inputs), "scales": list(grid.scales),
              "sigmas": list(grid.sigmas), "lows": list(grid.lows), "high_over_low": 2,
              "measurements": list(grid.measurements), "refine_on": list(grid.refine_on),
              "tolerances_px": list(grid.tolerances), "min_contrast": args.min_contrast, "border_px": args.border,
              "workers": args.workers, "refine_params": {**refine.Params().__dict__, "radius": "scale + 1"},
              "control_point_spacing_px": 2.0, "bootstrap": "2000 resamples of scenes, seed 0"}
    inputs = [{"path": str(args.set / "provenance.json"), "sha256": sha256_file(args.set / "provenance.json")}]
    for n in names:
        for suffix in (".png", "_truth.npz"):
            p = args.set / f"{n}{suffix}"
            inputs.append({"path": str(p), "sha256": sha256_file(p)})
    if "eeye" in args.inputs:
        inputs.append({"path": str(correct.DEFAULT_EE_VIS), "sha256": sha256_file(correct.DEFAULT_EE_VIS)})
    prov = runinfo.provenance(argv, params, inputs)
    runinfo.write_provenance(tmp, prov)
    log = runinfo.Log(tmp / "run.log")
    n_settings = (len(args.inputs) * len(grid.scales) * len(grid.sigmas) * len(grid.lows) * len(grid.measurements)
                  * len(grid.refine_on))
    log(f"score-refine: {len(names)} scenes from {args.set}, {n_settings} settings x {len(grid.tolerances)} "
        f"tolerances each, {args.workers} workers, into {tmp}")
    job = functools.partial(score_refine.score_scene, args.set, inputs=tuple(args.inputs), grid=grid,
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
        log("score-refine: nothing produced")
        return 1
    rows.sort(key=lambda r: (r["scene"], *(r[k] for k in score_refine.KEY_FIELDS)))
    agg = score_refine.aggregate(rows)
    top = score_refine.best(agg, rows, grid)
    score.write_csv(tmp / "per_image.csv", rows)
    score.write_csv(tmp / "settings.csv", agg)
    score.write_csv(tmp / "best.csv", top)
    (tmp / "best.md").write_text(score_refine.best_markdown(top))
    log("best setting per arm, over the whole set:\n" + score_refine.best_markdown(top))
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

    v = sub.add_parser("synth-video", help="write synthetic underwater video clips with exact per-frame edge truth")
    v.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    v.add_argument("--split", choices=("dev", "test"), required=True)
    v.add_argument("--n", type=int, required=True, help="number of clips")
    v.add_argument("--offset", type=int, default=0, help="first seed, counted from the start of the split's range")
    v.add_argument("--seconds", type=float, default=10.0)
    v.add_argument("--fps", type=float, default=30.0)
    v.add_argument("--width", type=int, default=1280)
    v.add_argument("--height", type=int, default=720)
    v.add_argument("--workers", type=int, default=4)
    v.add_argument("--profile", choices=synth_video.PROFILES, default="clean",
                   help="clean: the first set; seabed: texture, soft edges, caustics, parallax, a sharp reference")

    sv = sub.add_parser("score-video", help="arms at fixed settings on a synthetic video set: accuracy, stability")
    sv.add_argument("--set", type=Path, required=True, help="a finished synthetic video set (from synth-video)")
    sv.add_argument("--settings", type=Path, required=True, nargs="+",
                    help="best.csv of a score run (arms A and C) and/or of a score-refine run (arm E, per frame)")
    sv.add_argument("--track", type=_ints, default=(), help="keyframe intervals: adds arm T (tracked) to every arm E")
    sv.add_argument("--track-motion", type=lambda t: tuple(t.split(",")), default=("fit",),
                    help="arm T's motion between frames: fit (from the vectors) and/or true (the generator's)")
    sv.add_argument("--scales", type=_ints, default=(1, 2, 4), help="run only the settings at these scales")
    sv.add_argument("--cnn", nargs="*", default=[], metavar="NAME:THRESHOLD",
                    help="CNN detectors (exported by scripts/export_cnn.py), each with the probability above which "
                         "a pixel is an edge: adds arms D (raster), F (vectors per frame) and T (with --track)")
    sv.add_argument("--cnn-scales", type=_ints, default=(4,), help="the scales the CNN detectors run at")
    sv.add_argument("--cnn-nms", action="store_true",
                    help="take the crests of the CNN's probability (non-maximum suppression across the line) "
                         "in place of everything above the threshold; the detector is then named NAME+nms")
    sv.add_argument("--models", type=Path, default=detect.MODELS_DIR, help="folder of the exported .onnx files")
    sv.add_argument("--inputs", type=lambda t: tuple(t.split(",")), default=score.INPUTS)
    sv.add_argument("--arms", type=lambda t: tuple(t.split(",")), default=("A", "C", "E"),
                    help="run only these arms of the settings files (arm T follows arm E)")
    sv.add_argument("--measurements", type=lambda t: tuple(t.split(",")), default=("ridge",),
                    help="which of arm E's measurements to run (model, ridge, peak)")
    sv.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    sv.add_argument("--min-contrast", type=float, default=8.0)
    sv.add_argument("--count-interiors", action="store_true",
                    help="count unmatched output inside objects (surface texture) as false, as runs before "
                         "2026-12-23 did")
    sv.add_argument("--border", type=float, default=4.0)
    sv.add_argument("--workers", type=int, default=4)
    sv.add_argument("--limit", type=int, default=0, help="score only the first N clips (0: all)")

    rg = score_refine.Grid()
    e = sub.add_parser("score-refine", help="arm E on a synthetic set: Canny at 1/s, vectorized and refined")
    e.add_argument("--set", type=Path, required=True, help="a finished synthetic set (from synth)")
    e.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    e.add_argument("--inputs", type=lambda t: tuple(t.split(",")), default=score.INPUTS)
    e.add_argument("--scales", type=_ints, default=rg.scales)
    e.add_argument("--sigmas", type=_floats, default=rg.sigmas)
    e.add_argument("--lows", type=_floats, default=rg.lows)
    e.add_argument("--measurements", type=lambda t: tuple(t.split(",")), default=rg.measurements)
    e.add_argument("--refine-on", type=lambda t: tuple(t.split(",")), default=rg.refine_on,
                   help="raw (the camera frame's linear luma) and/or input (the detection input's)")
    e.add_argument("--tolerances", type=_floats, default=rg.tolerances)
    e.add_argument("--min-contrast", type=float, default=8.0)
    e.add_argument("--border", type=float, default=4.0)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit", type=int, default=0, help="score only the first N scenes (0: all)")

    ts = sub.add_parser("time-stages", help="wall time of each stage of arm E, one setting per scale, one thread")
    ts.add_argument("--set", type=Path, required=True, help="a finished synthetic set (from synth)")
    ts.add_argument("--settings", type=Path, required=True, help="best.csv of a score-refine run")
    ts.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    ts.add_argument("--input", default="eeye", help="what the detector reads: degraded or eeye")
    ts.add_argument("--measurement", default="ridge")
    ts.add_argument("--d", type=float, default=2.0, help="the tolerance whose best setting is taken")
    ts.add_argument("--scales", type=_ints, default=(1, 2, 4))
    ts.add_argument("--repeats", type=int, default=3)
    ts.add_argument("--limit", type=int, default=0, help="time only the first N scenes (0: all)")

    tt = sub.add_parser("time-track", help="wall time of each stage of the tracked arm over clips, one thread")
    tt.add_argument("--set", type=Path, required=True, help="a finished synthetic video set (from synth-video)")
    tt.add_argument("--settings", type=Path, required=True, help="best.csv of a score-refine run")
    tt.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")
    tt.add_argument("--input", default="eeye", help="what the detector reads: degraded or eeye")
    tt.add_argument("--measurement", default="ridge")
    tt.add_argument("--d", type=float, default=2.0, help="the tolerance whose best setting is taken")
    tt.add_argument("--scales", type=_ints, default=(2,))
    tt.add_argument("--track", type=_ints, default=(5, 10), help="detector every this many frames")
    tt.add_argument("--clips", type=int, default=2, help="time only the first N clips (0: all)")
    tt.add_argument("--frames", type=int, default=60, help="the first N frames of each clip (0: all)")

    gr = sub.add_parser("gate-real", help="ways of sharpening compared on stretches of real dev video; a rerun "
                                          "with the same arguments takes an unfinished run up again")
    gr.add_argument("--pieces", type=_real_piece, nargs="+", required=True, metavar="SPLIT.json:SEQ:START",
                    help="stretches: a split record, a development sequence in it, the first frame")
    gr.add_argument("--frames", type=int, default=300, help="frames per stretch")
    gr.add_argument("--held-out", action="store_true", help="open held-out sequences; refused unless "
                    "docs/FREEZE.md exists")
    gr.add_argument("--versus", default="eeye", help="the method every other one's paired difference is taken "
                    "from in intervals.csv (bootstrap over the stretches)")
    gr.add_argument("--methods", nargs="+", required=True,
                    help="unsharp:SIGMA:AMOUNT, cannywarp:CSIGMA:LOW:SIGMA:STRENGTH, lines:MODEL:S:SIGMA:STRENGTH, "
                         "steady:MODEL:S:K:SIGMA:STRENGTH "
                         "(eeye alone is always included)")
    gr.add_argument("--ema", type=float, default=0.5, help="weight of the past in the network's averaged map")
    gr.add_argument("--models", type=Path, default=detect.MODELS_DIR)
    gr.add_argument("--ref-model", default=None, help="network whose lines (full resolution, per frame) are the "
                                                       "second set of reference edge points")
    gr.add_argument("--roots", nargs="*", default=[], metavar="SPLITNAME=FOLDER",
                    help="where a split's data is on this machine, if not at the record's local_root")
    gr.add_argument("--workers", type=int, default=1, help="stretches worked on at once")
    gr.add_argument("--samples", action="store_true", help="also save each method's middle frame of each stretch")
    gr.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")

    sr = sub.add_parser("score-redraw", help="ways of sharpening against truth and a sharp reference on a synthetic "
                                             "seabed dev set; a rerun with the same arguments takes an unfinished "
                                             "run up again")
    sr.add_argument("--set", type=Path, required=True, help="a finished set from synth-video --profile seabed")
    sr.add_argument("--held-out", action="store_true", help="score a held-out set; refused unless "
                    "docs/FREEZE.md exists")
    sr.add_argument("--versus", default="eeye", help="the method every other one's paired difference is taken "
                    "from in intervals.csv (bootstrap over the clips)")
    sr.add_argument("--methods", nargs="+", required=True, help="as for gate-real (eeye alone is always included)")
    sr.add_argument("--clips", type=int, default=0, help="only the first N clips (0: all)")
    sr.add_argument("--frames", type=int, default=0, help="only the first N frames of each clip (0: all)")
    sr.add_argument("--d", type=float, default=2.0, help="matching tolerance for lines, px")
    sr.add_argument("--min-contrast", type=float, default=8.0)
    sr.add_argument("--border", type=float, default=4.0)
    sr.add_argument("--ema", type=float, default=0.5)
    sr.add_argument("--models", type=Path, default=detect.MODELS_DIR)
    sr.add_argument("--workers", type=int, default=1)
    sr.add_argument("--samples", action="store_true", help="also save each method's middle frame and the reference")
    sr.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")

    tr = sub.add_parser("time-redraw", help="wall time of each stage of the tracked redraw over a folder of video "
                                            "frames (development footage only); a rerun with the same arguments "
                                            "takes an unfinished run up again")
    tr.add_argument("--images", type=Path, required=True, help="folder of frames (png or jpg), taken in name order")
    tr.add_argument("--start", type=int, default=0, help="first frame, counted from 0 in name order")
    tr.add_argument("--frames", type=int, default=300)
    tr.add_argument("--corrected", action="store_true", help="the frames are eeye's output already (eeye is not run "
                                                             "or timed)")
    tr.add_argument("--fps", type=float, default=20.0)
    tr.add_argument("--model", default="pidinet-tiny-l")
    tr.add_argument("--configs", type=_scale_every, nargs="+", default=[(1, 5)], metavar="S:K",
                    help="the network at 1/S every K frames")
    tr.add_argument("--sigma", type=float, default=2.0)
    tr.add_argument("--strength", type=float, default=0.99)
    tr.add_argument("--threads", type=int, default=1, help="threads for OpenCV, the network and eeye")
    tr.add_argument("--warmup", type=int, default=10, help="frames run and not counted")
    tr.add_argument("--canvas", action="store_true", help="warp from the lines drawn on a canvas 3 times finer "
                    "(redraw.warp_to_edges), as before 2027-01-01; without it, from the line points themselves")
    tr.add_argument("--budget", type=float, default=50.0, help="the frame time aimed at, ms (printed only)")
    tr.add_argument("--live", action="store_true", help="frames due at --fps, the detector in a process of its own "
                    "and its results handed over late (K of --configs: frames between its starts, at least); "
                    "measures the frame path and the age of the results")
    tr.add_argument("--detector-threads", type=int, default=3, help="--live: threads of the detector's process")
    tr.add_argument("--motion-scale", type=int, default=2, help="the motion between frames fitted on the picture "
                    "at 1/N (steady.SteadyParams.motion_scale)")
    tr.add_argument("--pin", type=lambda t: tuple(tuple(int(c) for c in part.split(",")) for part in t.split(":")),
                    default=None, metavar="FRAME:DETECTOR", help="--live: the cores the frame path and the "
                    "detector's process may run on, e.g. 3:0,1,2 (left out: the system places both)")
    tr.add_argument("--whole", action="store_true", help="--live: the frame path is the whole pipeline on a raw "
                    "frame in eeye's format: correction, YUV to BGR, tracker and redraw, BGR to YUV")
    tr.add_argument("--luma", action="store_true", help="--whole: the frame path stays on eeye's planes: the "
                    "tracker reads the luma plane, only it is warped, the network's BGR picture is made in the "
                    "detector's process")
    tr.add_argument("--corners-every", type=int, default=5, help="steady.SteadyParams.corners_every")
    tr.add_argument("--doubles-every", type=int, default=5, help="steady.SteadyParams.doubles_every")
    tr.add_argument("--nearness", choices=("map", "geometry"), default="map", help="how near a line is decided "
                    "where detector lines are handed over (steady.SteadyParams.nearness)")
    tr.add_argument("--models", type=Path, default=detect.MODELS_DIR)
    tr.add_argument("--out", type=Path, required=True, help="output folder (new or empty)")

    args = ap.parse_args(argv)
    full_argv = ["image-enhance-vectors", *argv]
    if args.cmd == "time-redraw":
        return cmd_time_redraw(args, full_argv)
    if args.cmd == "score-redraw":
        return cmd_score_redraw(args, full_argv)
    if args.cmd == "gate-real":
        return cmd_gate_real(args, full_argv)
    if args.cmd == "time-track":
        return cmd_time_track(args, full_argv)
    if args.cmd == "synth":
        return cmd_synth(args, full_argv)
    if args.cmd == "time-stages":
        return cmd_time_stages(args, full_argv)
    if args.cmd == "score-refine":
        return cmd_score_refine(args, full_argv)
    if args.cmd == "synth-video":
        return cmd_synth_video(args, full_argv)
    if args.cmd == "score-video":
        return cmd_score_video(args, full_argv)
    if args.cmd == "score":
        return cmd_score(args, full_argv)
    return 2
