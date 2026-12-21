"""Command line: `image-enhance-vectors synth ...` writes a synthetic scene set with its truth and provenance."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import synth

REPO = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(argv: list[str], params: dict) -> dict:
    versions = {}
    for pkg in ("numpy", "scipy", "opencv-contrib-python-headless", "scikit-image"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = _git("status", "--porcelain")
    return {
        "argv": argv,
        "parameters": params,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "dirty_files": status.splitlines() if status else [],
        "python": sys.version,
        "versions": versions,
        "platform": platform.platform(),
        "inputs": [],  # synthetic: no input files to hash
        "started": datetime.now(timezone.utc).isoformat(),
    }


class Log:
    """Line-buffered progress log: stdout and OUT/run.log (tail -f it)."""

    def __init__(self, path: Path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def _fmt_s(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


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
    out: Path = args.out
    if out.exists() and any(out.iterdir()):
        print(f"{out} exists and is not empty; choose a new folder", file=sys.stderr)
        return 2
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists() and any(tmp.iterdir()):
        print(f"{tmp} exists from an unfinished run; remove it first", file=sys.stderr)
        return 2
    tmp.mkdir(parents=True, exist_ok=True)

    params = {"split": args.split, "seeds": [seeds.start, seeds.stop - 1] if args.n else [], "n": args.n,
              "width": args.width, "height": args.height, "sample_step_px": synth.SAMPLE_STEP,
              "contrast_probe_px": synth.CONTRAST_PROBE, "occlusion_margin_px": synth.OCCLUSION_MARGIN,
              "cable_widths_px": list(synth.CABLE_WIDTHS)}
    prov = provenance(argv, params)
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    log = Log(tmp / "run.log")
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
            f"{scene.record['n_line_samples']} line samples; elapsed {_fmt_s(elapsed)}, ETA {_fmt_s(eta)}")

    if written == 0:
        log("synth: nothing produced")
        return 1
    prov["finished"] = datetime.now(timezone.utc).isoformat()
    prov["n_written"] = written
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    log(f"synth: {written} scenes in {_fmt_s(time.monotonic() - t0)}; moving to {out}")
    log.f.close()
    if out.exists():
        out.rmdir()  # empty, checked above
    tmp.rename(out)
    (out / "DONE").write_text(prov["finished"] + "\n")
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
    args = ap.parse_args(argv)
    if args.cmd == "synth":
        return cmd_synth(args, ["image-enhance-vectors", *argv])
    return 2
