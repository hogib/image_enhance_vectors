"""The eeye correction (step 1 of the pipeline) through the native runner, native/build/ee_vis.

Adapted from uie_bench `src/uie_bench/eeye.py` at 9967cf1 (see native/PROVENANCE.md). Changes: the module is
renamed; `run_ee_vis` keeps only the arguments this repository uses (no timing CSV, no time-bound runs); `enhance`
returns the corrected frames as before and also accepts an odd width, by repeating the last column for eeye and
cutting it from the output.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .frames import from_yuv422, to_yuv422

REPO = Path(__file__).resolve().parents[2]
DEFAULT_EE_VIS = REPO / "native" / "build" / "ee_vis"
LIBEEYE = REPO / "native" / "build" / "libeeye.so"


class Corrector:
    """The correction one frame at a time, in this process (native/eeye_lib.c): the frames `enhance(still=False)`
    gives, byte for byte, when called on the same frames in order. A frame is eeye's own format, planar full-range
    YUV 4:2:2 as uint8 (`frames.to_yuv422`), in and out."""

    def __init__(self, w: int, h: int, fps: float = 30, threads: int = 1):
        if w % 2:
            raise ValueError("width must be even for 4:2:2")
        if not LIBEEYE.exists():
            raise FileNotFoundError(f"{LIBEEYE} is not built: make -C native")
        self.lib = ctypes.CDLL(str(LIBEEYE))
        self.lib.eeye_create.restype = ctypes.c_void_p
        self.lib.eeye_destroy.argtypes = [ctypes.c_void_p]
        buf = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        self.lib.eeye_correct.argtypes = [ctypes.c_void_p, buf, buf, ctypes.c_uint32, ctypes.c_uint32,
                                          ctypes.c_uint64, ctypes.c_int]
        self.lib.eeye_correct.restype = ctypes.c_int
        self.w, self.h, self.threads = w, h, threads
        self.period_ns = int(1e9 / fps)              # ee_vis.c: capture time starts at 1 s and advances a period
        self.capture_ns = 1_000_000_000
        self.state = self.lib.eeye_create()
        if not self.state:
            raise MemoryError("eeye_create")

    def correct(self, yuv: np.ndarray) -> np.ndarray:
        if yuv.shape != (self.w * self.h * 2,) or yuv.dtype != np.uint8:
            raise ValueError(f"a frame is {self.w * self.h * 2} bytes of uint8")
        out = np.empty_like(yuv)
        if not self.lib.eeye_correct(self.state, np.ascontiguousarray(yuv), out, self.w, self.h, self.capture_ns,
                                     self.threads):
            raise MemoryError("eeye_correct")
        self.capture_ns += self.period_ns
        return out

    def close(self) -> None:
        if self.state:
            self.lib.eeye_destroy(self.state)
            self.state = None

    def __del__(self):
        self.close()


def run_ee_vis(ee_vis: Path, yuv: Path, size: tuple[int, int], out_yuv: Path, *, still: bool, frames: int,
               threads: int = 1, fps: float = 30) -> dict:
    """One pass of ee_vis over `frames` frames, no warm-up, so the output is a fresh run's. Returns its summary."""
    if not os.access(ee_vis, os.X_OK):
        raise FileNotFoundError(f"{ee_vis} is not built: make -C native")
    w, h = size
    cmd = [str(ee_vis), "-s", f"{w}x{h}", "-r", str(fps), "--warmup", "0", "--frames", str(frames)]
    if still:
        cmd.append("--still")
    cmd += [str(yuv), str(out_yuv)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"ee_vis failed with status {proc.returncode}: {proc.stderr.strip()[-500:]}")
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    summary["command"] = cmd
    return summary


def enhance(frames: Sequence[np.ndarray], *, still: bool, ee_vis: Path = DEFAULT_EE_VIS, fps: float = 30,
            threads: int = 1) -> list[np.ndarray]:
    """The eeye-corrected frames (BGR uint8), in order.

    still=True corrects every frame on its own (no smoothing over time), for stills such as synthetic scenes;
    still=False runs the correction as eeye does on video, its state carried from frame to frame.
    """
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    pad = w % 2
    size = (w + pad, h)
    with tempfile.TemporaryDirectory(prefix="ee_vis_") as tmp:
        src, dst = Path(tmp) / "in.yuv", Path(tmp) / "out.yuv"
        with open(src, "wb") as f:
            for fr in frames:
                if fr.shape[:2] != (h, w):
                    raise ValueError(f"frame is {fr.shape[1]}x{fr.shape[0]}, the first is {w}x{h}")
                f.write(to_yuv422(np.concatenate([fr, fr[:, -1:]], axis=1) if pad else fr))
        run_ee_vis(ee_vis, src, size, dst, still=still, frames=len(frames), threads=threads, fps=fps)
        data = dst.read_bytes()
    n = size[0] * h * 2
    if len(data) != n * len(frames):
        raise RuntimeError(f"ee_vis wrote {len(data)} bytes, expected {n * len(frames)}")
    out = [from_yuv422(data[i * n:(i + 1) * n], size[0], h) for i in range(len(frames))]
    return [o[:, :w].copy() for o in out] if pad else out
