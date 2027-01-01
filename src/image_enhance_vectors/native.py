"""The frame path's C library (native/redraw.c, built by `make -C native` into native/build/libredraw.so).

Which implementation runs is never left unsaid: `choice()` is "native" or "python", from the environment variable
IEV_NATIVE (1: native, and an error if the library is not built; 0: python; unset: native if the library is built),
and `status()` is written into every run's provenance. The Python functions stay the reference; tests hold the two
together.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[2] / "native" / "build" / "libredraw.so"
_lib = None
_work: dict = {}

_f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


def built() -> bool:
    return LIB.exists()


def choice() -> str:
    want = os.environ.get("IEV_NATIVE", "")
    if want not in ("", "0", "1"):
        raise ValueError(f"IEV_NATIVE={want!r}: 1 (native), 0 (python) or unset (native if built)")
    if want == "1" and not built():
        raise FileNotFoundError(f"IEV_NATIVE=1 and {LIB} is not built: make -C native")
    return "native" if want == "1" or (want == "" and built()) else "python"


def status() -> dict:
    """For a run's provenance: what `choice()` gives now, and the library's hash and build record if it is built."""
    out = {"choice": choice(), "IEV_NATIVE": os.environ.get("IEV_NATIVE")}
    if built():
        out["sha256"] = hashlib.sha256(LIB.read_bytes()).hexdigest()
        record = LIB.with_name("BUILD.libredraw")
        out["build"] = record.read_text().strip() if record.exists() else None
    return out


def lib():
    global _lib
    if _lib is None:
        if not built():
            raise FileNotFoundError(f"{LIB} is not built: make -C native")
        _lib = ctypes.CDLL(str(LIB))
        _lib.redraw_warp_to_lines.restype = ctypes.c_int
        _lib.redraw_warp_to_lines.argtypes = [_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, _f32, _f32, _f32, _f32,
                                              _f32, ctypes.c_int, ctypes.c_float, ctypes.c_float, _u8, _f32, _f32,
                                              _f32, _f32, _i32]
        _f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        d = ctypes.c_double
        _lib.redraw_measure.restype = ctypes.c_int
        _lib.redraw_measure.argtypes = [_f32, ctypes.c_int, ctypes.c_int, _f64, _i32, ctypes.c_int, d, d,
                                        ctypes.c_int, d, d, d, d, _f64, _f64, _f64]
        _lib.redraw_mean_along.restype = None
        _lib.redraw_mean_along.argtypes = [_f64, _i32, ctypes.c_int, ctypes.c_int, _f64]
    return _lib


def mean_along(values: np.ndarray, lens: np.ndarray, size: int) -> np.ndarray:
    """redraw_mean_along: scipy's uniform_filter1d(line, min(size, len), mode="nearest") for lines laid end to end."""
    out = np.empty(len(values))
    lib().redraw_mean_along(np.ascontiguousarray(values, np.float64), np.ascontiguousarray(lens, np.int32), len(lens),
                            size, out)
    return out


def measure(gray: np.ndarray, xy: np.ndarray, lens: np.ndarray, reach: float, band: float, along: int, h_min: float,
            h_full: float, w_sharp: float, w_ramp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """redraw_measure: (offset, weight, normals) for the points `xy` of lines laid end to end, `lens` points each."""
    n = len(xy)
    offset, weight, normals = np.empty(n), np.empty(n), np.empty((n, 2))
    h, w = gray.shape
    if lib().redraw_measure(np.ascontiguousarray(gray, np.float32), h, w, np.ascontiguousarray(xy, np.float64),
                            np.ascontiguousarray(lens, np.int32), len(lens), reach, band, along, h_min, h_full,
                            w_sharp, w_ramp, offset, weight, normals) != 0:
        raise RuntimeError("redraw_measure failed (memory, or more than 64 samples across a line)")
    return offset, weight, normals


def warp_to_lines(img: np.ndarray, a: np.ndarray, b: np.ndarray, v: np.ndarray, sigma: float,
                  strength: float) -> np.ndarray:
    """redraw_warp_to_lines: `img` (h x w or h x w x c, uint8) warped toward the segments a[j] -> b[j] (x, y), each
    pulling with v[j]."""
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    if (h, w) not in _work:             # kept between calls; `best` is all inf whenever the library returns
        _work.clear()
        _work[(h, w)] = (np.full(h * w, np.inf, np.float32), np.empty(h * w, np.float32), np.empty(h * w, np.float32),
                         np.empty(h * w, np.float32), np.empty(h * w, np.int32))
    col = lambda m, k: np.ascontiguousarray(m[:, k], np.float32)
    out = np.empty_like(img, order="C")
    lib().redraw_warp_to_lines(np.ascontiguousarray(img), h, w, ch, col(a, 0), col(a, 1), col(b, 0), col(b, 1),
                               np.ascontiguousarray(v, np.float32), len(v), sigma, strength, out, *_work[(h, w)])
    return out
