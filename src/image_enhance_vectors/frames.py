"""eeye's frame format (planar full-range YUV 4:2:2) and file hashing.

Adapted from uie_bench `src/uie_bench/frames.py` at 9967cf1 (see native/PROVENANCE.md). Changes: only `to_yuv422`,
`from_yuv422` and `sha256_file` are kept, unchanged; frame loading and size parsing are dropped.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def to_yuv422(bgr: np.ndarray) -> bytes:
    """BGR -> planar full-range YUV 4:2:2 (JFIF matrix, ffmpeg's yuvj422p), the format eeye holds a frame in.

    Chroma is the rounded mean of each horizontal pixel pair.
    """
    if bgr.shape[1] % 2:
        raise ValueError("width must be even for 4:2:2")
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycc[:, :, 1].astype(np.uint16)
    cb = ycc[:, :, 2].astype(np.uint16)
    u = ((cb[:, 0::2] + cb[:, 1::2] + 1) // 2).astype(np.uint8)
    v = ((cr[:, 0::2] + cr[:, 1::2] + 1) // 2).astype(np.uint8)
    return ycc[:, :, 0].tobytes() + u.tobytes() + v.tobytes()


def from_yuv422(buf: bytes, w: int, h: int) -> np.ndarray:
    """Planar full-range YUV 4:2:2 -> BGR; chroma repeated over each pixel pair."""
    n = w * h
    y = np.frombuffer(buf, np.uint8, n, 0).reshape(h, w)
    u = np.frombuffer(buf, np.uint8, n // 2, n).reshape(h, w // 2)
    v = np.frombuffer(buf, np.uint8, n // 2, n + n // 2).reshape(h, w // 2)
    ycc = np.dstack([y, np.repeat(v, 2, axis=1), np.repeat(u, 2, axis=1)])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
