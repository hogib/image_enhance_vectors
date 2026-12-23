"""Edge detectors at 1/s: what proposes edges to the vectors (docs/PLAN.md, step 3).

A detector is called with the picture at full resolution (grey or BGR, uint8) and returns a boolean edge map at
1/s; low-res pixel j covers full-res [j s, (j + 1) s). The map need not be thin: tracing thins it. Two kinds:

- `Canny`: the detector of M1 and M2 (grey, area downscale, Gaussian smoothing, Canny with high = 2 low).
- `Onnx`: an exported CNN (scripts/export_cnn.py): BGR 0..255 in, edge probability out, cut at a threshold. The
  picture is area-downscaled to 1/s and, where the network needs a slightly larger input (a multiple of 8), padded
  at the bottom and right by repeating the last row and column; the output is cut back.

ONNX Runtime is imported only when an `Onnx` detector is made.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .score import downscale

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_SESSIONS: dict = {}


class Canny:
    name = "canny"

    def __init__(self, s: int, sigma: float, low: float):
        self.scale, self.sigma, self.low = s, sigma, low

    def __call__(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        small = downscale(gray, self.scale)
        if self.sigma > 0:
            small = cv2.GaussianBlur(small, (0, 0), self.sigma)
        return cv2.Canny(small, self.low, 2 * self.low) > 0


def model_path(name: str, width: int, height: int, s: int, models: Path = MODELS_DIR) -> Path:
    """The exported file of `name` for a width x height picture at 1/s: the exact size, or the next multiple of 8."""
    w, h = width // s, height // s
    for cand in ((w, h), (-(-w // 8) * 8, -(-h // 8) * 8)):
        path = models / f"{name}_{cand[0]}x{cand[1]}.onnx"
        if path.exists():
            return path
    raise FileNotFoundError(f"no exported model {name} for {w}x{h} in {models} (scripts/export_cnn.py makes them)")


class Onnx:
    def __init__(self, path: Path, s: int, threshold: float, threads: int = 1):
        import onnxruntime as ort
        key = (str(path), threads)
        if key not in _SESSIONS:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            _SESSIONS[key] = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.session = _SESSIONS[key]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.height, self.width = int(inp.shape[2]), int(inp.shape[3])
        self.scale, self.threshold = s, threshold
        self.name = path.stem.rsplit("_", 1)[0]

    def probability(self, image: np.ndarray) -> np.ndarray:
        """Edge probability at 1/s, float32 (h / s, w / s)."""
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        h, w = bgr.shape[:2]
        if h % self.scale or w % self.scale:
            raise ValueError(f"{w}x{h} is not divisible by {self.scale}")
        hs, ws = h // self.scale, w // self.scale
        small = bgr if self.scale == 1 else cv2.resize(bgr, (ws, hs), interpolation=cv2.INTER_AREA)
        if not (0 <= self.height - hs < 8 and 0 <= self.width - ws < 8):
            raise ValueError(f"the model takes {self.width}x{self.height}, the picture at 1/{self.scale} is {ws}x{hs}")
        if (hs, ws) != (self.height, self.width):
            small = cv2.copyMakeBorder(small, 0, self.height - hs, 0, self.width - ws, cv2.BORDER_REPLICATE)
        x = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)
        return self.session.run(None, {self.input_name: x})[0][0, 0, :hs, :ws]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.probability(image) > self.threshold
