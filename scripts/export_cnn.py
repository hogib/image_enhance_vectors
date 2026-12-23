"""Export the CNN edge-detector candidates (M3) to ONNX, one file per model and input size.

    uv run python scripts/export_cnn.py [--models ...] [--sizes 320x180,640x360] [--out models]

Every exported model has the same interface, so the rest of the pipeline does not know which network it runs:

    input  "bgr":  float32 (1, 3, H, W), the picture as OpenCV reads it (BGR, 0..255)
    output "edge": float32 (1, 1, H, W), edge probability in 0..1

The network's own preprocessing (channel order, mean, scale) is inside the exported graph. H and W are fixed per
file; a network that needs sizes divisible by 8 gets the next such size (the caller pads).

The upstream code is in third_party/ (see third_party/PROVENANCE.md), the weights are downloaded from the
upstream repositories at pinned commits and checked against pinned hashes; they are not part of this repository
(PiDiNet's are for research use only). Next to each .onnx a .json sidecar records where it came from, and how far
ONNX Runtime's output is from PyTorch's on a fixed random input. The .onnx files are not committed; the sidecars are.

PyTorch is a development dependency for this script only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import types
import urllib.request
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"

PIDINET_COMMIT = "d21aa881ed9c628571636fad39acfe1fad517ebd"
TEED_COMMIT = "40fa4b1391dc6424f88989d0ca75d5b592c8681d"
PIDINET_URL = f"https://raw.githubusercontent.com/hellozhuo/pidinet/{PIDINET_COMMIT}/trained_models/"
TEED_URL = f"https://raw.githubusercontent.com/xavysp/TEED/{TEED_COMMIT}/checkpoints/BIPED/5/"

# name: (family, weights file, sha256, upstream options)
MODELS = {
    "pidinet-tiny-l": ("pidinet", "table5_pidinet-tiny-l.pth",
                       "21b5a975737017676f240dcb7158f6874340f5541ce06ccdb900d8b353a9ab93",
                       {"width": 20, "dil": None, "sa": False}),
    "pidinet-tiny": ("pidinet", "table5_pidinet-tiny.pth",
                     "e32b23fff6c1cb9bd4385a1d615023346fc2e3f2f3a8db7f78cc4ce95a14730c",
                     {"width": 20, "dil": 8, "sa": True}),
    "pidinet-small": ("pidinet", "table5_pidinet-small.pth",
                      "55740e3a0e6c4c3f82a921902851a86be6ad5a144db29add4ab57e1a22007f76",
                      {"width": 30, "dil": 12, "sa": True}),
    "pidinet": ("pidinet", "table5_pidinet.pth",
                "80860ac267258b5f27486e0ef152a211d0b08120f62aeb185a050acc30da486c",
                {"width": 60, "dil": 24, "sa": True}),
    "teed": ("teed", "5_model.pth", "0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba", {}),
}
LICENCES = {"pidinet": "MIT text with the condition: research purpose only, commercial use needs the authors' consent "
                       "(third_party/pidinet/LICENSE)",
            "teed": "MIT (third_party/teed/LICENSE)"}
TRAINED_ON = {"pidinet": "BSDS500 and PASCAL VOC Context (boundaries marked by people), from scratch",
              "teed": "BIPED (perceptual edges), from scratch; upstream checkpoint 5"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(family: str, name: str, digest: str, folder: Path) -> Path:
    path = folder / family / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (PIDINET_URL if family == "pidinet" else TEED_URL) + name
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=120) as r:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.read())
            tmp.rename(path)
    if sha256(path) != digest:
        raise SystemExit(f"{path}: sha256 {sha256(path)} is not the pinned {digest}")
    return path


class PiDiNetEdge(nn.Module):
    """bgr 0..255 -> the fused edge map. Upstream reads RGB in 0..1 and normalizes with the ImageNet statistics
    (edge_dataloader.py); the pixel-difference convolutions are converted to plain ones (the paper's section 3)."""

    def __init__(self, weights: Path, width: int, dil: int | None, sa: bool):
        super().__init__()
        sys.path.insert(0, str(THIRD / "pidinet"))
        try:
            # models/__init__.py is not copied (it imports a file this repository does not need)
            pkg = types.ModuleType("models")
            pkg.__path__ = [str(THIRD / "pidinet" / "models")]
            sys.modules["models"] = pkg
            from models.config import config_model_converted
            from models.convert_pidinet import convert_pidinet
            from models.pidinet import PiDiNet
        finally:
            sys.path.pop(0)
        self.net = PiDiNet(width, config_model_converted("carv4"), dil=dil, sa=sa, convert=True)
        state = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.net.load_state_dict(convert_pidinet(state, "carv4"))
        self.register_buffer("mean", torch.tensor([0.406, 0.456, 0.485]).view(1, 3, 1, 1) * 255.0)   # BGR order
        self.register_buffer("std", torch.tensor([0.225, 0.224, 0.229]).view(1, 3, 1, 1) * 255.0)

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        x = ((bgr - self.mean) / self.std)[:, [2, 1, 0]]
        return self.net(x)[-1]


class TeedEdge(nn.Module):
    """bgr 0..255 -> sigmoid of the fused map. Upstream reads BGR in 0..255 and subtracts a per-channel mean
    (dataset.py, main.py); H and W must be divisible by 8."""

    def __init__(self, weights: Path):
        super().__init__()
        for name in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
            del sys.modules[name]
        sys.path.insert(0, str(THIRD / "teed"))
        try:
            # ted.py imports a parameter counter from a file this repository does not need
            stub = types.ModuleType("utils.img_processing")
            stub.count_parameters = lambda model: sum(p.numel() for p in model.parameters())
            import utils  # noqa: F401  (third_party/teed/utils, a namespace package)
            sys.modules["utils.img_processing"] = stub
            # Fsmish.py decorates its one-line activation with torch.jit.script, which this PyTorch no longer has;
            # the plain function is the same computation
            jit = getattr(torch, "jit", None)
            added = jit is not None and not hasattr(jit, "script")
            if added:
                jit.script = lambda fn: fn
            try:
                from ted import TED
            finally:
                if added:
                    del jit.script
        finally:
            sys.path.pop(0)
        self.net = TED()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))
        self.register_buffer("mean", torch.tensor([104.007, 116.669, 122.679]).view(1, 3, 1, 1))

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(bgr - self.mean)[-1])


def build(name: str, weights_dir: Path) -> tuple[nn.Module, Path]:
    family, file, digest, opts = MODELS[name]
    weights = fetch(family, file, digest, weights_dir)
    model = PiDiNetEdge(weights, **opts) if family == "pidinet" else TeedEdge(weights)
    return model.eval(), weights


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def export(name: str, width: int, height: int, out: Path, weights_dir: Path, opset: int) -> dict:
    model, weights = build(name, weights_dir)
    family = MODELS[name][0]
    if family == "teed":
        width, height = -(-width // 8) * 8, -(-height // 8) * 8
    x = torch.from_numpy(np.random.default_rng(0).uniform(0, 255, (1, 3, height, width)).astype(np.float32))
    with torch.no_grad():
        ref = model(x).numpy()
    if ref.shape != (1, 1, height, width):
        raise SystemExit(f"{name}: output is {ref.shape}, expected {(1, 1, height, width)}")
    path = out / f"{name}_{width}x{height}.onnx"
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (x,), str(path), input_names=["bgr"], output_names=["edge"], opset_version=opset,
                      dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(["edge"], {"bgr": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    ops = sorted({n.op_type for n in onnx.load(str(path)).graph.node})
    side = {"name": name, "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
            "input": {"name": "bgr", "shape": [1, 3, height, width], "dtype": "float32",
                      "meaning": "the picture as OpenCV reads it: BGR, 0..255"},
            "output": {"name": "edge", "shape": [1, 1, height, width], "dtype": "float32",
                       "meaning": "edge probability, 0..1"},
            "parameters": int(sum(p.numel() for p in model.net.parameters())),
            "family": family, "options": MODELS[name][3], "trained_on": TRAINED_ON[family],
            "licence": LICENCES[family],
            "upstream": {"repository": "https://github.com/hellozhuo/pidinet" if family == "pidinet"
                         else "https://github.com/xavysp/TEED",
                         "commit": PIDINET_COMMIT if family == "pidinet" else TEED_COMMIT,
                         "weights": weights.name, "weights_sha256": sha256(weights)},
            "onnx_vs_pytorch_max_abs_diff": diff, "opset": opset, "ops": ops,
            "exported": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
            "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                         "numpy": np.__version__, "python": sys.version.split()[0]}}
    if diff > 1e-4:
        raise SystemExit(f"{name} {width}x{height}: ONNX Runtime differs from PyTorch by {diff:g}")
    path.with_suffix(".json").write_text(json.dumps(side, indent=1) + "\n")
    print(f"{path.name}: {side['parameters']} parameters, {side['bytes']} bytes, ONNX against PyTorch {diff:.2e}",
          flush=True)
    return side


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="pidinet-tiny-l,pidinet-tiny,pidinet-small,teed")
    ap.add_argument("--sizes", default="320x180,640x360", help="WxH, comma separated")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    ap.add_argument("--weights", type=Path, default=ROOT / "data" / "cnn" / "weights")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    names = args.models.split(",")
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print(f"unknown model(s) {unknown}; known: {sorted(MODELS)}", file=sys.stderr)
        return 2
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]
    done = [export(n, w, h, args.out, args.weights, args.opset) for n in names for w, h in sizes]
    if not done:
        print("nothing exported", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
