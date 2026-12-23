"""Latency of exported ONNX models on this machine (M3: what a CNN edge detector costs on the Raspberry Pi 4).

    python time_onnx.py --models DIR --out timing.json [--threads 1,4] [--runs 60] [--warmup 10]

Standalone on purpose: it needs only numpy and onnxruntime, so it runs on the Pi from a copy of this file and the
models folder, without the rest of the repository. Each model is run on one fixed random picture (the cost of
these networks does not depend on the picture), `warmup` runs unmeasured and then `runs` measured, one after the
other, for each thread count; reported are the median, the 99th percentile and the smallest time. The models are
timed in turn, not at once, and the machine's load and temperature are recorded before and after each.

Writes the results as JSON with a provenance record (argv, versions, machine, the hash of every model), to a
temporary name first; exits nonzero when nothing was timed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort


def read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip().strip("\x00")
    except OSError:
        return None


def temperature() -> float | None:
    t = read("/sys/class/thermal/thermal_zone0/temp")
    return int(t) / 1000.0 if t and t.lstrip("-").isdigit() else None


def cpu_model() -> str | None:
    for line in (read("/proc/cpuinfo") or "").splitlines():
        if line.lower().startswith(("model name", "hardware", "model")):
            return line.split(":", 1)[1].strip()
    return None


def time_model(path: Path, threads: int, runs: int, warmup: int) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    x = np.random.default_rng(0).uniform(0, 255, inp.shape).astype(np.float32)
    before = {"load": os.getloadavg()[0], "temp_c": temperature()}
    for _ in range(warmup):
        session.run(None, {inp.name: x})
    ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {inp.name: x})
        ms.append(1e3 * (time.perf_counter() - t0))
    ms = np.array(ms)
    return {"model": path.name, "input_shape": list(inp.shape), "threads": threads, "runs": runs, "warmup": warmup,
            "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99)), "min_ms": float(ms.min()),
            "max_ms": float(ms.max()), "before": before,
            "after": {"load": os.getloadavg()[0], "temp_c": temperature()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True, help="folder of .onnx files")
    ap.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    paths = sorted(args.models.glob("*.onnx"))
    if not paths:
        print(f"no .onnx files in {args.models}", file=sys.stderr)
        return 1
    threads = [int(t) for t in args.threads.split(",")]
    record = {"argv": sys.argv, "started": datetime.now(timezone.utc).isoformat(),
              "machine": {"node": platform.node(), "machine": platform.machine(), "system": platform.platform(),
                          "board": read("/proc/device-tree/model"), "cpu": cpu_model(), "cpus": os.cpu_count(),
                          "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")},
              "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "onnxruntime": ort.__version__},
              "models": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": []}
    for p in paths:
        for t in threads:
            r = time_model(p, t, args.runs, args.warmup)
            record["results"].append(r)
            print(f"{datetime.now().strftime('%H:%M:%S')} {r['model']}, {t} thread(s): median {r['median_ms']:.1f} ms, "
                  f"p99 {r['p99_ms']:.1f} ms, min {r['min_ms']:.1f} ms; {r['after']['temp_c']} C", flush=True)
    record["finished"] = datetime.now(timezone.utc).isoformat()
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.rename(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
