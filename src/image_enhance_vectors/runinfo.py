"""What every run writes besides its results: a provenance record, a line-buffered log, and OUT.tmp -> OUT + DONE."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import native

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("numpy", "scipy", "opencv-contrib-python-headless", "scikit-image")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(argv: list[str], params: dict, inputs: list[dict] | None = None) -> dict:
    """argv, parameters, code commit and dirty state, versions, and the input files with their hashes."""
    versions = {}
    for pkg in PACKAGES:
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
        "native": native.status(),
        "inputs": inputs or [],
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

    def close(self) -> None:
        self.f.close()


def fmt_s(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def start(out: Path) -> Path:
    """The temporary folder a run writes into, OUT.tmp. Refuses a non-empty OUT or a leftover OUT.tmp."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; choose a new folder")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists() and any(tmp.iterdir()):
        raise FileExistsError(f"{tmp} exists from an unfinished run; remove it first")
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def start_or_resume(out: Path, params: dict) -> tuple[Path, bool]:
    """OUT.tmp for a run whose work is written in pieces: a leftover OUT.tmp is taken up again if its recorded
    parameters are the ones asked for now (True is returned then), and refused otherwise."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; choose a new folder")
    tmp = out.with_name(out.name + ".tmp")
    record = tmp / "provenance.json"
    if tmp.exists() and any(tmp.iterdir()):
        try:
            old = json.loads(record.read_text())["parameters"]
        except (OSError, ValueError, KeyError):
            raise FileExistsError(f"{tmp} exists from an unfinished run without a readable record; remove it first")
        if old != json.loads(json.dumps(params)):
            raise FileExistsError(f"{tmp} exists from an unfinished run with other parameters; remove it first")
        return tmp, True
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp, False


def uncommitted_patch() -> str:
    """The working tree's changes against HEAD, untracked files included (as additions), for a dirty run's record."""
    parts = [subprocess.run(["git", "-C", str(REPO), "diff", "HEAD", "--binary"], capture_output=True,
                            text=True).stdout]
    untracked = _git("ls-files", "--others", "--exclude-standard")
    for name in (untracked.splitlines() if untracked else []):
        try:
            # --no-index exits 1 when the files differ, which they always do here
            parts.append(subprocess.run(["git", "-C", str(REPO), "diff", "--no-index", "--binary", "/dev/null", name],
                                        capture_output=True, text=True).stdout)
        except OSError:
            pass
    return "".join(p for p in parts if p)


def write_provenance(folder: Path, prov: dict) -> None:
    (folder / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    if prov.get("dirty") and not (folder / "uncommitted.patch").exists():
        (folder / "uncommitted.patch").write_text(uncommitted_patch())


def finish(tmp: Path, out: Path, prov: dict, log: Log) -> None:
    """Records the end time, moves OUT.tmp to OUT and marks it DONE."""
    prov["finished"] = datetime.now(timezone.utc).isoformat()
    write_provenance(tmp, prov)
    log(f"moving {tmp} to {out}")
    log.close()
    if out.exists():
        out.rmdir()  # empty, checked by start()
    tmp.rename(out)
    (out / "DONE").write_text(prov["finished"] + "\n")
