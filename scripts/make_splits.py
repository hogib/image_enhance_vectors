"""Writes splits/*.json: which data is development and which is held out, for this study (docs/PLAN.md, section 2).

Reads metadata only: file lists, frame counts, PNG headers (width and height, not pixels), video container fields,
and file hashes. No frame's pixels are decoded.

  uv run python scripts/make_splits.py --uie-bench ../uie_bench

`--uie-bench` is a local checkout of uie_bench (same author), read for two things this study adopts from it: the
Brackish clips it used for development, and its 3D TURBID pairing. Both are copied into the split files with the
source commit and file hash, so this repository does not depend on that checkout afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from datetime import date
from pathlib import Path

DATA = Path.home() / "data"
OUT = Path(__file__).resolve().parents[1] / "splits"
DECIDED = {"decided": str(date(2026, 12, 21)), "decided_by": "H. Oğuz Bolat",
           "drafted_by": "Claude (Opus 5.5), from metadata only; record this for an AI disclosure"}
RULE = ("Split by whole sequence, clip or image, never by time within a sequence. Development data may be used for "
        "any choice (parameters, thresholds, which arms enter, how scoring treats edge cases). Test data is not "
        "opened, run or evaluated in this study until the user declares a freeze (docs/FREEZE.md); then every choice "
        "is applied to it unchanged.")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", head[16:24])


def video_info(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_packets,codec_name", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    frames = int(s["nb_read_packets"])
    return {"size": [s["width"], s["height"]], "fps": num / den, "frames": frames,
            "duration_s": round(frames * den / num, 3), "codec": s["codec_name"]}


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def aqualoc(site: str) -> dict:
    if site == "harbour":
        root, dev, test = DATA / "Harbor_sites_sequences", ["01", "04"], ["02", "03", "05", "06", "07"]
        img_dir = "harbor_sequence_{s}/raw_data/harbor_images_sequence_{s}"
        csv = "harbor_sequence_{s}/raw_data/harbor_img_sequence_{s}.csv"
        info = {"dataset": "AQUALOC, harbour site (Ferrera et al. 2019): moving ROV, 3-4 m, natural light, monochrome "
                           "640x512 at 20 fps",
                "role": "headline real video: temporal stability, latency, fidelity to a full-resolution reference "
                        "(not accuracy: there is no edge truth)"}
    else:
        root, dev = DATA / "Archaeological_site_sequences", ["06"]
        test = ["01", "02", "03", "04", "05", "07", "08", "09", "10"]
        img_dir, csv = "archaeo_sequence_{s}/raw_data/images_sequence_{n}", "archaeo_sequence_{s}/raw_data/img_sequence_{n}.csv"
        info = {"dataset": "AQUALOC, archaeological sites (Ferrera et al. 2019): Perseo ROV at 270 and 380 m, "
                           "artificial light only, monochrome 968x608 at 20 fps",
                "role": "second real video site (deep, spotlight): temporal stability, latency, fidelity"}
    seqs = {}
    for s in sorted(dev + test):
        d = root / img_dir.format(s=s, n=int(s))
        frames = sorted(d.glob("*.png"))
        if not frames:
            raise FileNotFoundError(f"no frames in {d}")
        sizes = {png_size(frames[0]), png_size(frames[-1])}
        c = root / csv.format(s=s, n=int(s))
        seqs[s] = {"split": "dev" if s in dev else "test", "frames": len(frames), "fps": 20,
                   "duration_s": round(len(frames) / 20, 2), "size": list(sizes.pop()) if len(sizes) == 1 else None,
                   "images": str(d.relative_to(root)), "first": frames[0].name, "last": frames[-1].name,
                   "timestamps_csv": str(c.relative_to(root)), "timestamps_csv_sha256": sha256(c)}
    return {**info, "local_root": f"~/data/{root.name}", **DECIDED, "rule": RULE, "dev": dev, "test": test,
            "why": "The same division as uie_bench (splits/aqualoc_*.json there), which was decided by whole sequence "
                   "before any method ran. Keeping it means the sequences already studied in depth stay development, "
                   "and no edge-related choice has touched a test sequence.",
            "colour": "Monochrome: eeye's cast removal does nothing here; its stretch, gamma and CLAHE act on luma.",
            "prior_use": "uie_bench: the dev sequences were used for its development; after its method freeze "
                         "(2026-12-19) every sequence was run through its enhancers and ORB-SLAM3, so VO results on "
                         "the test sequences are known. No edge detector has run on any sequence, and no choice of "
                         "this study has used one.",
            "metadata_seen_before_split": "File lists, frame counts, PNG headers of the first and last frame, and "
                                          "timestamp CSV hashes, this session; uie_bench's split records.",
            "sequences": seqs}


def brackish(uie_bench: Path) -> dict:
    root = DATA / "brackish" / "dataset" / "videos"
    clips_file = uie_bench / "runs" / "2026-12-17-warp-brackish-15clips.clips.txt"
    dev_abs = [Path(line.strip()) for line in clips_file.read_text().splitlines() if line.strip()]
    dev = sorted(str(p.relative_to(root)) for p in dev_abs)
    all_clips = sorted(str(p.relative_to(root)) for p in root.glob("*/*.avi"))
    missing = set(dev) - set(all_clips)
    if missing:
        raise FileNotFoundError(f"dev clips not found: {sorted(missing)}")
    test = [c for c in all_clips if c not in dev]
    clips = {}
    for c in all_clips:
        p = root / c
        clips[c] = {"split": "dev" if c in dev else "test", "category": p.parent.name, **video_info(p),
                    "sha256": sha256(p)}
    per_cat = {}
    for c, v in clips.items():
        k = per_cat.setdefault(v["category"], {"dev": 0, "test": 0, "dev_s": 0.0, "test_s": 0.0})
        k[v["split"]] += 1
        k[v["split"] + "_s"] = round(k[v["split"] + "_s"] + v["duration_s"], 2)
    return {"dataset": "Brackish: fixed camera in brackish water, colour 1920x1080 at 15 fps, "
                       "89 clips in 5 categories",
            "local_root": "~/data/brackish/dataset/videos", **DECIDED, "rule": RULE,
            "role": "the only colour real video; supporting, not headline: the camera is fixed (uie_bench "
                    "STUDY_DESIGN), so temporal stability here mostly measures flicker. Its static background also "
                    "allows a cleaner full-resolution reference from the temporal median of a clip.",
            "dev": dev, "test": test,
            "why": "Dev is the 15 clips uie_bench used for its development (3 per category, listed in uie_bench "
                   "runs/2026-12-17-warp-brackish-15clips.clips.txt), so the clips whose frames have been looked at "
                   "stay development; the other 74 are held out, all 5 categories in both.",
            "dev_list_source": {"repo": "uie_bench", "commit": git_head(uie_bench),
                                "file": str(clips_file.relative_to(uie_bench)), "sha256": sha256(clips_file)},
            "not_used": "Brackish's own train/valid/test lists (train.txt, valid.txt, test.txt) split frames for "
                        "detection; this study splits by clip.",
            "prior_use": "uie_bench: all of Brackish was development data there; its 15 dev clips were run through "
                         "its enhancers (warping error).",
            "metadata_seen_before_split": "Clip file names, container metadata (size, rate, frame count) and hashes, "
                                          "this session.",
            "per_category": per_cat, "clips": clips}


def uieb() -> dict:
    root = DATA / "uieb" / "raw-890"
    files = sorted(root.glob("*.png")) + sorted(root.glob("*.jpg"))
    if len(files) != 890:
        raise ValueError(f"expected 890 UIEB images in {root}, found {len(files)}")
    return {"dataset": "UIEB raw-890: 890 colour stills", "local_root": "~/data/uieb/raw-890",
            **DECIDED, "rule": RULE, "dev": "all", "test": [],
            "role": "development only: debugging and visual checks on real colour stills. Its reference-890 images "
                    "are enhancement results chosen by people, not clean images, so they are never edge truth.",
            "prior_use": "uie_bench: development data (full-reference pipeline checks).",
            "files": {f.name: sha256(f) for f in files}}


def turbid(uie_bench: Path) -> dict:
    src = uie_bench / "splits" / "3dturbid.json"
    j = json.loads(src.read_text())
    return {"dataset": j["dataset"], "local_root": "~/data/turbid", **DECIDED, "rule": RULE, "dev": [],
            "test": "all pairs",
            "role": "secondary, stills: accuracy on real turbidity, against edges found at full resolution on each "
                    "pair's clean reference (the reference detector and its settings are fixed before the freeze).",
            "pairing_source": {"repo": "uie_bench", "commit": git_head(uie_bench), "file": "splits/3dturbid.json",
                               "sha256": sha256(src)},
            "pairing_rule": j["pairing_rule"], "n_pairs": j["n_pairs"], "scenes": j["scenes"],
            "excluded": j["excluded"], "files": j["files"],
            "prior_use": "uie_bench: its held-out quality test, run after its freeze (2026-12-19). No edge detector "
                         "has run on it.",
            "zip_sha256": j["zip_sha256"]}


def synthetic() -> dict:
    return {"dataset": "synthetic scenes with exact edge truth (src/image_enhance_vectors/synth.py)", **DECIDED,
            "rule": "Seed ranges are disjoint; test seeds are not generated until the freeze.",
            "stills": {"dev_seeds": [0, 999_999], "test_seeds": [1_000_000, 1_999_999],
                       "role": "component tests (M1, M2)"},
            "video": {"dev_seeds": [2_000_000, 2_999_999], "test_seeds": [3_000_000, 3_999_999],
                      "role": "headline numbers: accuracy and temporal stability against exact truth (generator "
                              "M0b, not written yet)"}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uie-bench", type=Path, required=True, help="local uie_bench checkout")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    written = []
    for name, make in (("aqualoc_harbour", lambda: aqualoc("harbour")), ("aqualoc_archaeo", lambda: aqualoc("archaeo")),
                       ("brackish", lambda: brackish(args.uie_bench)), ("uieb", uieb),
                       ("3dturbid", lambda: turbid(args.uie_bench)), ("synthetic", synthetic)):
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(make(), indent=1, ensure_ascii=False) + "\n")
        written.append(path)
        print(f"wrote {path}", flush=True)
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
