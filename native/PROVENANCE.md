# Copied code

This repository stands alone: the eeye correction and its runner are copies, not imports of a sibling repository.

## `vendor/electric-eye/`: electric-eye's visibility correction ("eeye correction")

Unmodified. Change only by re-copying, and update this note when you do.

- Source: https://github.com/hogib/electric-eye (same author; MIT licence, `vendor/electric-eye/LICENSE`)
- Commit: `ef0632a063a7e9757a4a0799586aec036943df71`, clean working tree
- Copied 2026-12-21 from `src/` (and `LICENSE` from the root):

| File | sha256 |
|---|---|
| `auto_vis.c` | 59bed9c9670f0c0e9a92812998a619bb1685932d2fcb0672df8dd1472718f723 |
| `auto_vis.h` | 723d81e88d0d3b1387d791a114b99e6a91e4214209ea5b4152bc2b5cc84a91f7 |
| `img_stats.c` | 42654be8bf3c703e66d4fa75f483329316069cd3f64a928ee7d83e33522339f8 |
| `img_stats.h` | 7afdd3015aed2188bd3989c05976abea85f4ee73efe05afcc5fe5981dd4df776 |
| `LICENSE` | a82e01802ed4e66710c1381538b63ed3e22ccb8d962ebcea84e46692c2e81e86 |

These are the same files, with the same hashes, as uie_bench's `native/vendor/electric-eye/` (copied there
2026-12-17 from the same commit).

## `ee_vis.c`, `Makefile`, `compile_flags.txt`: the runner

Unmodified copies from uie_bench (same author, MIT), https://github.com/hogib/uie_bench, commit
`9967cf14ae3458a43d13c34a65c840c50420db69`, clean working tree. `ee_vis.c` was itself adapted there from
electric-eye's `bench/ee_run.c`.

| File | sha256 |
|---|---|
| `ee_vis.c` | 5f6af1a0355167ff2d9d58ee24308ba83c38f5b6ba2e9fedba6d2dc6f500af17 |
| `Makefile` | 8a220553d6e9f650a2500aca85a13c14a148d7ec2fb059a814e155119970399a |

The `Makefile` has since been changed here (the hash above is the copy's): the rules for `libredraw.so`
(2027-01-01) and `libeeye.so` (2027-01-01) were added; the rule for `ee_vis` is as copied.

## `eeye_lib.c`, `redraw.c`: written here

`eeye_lib.c` (2027-01-01) wraps the vendored correction for one frame a call: the same two calls, in the same
order, that `ee_vis.c` times. `redraw.c` is this repository's own frame path.

## Python side

`src/image_enhance_vectors/frames.py` (the YUV 4:2:2 conversions) and `src/image_enhance_vectors/correct.py`
(the `ee_vis` wrapper) are adapted from uie_bench `src/uie_bench/frames.py` (sha256 db9b1923…) and
`src/uie_bench/eeye.py` (sha256 7269f41b…) at the same commit; the changes are listed at the top of each file.
