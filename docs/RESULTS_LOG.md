# Results log

Every run, in order, with what it is for, where its output is, and what came of it. Runs live in `runs/` and data
in `data/` (neither in git); each run folder has its `provenance.json` (argv, parameters, commit, input hashes) and,
when the tree was dirty, `uncommitted.patch`. Entries are drafted by Claude (Opus 5.5) and checked by H. Oğuz Bolat.

## 2026-12-21: synthetic dev set (M0)

- `uv run image-enhance-vectors synth --out data/synth-dev --split dev --n 200`, commit `a466db9`, clean tree.
- 200 scenes, 1280×720, seeds 0–199; 2 min on the laptop (`nice -n 19`); 573 MB.
- Step-edge truth per scene: 6,388–30,723 samples (median 16,353), i.e. about 1,300–6,100 px of visible edge.
- Before generation, two generator tests failed and were found to test wrong assumptions; both fixed before this
  set was written:
  - Truth sits on the 50 % level of the step in **linear** light, not in sRGB (gamma bends the rendered step). The
    truth is the geometric edge; the test now checks linear light.
  - Random RGB colours were often near-isoluminant: half the truth had under 10 levels of luma contrast. Shape and
    cable colours are now drawn by luma difference from the background (30 % faint).

## 2026-12-21: M1, first run (stalled, discarded)

- `uv run image-enhance-vectors score --set data/synth-dev --out runs/2026-12-21-m1-canny --workers 6`, from
  `e3887cd` plus `uncommitted.patch` (= `4eb9368`).
- Stalled at 198/200 scenes: `scipy.sparse.csgraph.maximum_bipartite_matching` (scipy 1.18.1) never returned on
  scenes s0000024 and s0000049. Isolated on s0000024: eeye input, full resolution, sigma 1.0, d = 2, at every low
  threshold; the smallest such graph is 6,235 × 5,559 nodes with 16,344 edges; the same graph transposed returned at
  once. Not understood, so not worked around: matching is now our own Hopcroft–Karp (`72f8bcd`), certified by a
  Koenig vertex cover of equal size in the tests, with that graph kept as a fixture (3,376 matches).
- Stopped after 33 min (user's go); its log is `runs/2026-12-21-m1-canny.stalled.log`. No results written.

## 2026-12-21: M1, arms A and C (superseded by the extended grid below)

- `uv run image-enhance-vectors score --set data/synth-dev --out runs/2026-12-21-m1-canny --workers 6`, commit
  `72f8bcd`, clean tree; 200 scenes, ~12 min.
- Grid: sigma {0.7, 1.0, 1.4, 2.0} × low {10 … 320, √2 steps}, high = 2 low; scales 1, 2, 4; inputs degraded and
  eeye (still); d = 1, 2; min contrast 8 (water, before noise); border 4. One setting per arm over the whole set.
- F at the best setting per arm:

  | Input | d | A (full res) | C, 1/2 | C, 1/4 |
  |---|---|---|---|---|
  | degraded | 1 | 0.835 | 0.656 | 0.549 |
  | degraded | 2 | 0.923 | 0.778 | 0.691 |
  | eeye | 1 | 0.814 | 0.658 | 0.569 |
  | eeye | 2 | 0.937 | 0.783 | 0.714 |

- **Not final:** most C arms chose sigma 0.7, the smallest in the grid, so the grid was extended downwards and the
  run repeated (next entry). The numbers above are kept for the record only.
- Seen here, to be confirmed on the extended grid:
  - A 1/s edge map is displaced by about s/2 + 1/2 px (Canny marks one side of an edge; thinning an even-width
    block keeps one column), which is the loss at d = 1 and much of it at d = 2.
  - eeye's correction raises F at d = 2 and lowers it at d = 1 (precision 0.73: amplified noise).
  - Cables: at 1/4 and the best step setting, 1–2 px cables are 2–7 % found (57–88 % at full resolution, d = 2);
    on the eeye input even 4 px cables 3 %, because its best threshold is higher. A low threshold finds 67 % of
    4 px cables at 1/4, at step F 0.17.

## 2026-12-21: M1, arms A and C, extended grid

- `uv run image-enhance-vectors score --set data/synth-dev --out runs/2026-12-21-m1-canny-grid2 --workers 6`, from
  `3534e08` plus `uncommitted.patch` (sigma grid extended to {0 (none), 0.5, 0.7, 1.0, 1.4, 2.0}; sigma 0 is a
  floor, not flagged as a grid edge).
  The code of that run is identical to `448ff55`. 200 scenes, ~25 min (6 workers, `nice -n 19`); finished
  14:35 UTC.
- **No best setting is on a grid edge.** Full-resolution arms are unchanged from the first run (they did not choose
  the new sigmas; the identical numbers also confirm the run is deterministic). F at the best setting per arm:

  | Input | d | A (full res) | C, 1/2 | C, 1/4 |
  |---|---|---|---|---|
  | degraded | 1 | 0.835 | 0.668 | 0.549 |
  | degraded | 2 | 0.923 | 0.791 | 0.695 |
  | eeye | 1 | 0.814 | 0.670 | 0.569 |
  | eeye | 2 | 0.937 | 0.797 | 0.715 |

  The low-resolution arms now choose sigma 0 or 0.5 (INTER_AREA downscaling already smooths); F rose by at most
  0.014.
- **This is the baseline M2 has to beat:** a plain downscale loses 0.15–0.17 F at 1/2 and 0.27–0.29 at 1/4 at
  d = 1, and 0.13–0.14 and 0.22–0.23 at d = 2 (against the same input at full resolution).
- **eeye's correction:** best at d = 2 (0.937 against 0.923 at full resolution); slightly worse at d = 1 (0.814
  against 0.835), with precision 0.733: the amplified noise.
- **Cables (H3), d = 2, at each arm's best step setting:**
  - 1/2: with less smoothing, thin cables now mostly survive: 1 px 0.74–0.87, 2 px 0.93–0.94 (full resolution:
    0.80–0.88 and 0.92–0.96).
  - 1/4: they do not. 0.5–2 px cables 4–16 %, 3 px 38–46 %, 4 px 66–73 %. At d = 1 on the eeye input every width is
    at most 3 %.
  - So at 1/4 a cable is lost before any refinement can act: refinement (M2) can only move edges the coarse pass
    found. If thin structures matter to the pilot, s = 2 is the realistic factor, or 1/4 needs a detector that keeps
    sub-pixel ridges.

## 2026-12-21: synthetic dev video set (M0b)

- `uv run image-enhance-vectors synth-video --out data/synth-video-dev --split dev --n 20 --seconds 10 --fps 30
  --workers 6`, from `cd4153e` plus `uncommitted.patch` (the M0b code: `synth_video.py`, `score_video.py`, don't-care
  discs in `metrics.score_steps`). 20 clips, seeds 2,000,000–2,000,019, 300 frames each at 1280×720, 30 fps;
  11.8 min (6 workers, `nice -n 19`, ~0.4 s per frame); 1.1 GB (frames stored as the camera's JPEGs).
- 9 of 20 clips have a fast pan; marine snow 0–114 particles per clip; 80k–204k world step samples per clip
  (median 140k).
- Checked before generating, on two 2-s clips at full size: water cast, haze, the fast pan, and eeye's video-mode
  correction look plausible. Noted, not changed: scenes are as sparse as the stills (much open water), and snow
  is faint.
- The scorer change for snow (don't-care discs) was checked against M1: 144 rows of M1's `per_image.csv` (3 scenes
  × both inputs × 3 scales × 2 sigmas × 2 thresholds × 2 d) rescored identically. A first version of the change
  altered 31 of them by 1–4 predicted pixels (it excused strong truth in the border band) and was corrected.

## 2026-12-21: M0b, video baseline: arms A and C on the dev video set

- `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-21-m1-canny-grid2/best.csv --out runs/2026-12-21-m0b-video-baseline --workers 4`, from `cd4153e`
  plus `uncommitted.patch` (same code as the set above). 20 clips × 300 frames; 12 min (4 workers).
- Settings are not tuned on video: each arm runs at the Canny setting M1 chose for it on the synthetic stills.
  eeye runs in video mode (its smoothing over time), one pass per clip, frames in order.
- Pooled over all frames (F per clip in brackets, min / median / max):

  | Input | d | A (full res) | C, 1/2 | C, 1/4 |
  |---|---|---|---|---|
  | degraded | 1 | 0.856 (0.60 / 0.85 / 0.94) | 0.725 | 0.599 |
  | degraded | 2 | 0.938 | 0.824 | 0.753 |
  | eeye | 1 | 0.875 (0.63 / 0.91 / 0.96) | 0.716 | 0.614 |
  | eeye | 2 | **0.956** (0.93 / 0.96 / 0.97) | 0.826 | 0.771 |

- **Flicker** (share of edge pixels that do not follow the true motion to within 1 px, frame to frame): full
  resolution 0.047–0.059; 1/2 0.170–0.184; **1/4 0.406–0.417**. Low-resolution edges flicker 3–8 times more. They move
  in steps of s full-resolution pixels as the camera moves smoothly, so a downscaled edge map shimmers even when its
  detections are right. This is the temporal side of M1's position loss, and what sub-pixel refinement carried
  between frames (H4) should remove.
- **Blink** (truth edges switching between found and missed, frame to frame), at d = 1: full resolution 0.028
  (eeye) and 0.048 (degraded); 1/2 0.11–0.12; 1/4 0.24.
- **eeye in video mode helps at both tolerances** here (F 0.875 against 0.856 at d = 1), unlike on stills in still
  mode, where it lowered F at d = 1. Not separated yet: the smoothing over time, the video set's own scenes, or both.
- Cables: 7–8 per nominal width over the 20 clips, so per-width recall on video is noisy and not read here (it is in
  `summary.md`). The stills (M1) are the cable reference for now.

## 2026-12-21: scorer corrected; M1 and the video baseline rerun (these supersede the numbers above)

- **Why:** the F-measure had an angle-dependent ceiling (docs/PLAN.md, section 10, point 1): truth was every pixel
  an edge touches, output is thin; a perfect detection of a straight edge at 15° scored recall 0.82. Output and
  truth are now thinned to minimal 8-connected lines before matching (`5d8c307`).
- `runs/2026-12-21-thin-reruns.sh`: `score` into `runs/2026-12-21-m1-canny-thin` (from `91c4d65` plus the patch
  that became `5d8c307`; ~60 min), then `score-video` with that run's `best.csv` into
  `runs/2026-12-21-m0b-video-baseline-thin` (from `de60875` plus a patch that only adds `score-refine`, now
  `fd31d72`; ~23 min). Same sets, same grids. No best setting on a grid edge.
- **Stills (200 scenes), F at the best setting per arm; old scorer in brackets:**

  | Input | d | A (full res) | C, 1/2 | C, 1/4 |
  |---|---|---|---|---|
  | degraded | 1 | 0.860 (0.835) | 0.753 (0.668) | 0.571 (0.549) |
  | degraded | 2 | 0.955 (0.923) | 0.912 (0.791) | 0.706 (0.695) |
  | eeye | 1 | 0.832 (0.814) | 0.753 (0.670) | 0.602 (0.569) |
  | eeye | 2 | 0.965 (0.937) | 0.920 (0.797) | 0.739 (0.715) |

- **Video (20 clips), pooled F; flicker; blink at d = 1:**

  | Input | d | A (full res) | C, 1/2 | C, 1/4 |
  |---|---|---|---|---|
  | degraded | 1 | 0.882 | 0.807 | 0.612 |
  | degraded | 2 | 0.972 | 0.944 | 0.773 |
  | eeye | 1 | 0.901 | 0.812 | 0.616 |
  | eeye | 2 | 0.985 | 0.942 | 0.758 |
  | flicker (either input) | | 0.05–0.06 | 0.17–0.18 | 0.41–0.42 |
  | blink, d = 1 | | 0.03–0.05 | 0.11–0.12 | 0.21–0.23 |

- **What changed in the reading:**
  - The loss from downscaling to 1/2 was overstated, most at d = 2: now 0.04–0.05 F on stills (was 0.13–0.14); at
    d = 1 it is 0.08–0.11 (was 0.15–0.17). At 1/4 it is still large: 0.23–0.29 at d = 1, 0.23–0.25 at d = 2.
  - Rankings stand: A > C 1/2 > C 1/4 everywhere; eeye's correction best at d = 2 and, on stills, slightly worse
    at d = 1 (precision 0.735).
  - Flicker and blink do not go through the matching and are unchanged: low-resolution maps flicker 3–8 times more
    than full resolution. That, and position at d = 1, is what refinement has to fix; at d = 2 and 1/2 there is
    little left to gain.
  - Full-resolution Canny on synthetic video is at F 0.985 (d = 2): the scenes are too easy to separate detectors
    (section 10, point 6).

## 2026-12-21: M2a, arm E on the dev stills (vectorize and refine)

- `uv run image-enhance-vectors score-refine --set data/synth-dev --out runs/2026-12-21-m2a-refine --workers 6`,
  commit `fd31d72`, clean tree; 200 scenes, 29 min. Canny at 1/s on the degraded or eeye frame; refinement on the
  raw frame's linear luma, default parameters, band s + 1 px; sweep sigma {0, 0.5, 1} × low {40 … 160} × measurement.
- **Not final: the grid is too narrow.** Every best setting is on an edge: sigma 1.0 (the largest) on the eeye
  input, low 40 (the smallest) on the degraded input. To be rerun with sigma up to 2 and low down to 14.
- F at the best setting, eeye input, model fit, with 95 % intervals over scenes; A and C from the corrected M1 run:

  | d | A (full res) | C, 1/2 | **E, 1/2** | C, 1/4 | **E, 1/4** | E, full res |
  |---|---|---|---|---|---|---|
  | 1 | 0.832 | 0.753 | **0.904** (0.891–0.917) | 0.602 | **0.894** (0.883–0.904) | 0.855 (0.839–0.870) |
  | 2 | 0.965 | 0.920 | 0.948 (0.940–0.955) | 0.739 | 0.922 (0.914–0.930) | 0.893 (0.881–0.904) |

- **H1 holds.** Refinement recovers the downscaling loss and more at d = 1: from 1/4, F 0.60 → 0.89; from 1/2,
  0.75 → 0.90, above full-resolution Canny (0.83), whose precision at d = 1 is 0.735 against E's 0.87–0.89. At
  d = 2, E at 1/2 (0.948) is above C (0.920) and below A (0.965); E at 1/4 is 0.922.
- **Model fit beats the peak baseline** on F in every eeye arm (1/2, d = 1: 0.904 against 0.869, intervals apart)
  and on localization (0.26 against 0.30 px RMS).
- **Problems seen:**
  - *Thin cables are removed by the step model.* Cable recall at 1/2, d = 2, model fit: 1 px 0.34, 2 px 0.48 (C at
    1/2: 0.68 and 0.86); the peak variant keeps more (0.60, 0.72). A thin line is two opposite steps, not a step; the
    polarity rule and the step fit reject it. Needs the ridge model (docs/PLAN.md, section 10, point 4).
  - *Localization is 0.26 px RMS*, barely under what pixel quantization alone gives (0.29), although clean
    constructed edges are placed within 0.025 px. Not understood yet (noise, corners, wrong matches within the
    2 px gate, texture): to be broken down by contrast and with a robust statistic.
  - *Vectors on full-resolution Canny score below vectors on 1/2* (0.855 against 0.904 at d = 1), with sigma on the
    grid edge: to be read after the wider grid.

## 2026-12-21: M2a rerun with a wider grid

- `uv run image-enhance-vectors score-refine --set data/synth-dev --out runs/2026-12-21-m2a-refine-grid2
  --sigmas 0,0.5,1,1.4,2 --lows 14,20,28,40,57,80,113 --workers 8`, commit `2beac32`, clean tree; 200 scenes,
  1 h 28 min. Supersedes `runs/2026-12-21-m2a-refine` (same code path, narrower grid).
- F at the best setting, model fit, 95 % intervals over scenes; A and C from `runs/2026-12-21-m1-canny-thin`:

  | input | d | A (full res) | E, full res | C, 1/2 | **E, 1/2** | C, 1/4 | **E, 1/4** |
  |---|---|---|---|---|---|---|---|
  | eeye | 1 | 0.832 | 0.904 (0.892–0.916) † | 0.753 | **0.907** (0.898–0.916) † | 0.602 | **0.894** (0.883–0.904) |
  | eeye | 2 | 0.965 | 0.944 (0.936–0.951) † | 0.920 | 0.948 (0.940–0.955) | 0.739 | 0.922 (0.914–0.930) |
  | degraded | 1 | 0.860 | 0.864 (0.850–0.876) | 0.753 | **0.890** (0.878–0.902) | 0.571 | **0.874** (0.862–0.886) |
  | degraded | 2 | 0.955 | 0.898 (0.887–0.908) | 0.912 | 0.928 (0.920–0.936) | 0.706 | 0.902 (0.891–0.912) |

  † best setting at sigma 2, the largest in the grid.
- **The 1/2 and 1/4 numbers did not move** (eeye: 0.904 → 0.907 at d = 1, 0.948 and 0.922/0.894 unchanged). The
  threshold is no longer on an edge anywhere (best low 20 on degraded, 40–57 on eeye, grid from 14).
- **E on full-resolution Canny was understated by the narrow grid**: 0.855 → 0.904 at d = 1 on eeye, 0.893 → 0.944
  at d = 2. It now equals E at 1/2 within the intervals. The best smoothing is the same in full-resolution pixels:
  sigma 2 at full resolution, sigma 1 at 1/2 (sigma 1 at 1/4 is sigma 4). So downscaling is not what helps; heavy
  smoothing before Canny is, and downscaling is the cheap way to get it. The accuracy case for 1/2 over full
  resolution is gone; what is left is cost.
- **The two sigma flags do not matter for F.** The surface is flat at the top (eeye, d = 1, 1/2: sigma 1 / low 57
  0.904, sigma 1.4 / low 57 0.906, sigma 2 / low 40 0.907). They matter for cables: at sigma 2 on 1/2, cable recall
  falls to 0.04 (1 px) and 0.13 (2 px), against 0.21 and 0.46 at sigma 1 for the same F. F does not see cables
  (they are don't-care), so the selection rule picks a setting that deletes them. The setting for 1/2 should be
  sigma 1 / low 57, or the rule has to count cables.
- **Against full-resolution Canny (A):** E is ahead at d = 1 (eeye: +0.07; degraded: +0.03 at 1/2, +0.01 at 1/4) and
  behind at d = 2 (eeye: −0.02 at 1/2, −0.04 at 1/4; degraded: −0.03, −0.05). The gain is position and precision;
  the loss at d = 2 is recall (edges the low-resolution detector never found, plus chains the refinement drops).
- **Degraded input is 0.02–0.04 below eeye input at every scale and tolerance**: the correction helps the detector.
- **Unchanged problems:** cable recall under the model fit (1/2, d = 2: 1 px 0.34, 2 px 0.48; C at 1/2: 0.68, 0.86;
  peak: 0.60, 0.72); localization 0.25–0.27 px RMS (peak 0.28–0.31).

## 2026-12-21: M2a with the line model (measurement "ridge")

- On udap2 (`~/Projeler/oguz/image_enhance_vectors`, the working tree copied by rsync, data/synth-dev copied):
  `uv run image-enhance-vectors score-refine --set data/synth-dev --out runs/2026-12-21-m2a-ridge
  --sigmas 0.5,1,1.4,2 --lows 20,28,40,57,80 --measurements model,ridge --workers 12`, commit `be7e21f`, clean tree;
  200 scenes, 1 h 12 min (BLAS threads not capped: load about 50 on 16 cores; cap them next time). The run folder
  is copied to `runs/` here.
- The `model` rows equal those of `runs/2026-12-21-m2a-refine-grid2` to three decimals (another machine, same
  numbers). The `low` grid-edge flags on the degraded input come from this run's shorter grid (20 is its smallest
  threshold; the wider grid had the best at 20, with 14 below it).
- At each arm's best setting, eeye input; cable recall at d = 2:

  | s | measurement | F, d = 1 | F, d = 2 | cable 0.5 px | 1 px | 1.5 px | 2 px | 3 px | 4 px |
  |---|---|---|---|---|---|---|---|---|---|
  | 1 | model | 0.904 | 0.944 | 0.19 | 0.30 | 0.37 | 0.45 | 0.79 | 0.88 |
  | 1 | ridge | 0.914 | 0.939 | 0.41 | 0.58 | 0.65 | 0.70 | 0.91 | 0.90 |
  | 1/2 | model | 0.907 | 0.948 | 0.21 | 0.34 | 0.38 | 0.48 | 0.81 | 0.91 |
  | 1/2 | ridge | 0.916 | 0.943 | 0.45 | 0.64 | 0.69 | 0.77 | 0.92 | 0.92 |
  | 1/4 | model | 0.894 | 0.922 | 0.07 | 0.15 | 0.19 | 0.19 | 0.55 | 0.79 |
  | 1/4 | ridge | 0.899 | 0.920 | 0.07 | 0.27 | 0.34 | 0.35 | 0.63 | 0.80 |

  (model at 1/2, d = 1 is at sigma 2 / low 40, where its cable recall is far lower; the cable columns are from the
  d = 2 setting, sigma 1 / low 57, the same setting as ridge.)
- **Cables come back at 1/2 and at full resolution**: about double for widths up to 2 px (1 px: 0.34 → 0.64; 2 px:
  0.48 → 0.77), close to what unrefined Canny at 1/2 finds (C: 0.68 and 0.86). The refinement no longer deletes
  what the detector found; what is still missing was not detected.
- **At 1/4 cable recall stays low** (1 px 0.27, 2 px 0.35): to be checked against C at 1/4, but this looks like the
  detector, not the refinement.
- **F at d = 1 rises by 0.005–0.010** (precision: at 1/2, sigma 1 / low 57, 0.872 → 0.901), **F at d = 2 falls by
  0.002–0.005** (recall 0.950 → 0.942 at the same setting, the same 0.008 at every threshold). The intervals overlap
  in both directions; no paired test yet. The recall loss is probably narrow objects: two true edges a few pixels
  apart fitted as one centreline (constructed 3–4 px bands come out as lines). Not confirmed.
- Share of control points kept rises from 0.88 to 0.98 at that setting while the scored output pixels do not
  (496,789 → 494,424): the additional points are on cables (don't-care) or on centrelines shared by two chains.
- **Open:** limit the line model to narrow lines (so a 3–4 px object keeps its two edges); count cable recall in
  the setting choice; merge the two chains that land on one centreline.

## 2026-12-22: M2a rerun after the short-chain fix (supersedes all earlier arm E numbers)

- **Bug found:** for a chain shorter than the support window (5 points) the support test read past the chain's end
  (`np.convolve(..., mode="same")` returns the longer length), a kept run reached into the next chain, and the
  polyline joined two unrelated chains with a straight segment (744 px in one scene). Present since `a8276ba`, in
  every measurement. Fixed in `55f4d61`, with a test. All arm E numbers above are understated (precision).
- **Line model changed** in the same commit: line or step is decided along the chain (8 points each side), not once
  per chain. On 20 scenes, the points on true edges lost against the step-only model went from 270 to 74 of 26,718;
  the lost ones were on chains running from a cable onto an object's edge. Limiting lines by fitted width was tried
  and dropped: width and blur are not separable on a thin profile, and narrow objects were not the cause (28 points).
- On udap2: `uv run image-enhance-vectors score-refine --set data/synth-dev --out runs/2026-12-22-m2a-fixed
  --sigmas 0.5,1,1.4,2 --lows 20,28,40,57,80 --measurements model,ridge,peak --workers 12`, with one BLAS thread per
  worker; commit `55f4d61`, clean tree; 200 scenes, 34 min. Run folder copied to `runs/` here.
- F at each arm's best setting, 95 % intervals over scenes; A and C from `runs/2026-12-21-m1-canny-thin`:

  | input | d | A | C 1/2 | C 1/4 | E 1, model | E 1, ridge | E 1/2, model | **E 1/2, ridge** | E 1/4, model | **E 1/4, ridge** |
  |---|---|---|---|---|---|---|---|---|---|---|
  | eeye | 1 | 0.832 | 0.753 | 0.602 | 0.913 | 0.942 (0.935–0.948) | 0.916 | **0.945** (0.940–0.949) | 0.904 | **0.922** (0.916–0.927) |
  | eeye | 2 | 0.965 | 0.920 | 0.739 | 0.966 | 0.966 (0.962–0.970) | 0.962 | **0.962** (0.958–0.965) | 0.939 | **0.938** (0.934–0.943) |
  | degraded | 1 | 0.860 | 0.753 | 0.571 | 0.890 | 0.918 (0.910–0.925) | 0.906 | **0.934** (0.928–0.939) | 0.896 | **0.910** (0.904–0.916) |
  | degraded | 2 | 0.955 | 0.912 | 0.706 | 0.938 | 0.937 (0.931–0.943) | 0.949 | **0.948** (0.943–0.953) | 0.928 | **0.927** (0.921–0.933) |

- **Not final: most best settings are on a grid edge again** (sigma 0.5, the smallest here; low 80, the largest; low
  20 on the degraded input; sigma 2 at full resolution). The fix moved the optimum towards less smoothing and
  higher thresholds. The surface is flat near the top (eeye, 1/2, ridge, d = 2: 0.962 at sigma 0.5 / low 80, 0.961
  at sigma 1 / low 57), so the numbers should move little, but the grid has to include sigma 0 and low up to 160.
- **Against full-resolution Canny (A), eeye input:** E at 1/2 is +0.11 at d = 1 and level at d = 2 (0.962 against
  0.965); E at 1/4 is +0.09 at d = 1 and −0.03 at d = 2. Before the fix E at 1/2 was read as 0.02 below A at d = 2.
- **Line model against step only:** +0.01–0.03 F at d = 1 (precision: thin cables' two sides, 1–2 px off the
  centreline, are outside the cable's don't-care zone at d = 1 and count as false; the centreline does not), no
  difference at d = 2 (within 0.001 everywhere).
- **Cable recall, eeye, 1/2, d = 2, at the best-F setting:** ridge 0.53 / 0.70 / 0.81 / 0.88 / 0.96 / 0.96 for
  0.5 / 1 / 1.5 / 2 / 3 / 4 px; model 0.27 / 0.43 / 0.46 / 0.56 / 0.85 / 0.95; peak 0.49 / 0.64 / 0.75 / 0.81 / 0.87 /
  0.88; unrefined C at 1/2: 0.68 at 1 px, 0.86 at 2 px. At 1/4, ridge: 0.13 / 0.42 / 0.44 / 0.54 / 0.71 / 0.78.
- **Cable recall still depends on the setting far more than F does:** eeye, 1/2, ridge, d = 2: sigma 1 / low 40 has
  F 0.950 with cables 0.84 (1 px) and 0.94 (2 px); the best-F setting has 0.962 with 0.70 and 0.88. The selection
  rule does not see cables.
- **Model fit against the peak baseline:** +0.02–0.05 F everywhere (eeye, 1/2: 0.916 against 0.877 at d = 1, 0.962
  against 0.915 at d = 2); localization 0.26–0.27 against 0.29–0.31 px RMS.
- E on full-resolution Canny equals E at 1/2 within the intervals, as before.

## 2026-12-22: M2a after the fix, wider grid

- On udap2: `uv run image-enhance-vectors score-refine --set data/synth-dev --out runs/2026-12-22-m2a-fixed-grid2
  --sigmas 0,0.5,1,1.4,2 --lows 14,20,28,40,57,80,113,160 --measurements model,ridge,peak --workers 12`, with one BLAS
  thread per worker; commit `65cd759`, clean tree; 200 scenes, 70 min. Run folder copied to `runs/` here.
- **At 1/2 and 1/4 the best settings are now inside the grid** (one exception: degraded, 1/2, model, d = 1, at low
  14). eeye input: every number of the previous entry stands unchanged, at the same settings (sigma 0.5 / low 80,
  or sigma 1 / low 57). Degraded input, ridge: 1/2 0.937 (0.931–0.942) at d = 1 and 0.952 (0.947–0.957) at d = 2, at
  sigma 0 / low 28 (was 0.934 / 0.948); 1/4 0.914 (0.908–0.920) and 0.930 (0.924–0.935) (was 0.910 / 0.927).
- **E on full-resolution Canny is still on an edge:** eeye at sigma 2 (0.942 at d = 1 inside the grid at sigma 1.4;
  0.966 at d = 2 on the edge), degraded at low 14 (0.931 / 0.951, was 0.918 / 0.937). Full resolution wants more
  smoothing and a lower threshold than tried. Those numbers are lower bounds; the 1/2 and 1/4 ones are final for
  this data and code.
- Full resolution against 1/2, ridge: eeye 0.942 / 0.966 against 0.945 / 0.962; degraded 0.931 / 0.951 against
  0.937 / 0.952. Equal within the intervals; cost remains the only argument for downscaling.
- Cable recall, degraded, 1/2, ridge, d = 2, at the best-F setting: 0.49 / 0.72 / 0.74 / 0.80 / 0.88 / 0.96 for
  0.5 / 1 / 1.5 / 2 / 3 / 4 px. The eeye figures are those of the previous entry.

## 2026-12-22: M2a, time per stage

- On udap2 (Xeon w3-2435, idle, one process, one thread): `uv run image-enhance-vectors time-stages --set
  data/synth-dev --settings runs/2026-12-22-m2a-fixed-grid2/best.csv --out runs/2026-12-22-m2a-timing --input eeye
  --measurement ridge --d 2 --limit 20`; commit `89d4985`, clean tree; 20 scenes of 1280 x 720, 3 repeats, the
  smallest time per stage kept. Run folder copied to `runs/` here. eeye correction and scoring not timed.
- Median ms per frame over the scenes (Python and NumPy; a C port has other constants):

  | stage | full res | 1/2 | 1/4 |
  |---|---|---|---|
  | setting (sigma / low) | 2 / 28 | 0.5 / 80 | 0.5 / 80 |
  | control points | 2442 | 2206 | 1895 |
  | grey, downscale, smooth, Canny | 2.6 | 0.8 | 0.7 |
  | trace chains | 43.0 | 12.4 | 4.3 |
  | control points | 1.4 | 1.6 | 1.8 |
  | linear luma | 7.4 | 7.6 | 7.6 |
  | calibrate thresholds | 53.6 | 60.2 | 80.3 |
  | measure (3 passes, step and line) | 50.2 | 50.8 | 52.9 |
  | solve | 11.4 | 10.8 | 10.2 |
  | rasterize and the rest | 0.8 | 0.8 | 0.9 |
  | **total** | **172.6** | **145.9** | **156.9** |

- **Downscaling saves almost nothing with Canny.** It shortens detection (2.6 to 0.8 ms) and chain tracing (43 to
  12 to 4 ms, a Python loop over edge pixels); everything after that depends on the number of control points and
  the band width, not on the detector's resolution, and is 120–150 ms at every scale. 1/4 is slower than 1/2:
  the wider band (s + 1 px) makes calibration dearer.
- **The refinement is the cost, not the detector:** calibration and measurement are 100–130 ms of 145–170. Neither
  is real time as written (6–7 frames per second).
- Calibration (3000 random profiles, two band widths, two models) does not depend on the picture's edges and need
  not run on every frame of a video; measurement is about 7 µs per point, pass and model.
- With Canny as the detector there is now no argument left for downscaling: accuracy equal, cost equal. The argument
  returns only with a detector whose cost goes with the pixel count (the CNN, M3).

## 2026-12-23: M2b step 1, vectors per frame on video (no memory)

- On udap2: `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-21-m1-canny-thin/best.csv runs/2026-12-22-m2a-fixed-grid2/best.csv --out
  runs/2026-12-22-m2b-per-frame --workers 12`; commit `efc00e7`, clean tree; 20 clips of 300 frames, 39 min. Run
  folder copied to `runs/` here. Arm E: every frame detected, vectorized and refined from scratch (ridge), at the
  stills' settings; A and C rows equal `runs/2026-12-21-m0b-video-baseline-thin`.
- eeye input, over all frames (F; worst clip's F; blink; flicker):

  | arm | d = 1 | d = 2 |
  |---|---|---|
  | A, Canny full res | 0.901; 0.608; 0.028; 0.059 | 0.985; 0.953; 0.006; 0.047 |
  | C, Canny 1/2 | 0.812; 0.531; 0.117; 0.179 | 0.942; 0.810; 0.029; 0.179 |
  | E, full res | 0.961; 0.909; 0.033; 0.086 | 0.974; 0.920; 0.019; 0.084 |
  | E, 1/2 | 0.955; 0.906; 0.042; 0.097 | 0.968; 0.917; 0.031; 0.097 |
  | E, 1/4 | 0.929; 0.859; 0.055; 0.127 | 0.944; 0.877; 0.047; 0.127 |

- **Accuracy as on the stills:** E is +0.05–0.06 F over full-resolution Canny at d = 1 and 0.01–0.02 below it at
  d = 2; its worst clip is far better at d = 1 (0.91 against 0.61).
- **Per-frame vectors are less stable than full-resolution Canny:** flicker 0.084–0.097 against 0.047–0.059, blink
  0.019–0.042 against 0.006–0.028. They are about twice as stable as unrefined Canny at 1/2 (flicker 0.18). Whole
  chains appearing and vanishing between frames is the likely cause (not checked): a chain is kept or dropped as
  one piece, a raster edge loses single pixels.
- This is the number the tracker (step 2) has to beat: flicker below 0.05 and blink below 0.006–0.03 at no loss of F.
- Degraded input: the same picture (E 1/2: F 0.948 / 0.962, blink 0.050 / 0.038, flicker 0.106; A: 0.882 / 0.972,
  0.048 / 0.024, 0.054 / 0.050).

## 2026-12-23: M2b step 2, vectors carried between frames (arm T)

- On udap2: `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-21-m1-canny-thin/best.csv runs/2026-12-22-m2a-fixed-grid2/best.csv --out
  runs/2026-12-23-m2b-tracked --workers 12 --inputs eeye --scales 1,2 --track 1,5,10 --track-motion fit,true`;
  commit `4f2e929`, clean tree; 20 clips of 300 frames, 2 h. Run folder copied to `runs/` here. eeye input only,
  full resolution and 1/2. Arm T: arm E's setting, the detector only every K frames, in between the vectors are
  moved by the picture's motion (fitted from the vectors, or the true camera motion as a ceiling) and remeasured.
  A, C and E rows equal `runs/2026-12-22-m2b-per-frame`.
- Over all frames (F at d = 1 / d = 2; blink at d = 2; flicker; ms per frame, 12 workers running side by side):

  | arm | F | blink | flicker | ms |
  |---|---|---|---|---|
  | A, Canny full res | 0.901 / 0.985 | 0.006 | 0.047 | 3 |
  | E, 1/2, per frame | 0.955 / 0.968 | 0.031 | 0.097 | 222 |
  | T, 1/2, K = 1, fit | 0.958 / 0.969 | 0.006 | 0.018 | 472 |
  | T, 1/2, K = 5, fit | 0.960 / 0.971 | 0.007 | 0.015 | 162 |
  | T, 1/2, K = 5, true motion | 0.960 / 0.971 | 0.007 | 0.015 | 123 |
  | T, 1/2, K = 10, fit | 0.959 / 0.970 | 0.007 | 0.014 | 118 |
  | T, 1/2, K = 10, true motion | 0.959 / 0.970 | 0.007 | 0.014 | 82 |
  | E, full res, per frame | 0.961 / 0.974 | 0.019 | 0.084 | 260 |
  | T, full res, K = 5, fit | 0.953 / 0.964 | 0.008 | 0.021 | 190 |
  | T, full res, K = 5, true motion | 0.955 / 0.965 | 0.006 | 0.018 | 141 |

- **Stability: the tracker does what it was built for.** At 1/2, flicker falls from 0.097 to 0.015 (full-resolution
  Canny: 0.047) and blink from 0.031 to 0.007 (Canny: 0.006), with F unchanged or slightly up (+0.003–0.005).
- **Accuracy at 1/2 trades precision for recall:** P 0.982 to 0.968, R 0.955 to 0.974 (d = 2, K = 5). Cable recall
  at 1 px rises from 0.73 to 0.91 (K = 5; 0.84 at K = 10).
- **The precision loss sits in a few clips.** Per clip at 1/2, K = 5, d = 2 (P of E, P of T): c2000003 0.946, 0.872;
  c2000011 0.978, 0.924; c2000010 0.981, 0.933; c2000002 0.977, 0.953; c2000014 0.977, 0.954; the other fifteen
  lose at most 0.02. Cause not looked into. At full resolution the same clips lose more (c2000003: 0.905 to 0.785)
  and the tracked arm ends 0.01 F below the per-frame one.
- **The fitted motion is as good as the true one** at 1/2 (all scores equal to three decimals). At full resolution
  one clip differs (c2000003: F 0.835 fitted, 0.885 true). On this set the motion is exactly a similarity, which
  is the model fitted.
- **Cost:** K = 5 is 0.73 of the per-frame time and K = 10 0.53; K = 1 costs twice the per-frame arm (the detector
  and the tracker both run) and gains nothing. The motion fit alone is 36–50 ms per frame, a third of the tracked
  frame. All still far from real time (6–8 frames per second at K = 10).
- The two development clips (c2000000, c2000005) were among the easiest: F 0.985 there, 0.971 over all twenty.
- **Cause of the precision loss, looked into afterwards** (c2000003 frames 0–160 and c2000011 frames 0–100, 1/2,
  K = 5, fitted motion; scratch script, not in the repo): nearly all of the tracked arm's false points lie more
  than 8 px from any true edge, inside bright textured objects. They are the object's surface texture, which the
  picture contains and the truth does not list. The per-frame arm finds the same blobs in fewer frames and
  shorter pieces (c2000003, frame 150: 168 false pixels per frame, 606 tracked); the tracker keeps them once found
  (most are older than 5 frames and were measured in the current frame). A second, small source: a few pixels
  beside marine snow, where a vector born on a particle is carried by the scene's motion while the particle
  drifts. So the loss is mostly the scorer counting texture edges as false, and it grows with recall.

## 2026-12-23: M2b step 2 scored again, object interiors set aside

- Scorer change (commit `5b58642`): in `score-video`, an unmatched output pixel inside an object and farther than d
  from required truth is surface texture; it is not counted as false and is reported as `inside` (pixels per
  frame). `--count-interiors` gives the old counting. The stills' scorer is unchanged.
- On udap2: `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-21-m1-canny-thin/best.csv runs/2026-12-22-m2a-fixed-grid2/best.csv --out
  runs/2026-12-23-m2b-tracked-interiors --workers 12 --inputs eeye --scales 1,2 --track 5,10 --track-motion
  fit,true`; commit `5b58642`, clean tree; 20 clips of 300 frames, 58 min. Run folder copied to `runs/` here.
  Recall, blink and flicker equal `runs/2026-12-23-m2b-tracked` (the rule only moves unmatched output).
- eeye input, d = 2 (P; R; F; worst clip's F; blink; flicker; inside px per frame), and F at d = 1:

  | arm | d = 2 | F, d = 1 |
  |---|---|---|
  | A, Canny full res | 0.988; 0.987; 0.988; 0.962; 0.006; 0.047; 16 | 0.911 |
  | C, Canny 1/2 | 0.949; 0.941; 0.945; 0.812; 0.029; 0.179; 16 | 0.833 |
  | E, full res | 0.983; 0.970; 0.977; 0.922; 0.019; 0.084; 12 | 0.966 |
  | E, 1/2 | 0.984; 0.955; 0.969; 0.918; 0.031; 0.097; 6 | 0.960 |
  | T, full res, K = 5, fit | 0.973; 0.973; 0.973; 0.903; 0.008; 0.021; 46 | 0.965 |
  | T, 1/2, K = 5, fit | 0.978; 0.974; 0.976; 0.904; 0.007; 0.015; 24 | 0.969 |
  | T, 1/2, K = 10, fit | 0.979; 0.968; 0.973; 0.890; 0.007; 0.014; 19 | 0.967 |

- **Tracked vectors at 1/2 now lead per-frame vectors by 0.007–0.009 F** (0.976 against 0.969 at d = 2, 0.969
  against 0.960 at d = 1), with flicker a sixth and blink a quarter. Fitted and true motion still score the same
  at 1/2.
- **Texture was most of the precision gap, not all:** at 1/2 the tracked arm's P is 0.978 against 0.984 (it was
  0.968 against 0.982). The tracker shows four times the texture pixels of the per-frame arm (24 against 6 per
  frame). What the remaining 0.006 is has not been looked into (marine snow left behind is one known part).
- At full resolution the tracked arm is still 0.004 F below the per-frame one at d = 2 (P 0.973 against 0.983).
- Full-resolution Canny stays best at d = 2 (0.988) and worst at d = 1 among the full-resolution arms (0.911).
- Times are of commit `5b58642`, before the detector-frame cuts of `cd4ccb5`.

## 2026-12-23: M2b, time per stage of the tracked arm, and the detector frame's cost cut

- New command `time-track` (commit `3945dd6`): the tracked arm frame by frame, one thread, exclusive time per stage,
  apart for frames between detector runs and frames with one.
- **Before** (laptop under load, 2 clips of 60 frames, 1/2, K = 5; scratch output, not kept): a frame between
  detector runs 61 ms, a frame with a detector run 286 ms. The detector frame calibrated twice (61 ms each: the
  tracker's and the detector's refinement's own), and refined every detected chain in three passes before dropping
  what was tracked already (measure 59, solve 15, trace and control points 23 ms).
- **Four cuts:** (1) the detector's refinement takes the tracker's calibration; (2) a detected chain that is tracked
  from end to end is left after the first pass (both commit `cd4ccb5`); (3) the calibration runs every 30 frames,
  on the frame after a detector frame; (4) detected edge pixels within the band radius + 0.5 px of a tracked point
  are removed before tracing (`TrackParams.calibrate`, `mask_margin`). With (4) a new edge that runs within about
  3.5 px of a tracked one over its whole length is not born.
- **Accuracy unchanged** (laptop, c2000000 and c2000001, eeye, 1/2, old counting of interiors, d = 2; P / R / F;
  blink; flicker): K = 5 before 0.978 / 0.991 / 0.985; 0.002; 0.011, after all four 0.979 / 0.990 / 0.984; 0.002;
  0.011. K = 10: 0.980 / 0.989 / 0.984 before, 0.980 / 0.989 / 0.984 after. Cable recall at 1 px 0.84 and 0.64 both
  times.
- **After, on udap2 (idle):** `uv run image-enhance-vectors time-track --set data/synth-video-dev --settings
  runs/2026-12-22-m2a-fixed-grid2/best.csv --out runs/2026-12-23-m2b-track-timing --clips 6 --frames 150 --track
  5,10`; tree at `b52c464` plus cuts (3) and (4) uncommitted (`uncommitted.patch` in the run folder; they are the
  next commit); eeye input, 1/2, 894 frames, about 1800 control points. Mean ms per frame, K = 5:

  | stage | between detector runs | with a detector run |
  |---|---|---|
  | linear luma | 7.9 | 7.9 |
  | motion: measure | 14.5 | 14.3 |
  | motion: fit and rest | 1.8 | 1.8 |
  | grow chain ends | 4.5 | 4.2 |
  | measure | 13.9 | 13.6 |
  | solve | 3.7 | 3.6 |
  | calibrate (one frame in 30) | 2.1 | 0 |
  | detector: Canny, mask, merge | 0 | 3.6 |
  | detector: trace chains, control points | 0 | 10.5 |
  | detector: measure, solve | 0 | 7.3 |
  | the rest | 2.6 | 3.9 |
  | **total** | **50.9** | **70.7** |
  | worst frame | 139 | 105 |

  Over all frames: 54.7 ms at K = 5, 50.8 ms at K = 10 (18–20 frames per second, one thread, Python).
- **The detector frame is no longer the problem** (1.4 times a tracked frame; it was 4.7 times). The worst frame is
  now the calibration's (once a second, about 140 ms).
- **K hardly matters for cost any more** (54.7 against 50.8 ms), so it can be chosen for accuracy.
- What a tracked frame costs now: the two measurements (28 ms: the motion's on a third of the points costs as much
  as the points' own on all of them), linear luma (8), growing chain ends (4.5, a Python loop), solve (3.7).

## 2026-12-23: M2b, the cuts on all twenty clips; calibration spread, motion fitted once

- **Accuracy with the four cuts of the entry above**, on udap2: `uv run image-enhance-vectors score-video --set
  data/synth-video-dev --settings runs/2026-12-22-m2a-fixed-grid2/best.csv --out runs/2026-12-23-m2b-tracked-cuts
  --workers 12 --inputs eeye --scales 1,2 --arms E --track 5,10 --track-motion fit`; commit `ddc4e13`, clean tree;
  20 clips of 300 frames, 29 min. Run folder copied to `runs/` here. Against `runs/2026-12-23-m2b-tracked-interiors`
  (commit `5b58642`), eeye, fitted motion, d = 2 (P / R / F; worst clip's F; blink; flicker; ms, 12 workers):

  | arm | before the cuts | with the cuts |
  |---|---|---|
  | T, 1/2, K = 5 | 0.978 / 0.974 / 0.976; 0.904; 0.007; 0.015; 158 | 0.979 / 0.972 / 0.975; 0.898; 0.007; 0.014; 82 |
  | T, 1/2, K = 10 | 0.979 / 0.968 / 0.973; 0.890; 0.007; 0.014; 116 | 0.980 / 0.966 / 0.973; 0.890; 0.007; 0.013; 76 |
  | T, full res, K = 5 | 0.973 / 0.973 / 0.973; 0.903; 0.008; 0.021; 186 | 0.974 / 0.971 / 0.973; 0.898; 0.008; 0.019; 124 |
  | E, 1/2 (unchanged code) | 0.984 / 0.955 / 0.969; 0.918; 0.031; 0.097; 220 | the same; 219 |

  The cuts cost 0.002 recall and give 0.001 precision (the mask keeps some edges beside tracked ones from being
  born); F within 0.001; time per frame halved at K = 5.
- **Two more changes** (uncommitted when timed; `uncommitted.patch` in the timing run's folder): the calibration
  is taken one part per frame over five frames (noise level, four thresholds), and the motion is fitted again on a
  frame only while a round still moves a corner by more than 1 px (`TrackParams.motion_tol`; it was 0.02 px).
  Accuracy on c2000000 and c2000001 (laptop, old counting, d = 2) unchanged to three decimals at K = 5 and K = 10
  (0.979 / 0.990 / 0.984; blink 0.002; flicker 0.011). Not yet run on all twenty clips.
- **Time with all six, on udap2 (idle):** `uv run image-enhance-vectors time-track --set data/synth-video-dev
  --settings runs/2026-12-22-m2a-fixed-grid2/best.csv --out runs/2026-12-23-m2b-track-timing2 --clips 6 --frames
  150 --track 5,10`; the same clips and frames as `runs/2026-12-23-m2b-track-timing`. Mean ms per frame, 1/2:

  | | four cuts | all six |
  |---|---|---|
  | motion: measure | 14.5 | 6.5 |
  | frame between detector runs, K = 5 | 50.9 | 40.9 |
  | frame with a detector run, K = 5 | 70.7 | 63.2 |
  | all frames, K = 5 | 54.7 | 45.2 |
  | all frames, K = 10 | 50.8 | 41.3 |
  | worst frame, K = 5 / K = 10 | 139 / 140 | 107 / 87 |

- A tracked frame is now 41 ms: measure 13.6, linear luma 7.7, motion 7.3, grow 4.3, solve 3.7, the rest 4.3. From
  the first timing of the day (per-frame vectors, 146 ms at 1/2) that is a factor of 3.2 to 3.5, in Python, one
  thread.

## 2026-12-23: M3, two CNN candidates read, exported and timed on the Raspberry Pi 4

- **Read in full:** PiDiNet (arXiv:2108.07009) and TEED (arXiv:2308.06468). HED and DexiNed, also named in the
  plan, were not read and are dropped on size: 14.7 M and 35 M parameters as the two papers read report them.
- **What matters here.** PiDiNet: 73 K to 710 K parameters by variant, trained from scratch on BSDS500 and PASCAL
  VOC Context, whose labels are boundaries marked by people; its pixel-difference convolutions become plain ones
  for inference; no normalisation layers. Licence: MIT text under "just for research purpose, and commercial use
  should be contacted with authors first". TEED: 58 K parameters, trained on BIPED ("perceptual edges": as many
  edges as possible), MIT.
- **Export** (`scripts/export_cnn.py`; upstream code in `third_party/`, weights downloaded at pinned commits and
  hashes): one ONNX file per model and input size, all with the same interface (BGR 0..255 in, edge probability
  out, the network's preprocessing inside the graph). ONNX Runtime against PyTorch on a random input: at most 7e-6.
  Sidecars in `models/*.json`.
- **Latency on the Pi** (`scripts/time_onnx.py`, Raspberry Pi 4 Model B Rev 1.5, ONNX Runtime 1.31.1 from the Pi's
  existing `~/ortenv`, 10 warm-up and 60 measured runs each, idle machine; results in
  `runs/2026-12-23-cnn-timing-pi/`). Median ms (1 thread / 4 threads):

  | model | parameters | 320×180 | 640×360 |
  |---|---|---|---|
  | PiDiNet tiny-L | 77 K | 190 / 102 | 771 / 418 |
  | PiDiNet tiny | 88 K | 280 / 147 | 1132 / 591 |
  | PiDiNet small | 189 K | 477 / 231 | 1921 / 921 |
  | TEED (320×184) | 59 K | 244 / 135 | 977 / 547 |

  The 99th percentile is within 2 % of the median except where the board was hottest (TEED 640×360, 4 threads:
  611 ms, 83 °C at the end; `vcgencmd get_throttled` afterwards: 0x80000, the soft temperature limit was reached
  at some time since boot). No fan state recorded. Four threads give 1.9 times one.
- **None fits a frame (33 ms), at either size.** The fastest is 3 frames long at 320×180 on all four cores, 6
  frames on one core. A CNN can only be the detector that runs every several frames beside the tracker (plan,
  section 10, point 5), and at 640×360 it would report once or twice a second.
- **First look at the output** (one frame, c2000011 frame 100, eeye, 640×360; not a measurement): the PiDiNet
  variants mark none of the surface texture that Canny marks inside the bright object, and outline the faint grey
  object that Canny mostly misses; their lines are about 8 px wide and need thinning. TEED's lines are thin, its
  background sits at 0.44, not 0, it shows the faint object in pieces, and dotted artefacts on objects cut by the
  picture's edge.

## 2026-12-23: M3, PiDiNet tiny-L at 1/4 as the detector, first scores (threshold and thin)

- New: `detect.py` (Canny and exported ONNX networks behind one interface), the tracker takes any detector,
  `score-video --cnn NAME:THRESHOLD` adds arms D (the network's map upsampled and thinned), F (vectors per frame)
  and T (tracked). The network's probability is cut at the threshold and thinned by the chain tracer, nothing more.
- On udap2: `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-21-m1-canny-thin/best.csv runs/2026-12-22-m2a-fixed-grid2/best.csv --out
  runs/2026-12-23-m3-pidinet-preview --workers 12 --scales 2,4 --inputs eeye --arms C,E --track 5 --cnn
  pidinet-tiny-l:0.3 pidinet-tiny-l:0.5 pidinet-tiny-l:0.7 --cnn-scales 4`; tree at `20e2e49` plus the uncommitted
  detector code (`uncommitted.patch` in the run folder); 20 clips of 300 frames, 46 min. Run folder copied to
  `runs/` here. **Its `summary.md` and `summary.csv` are wrong for the network's rows:** the three thresholds
  were added up as one setting (the aggregation key had no threshold; fixed afterwards). The numbers below are
  from its `per_frame.csv`, aggregated again with the fix. The Canny rows were not affected.
- eeye input, d = 2 (P / R / F; blink; flicker; inside px per frame; cable recall at 1.5 px), F at d = 1:

  | arm | d = 2 | F, d = 1 |
  |---|---|---|
  | Canny 1/2, tracked (K = 5) | 0.979 / 0.971 / 0.975; 0.007; 0.014; 22; 0.98 | 0.968 |
  | Canny 1/4, raster (C) | 0.836 / 0.734 / 0.782; 0.061; 0.416; 142; 0.03 | 0.677 |
  | Canny 1/4, vectors per frame (E) | 0.985 / 0.919 / 0.951; 0.047; 0.127; 32; 0.31 | 0.941 |
  | Canny 1/4, tracked | 0.981 / 0.962 / 0.971; 0.007; 0.014; 44; 0.75 | 0.965 |
  | PiDiNet 1/4, raster (D), 0.7 | 0.461 / 0.401 / 0.429; 0.171; 0.426; 716; 0.07 | 0.266 |
  | PiDiNet 1/4, vectors per frame (F), 0.7 | 0.975 / 0.707 / 0.820; 0.100; 0.177; 31; 0.13 | 0.799 |
  | PiDiNet 1/4, tracked, 0.7 | 0.979 / 0.951 / 0.965; 0.008; 0.019; 58; 0.74 | 0.957 |
  | PiDiNet 1/4, tracked, 0.5 | 0.978 / 0.951 / 0.964; 0.008; 0.021; 87; 0.90 | 0.956 |
  | PiDiNet 1/4, tracked, 0.3 | 0.977 / 0.942 / 0.959; 0.008; 0.022; 115; 0.95 | 0.951 |

- **Tracking rescues 1/4 with Canny.** Tracked Canny at 1/4 is within 0.004 F of tracked Canny at 1/2 (0.971
  against 0.975), where per-frame vectors lose 0.018 and the raster 0.16. Thin cables are what 1/4 still costs:
  recall 0.75 at 1.5 px against 0.98.
- **PiDiNet used this way does not beat Canny at the same scale:** tracked, 0.965 against 0.971, flicker 0.019
  against 0.014, and more output inside objects, not less (58 to 115 px per frame against 44). Per frame it is far
  worse (recall 0.71 against 0.92), and its raster is useless (F 0.43).
- **Likely cause, not verified:** the network's lines are several pixels wide in its own input, so 20 to 30 px at
  full resolution after 1/4; the middle of a thresholded band is not reliably within the 5 px the refinement
  searches, and close edges merge into one band. The tracker hides most of it because an edge needs to be found
  only once. Non-maximum suppression of the probability, in place of threshold and thin, is the thing to try
  before judging the network.
- At a low threshold the network finds thin cables better than Canny at 1/4 (0.95 against 0.75 at 1.5 px), at
  the price of twice the output inside objects.
- The set has no distractors (plan, section 10, point 6): what a learned detector is for cannot show here yet.

## 2026-12-24: M3, PiDiNet tiny-L at 1/4 with non-maximum suppression

- New: `detect.ridge` keeps the crest of the network's probability (maximum across the line, direction from the
  second derivatives of the smoothed map) in place of everything above the threshold; `Onnx(..., nms=True)`,
  `score-video --cnn-nms`; those rows carry the detector name with `+nms`. On one frame (c2000011, frame 100) a
  band of 5731 px became 1002 px of one-pixel lines.
- On udap2: `uv run image-enhance-vectors score-video --set data/synth-video-dev --settings
  runs/2026-12-22-m2a-fixed-grid2/best.csv --out runs/2026-12-24-m3-pidinet-nms --workers 12 --scales 4 --inputs
  eeye --arms E --track 5 --cnn pidinet-tiny-l:0.3 pidinet-tiny-l:0.5 pidinet-tiny-l:0.7 --cnn-scales 4
  --cnn-nms`; tree at `3556d54` plus the uncommitted suppression code (`uncommitted.patch` in the run folder);
  20 clips of 300 frames, 34 min. Run folder copied to `runs/` here. Numbers from its `summary.md`.
- eeye input, 1/4, d = 2 (P / R / F; blink; flicker; inside px per frame; cable recall at 1 and 1.5 px), F at
  d = 1:

  | arm | d = 2 | F, d = 1 |
  |---|---|---|
  | Canny, vectors per frame (E) | 0.985 / 0.919 / 0.951; 0.047; 0.127; 32; 0.42, 0.31 | 0.941 |
  | Canny, tracked (K = 5) | 0.981 / 0.962 / 0.971; 0.007; 0.014; 44; 0.62, 0.75 | 0.965 |
  | PiDiNet + NMS, raster (D), 0.7 | 0.469 / 0.414 / 0.440; 0.171; 0.419; 661; 0.01, 0.07 | 0.278 |
  | PiDiNet + NMS, vectors per frame (F), 0.3 | 0.972 / 0.773 / 0.861; 0.097; 0.174; 29; 0.34, 0.36 | 0.841 |
  | PiDiNet + NMS, vectors per frame (F), 0.7 | 0.977 / 0.752 / 0.850; 0.097; 0.163; 26; 0.01, 0.12 | 0.832 |
  | PiDiNet + NMS, tracked, 0.3 | 0.981 / 0.946 / 0.963; 0.008; 0.015; 10; 0.93, 0.85 | 0.956 |
  | PiDiNet + NMS, tracked, 0.5 | 0.982 / 0.946 / 0.963; 0.008; 0.015; 7; 0.69, 0.79 | 0.956 |
  | PiDiNet + NMS, tracked, 0.7 | 0.982 / 0.942 / 0.961; 0.008; 0.015; 5; 0.51, 0.58 | 0.953 |

- **PiDiNet still does not beat Canny at the same scale:** tracked, 0.963 against 0.971, all of it recall (0.946
  against 0.962). The guess in the previous entry was wrong: suppression leaves the tracked F where threshold
  and thin had it (0.961 to 0.963 against 0.959 to 0.965), so wide bands were not what holds the network back.
  Why its recall is lower is not known.
- What suppression did change: vectors per frame 0.820 to 0.850 at 0.7 (recall 0.707 to 0.752), still far below
  Canny's 0.951; tracked flicker 0.019 to 0.022 down to 0.015, level with Canny; output inside objects 58 to 115
  down to 5 to 10 px per frame, a quarter of Canny's 44 or less. The raster is as useless as before (0.44).
- **Thin cables are where the network wins:** tracked at 0.3, recall 0.93 at 1 px and 0.85 at 1.5 px against
  Canny's 0.62 and 0.75, and 0.71 against 0.07 at 0.5 px, with precision unchanged. With suppression the low
  threshold no longer costs texture, so 0.3 is the threshold to use.
- Cost stands as timed: 102 ms per frame for the network alone on the Pi 4 at this size with four threads.
- The set has no distractors, as before.

## 2026-12-31: gate 2, sharpeners on real dev video, first run (lines found fresh on every frame)

- The plan was redirected (docs/PLAN.md, section 11): the picture is redrawn sharper along lines. New: `redraw.py`
  (grid warp toward edge points with the displacement of Krylov, Nasonova, Nasonov 2014, read in full; lines fitted
  to a network's probability by a weighted smoothing spline and linked across gaps), `gate_real.py` and the
  `gate-real` command (methods compared on stretches of real dev video; resumable by stretch; refuses sequences
  that are not development), `warp_error.py` (flow warping error, vendored from uie_bench).
- On udap2: `uv run image-enhance-vectors gate-real --pieces` harbour 01 at 1000, 2500, 4000; harbour 04 at 500,
  2000, 3500; archaeological 06 at 500, 1500, 2500 `--frames 300 --workers 6 --samples --ref-model pidinet-tiny-l
  --methods` (13, below) `--out runs/2026-12-31-gate2-real`; commit `9da3aaa`, clean tree; 2,700 frames, 16 min.
  Run folder copied to `runs/` here. The exact command is in its `provenance.json`.
- There is no edge truth on this video: nothing here says whether a sharpened edge is real.
- Ratios to eeye alone, all nine stretches. Width: the step's height over its steepest slope at reference points
  (strong Canny pixels of the eeye frame; points of the network's lines), below 1 is sharper. Flicker: flow warping
  error. Matches: ORB matches consistent with one fundamental matrix, 1 and 20 frames apart.

  | method | width at Canny | width at lines | flicker | matches, 1 | matches, 20 | ms |
  |---|---|---|---|---|---|---|
  | unsharp, sigma 2, amount 0.25 | 0.896 | 0.854 | 1.44 | 1.064 | 1.095 | 6 |
  | unsharp, 0.5 | 0.815 | 0.750 | 1.96 | 1.095 | 1.088 | 6 |
  | unsharp, 1 | 0.700 | 0.610 | 3.26 | 1.118 | 1.113 | 6 |
  | warp to raw Canny (low 40), strength 0.5 | 0.820 | 0.921 | 1.13 | 0.891 | 0.898 | 26 |
  | warp to raw Canny (low 40), 0.99 | 0.762 | 0.881 | 1.30 | 0.703 | 0.688 | 26 |
  | warp to raw Canny (low 80), 0.5 | 0.826 | 0.956 | 1.06 | 0.933 | 0.944 | 24 |
  | warp to raw Canny (low 80), 0.99 | 0.778 | 0.934 | 1.14 | 0.853 | 0.846 | 24 |
  | warp to raw Canny (low 40), blur 3, 0.99 | 0.689 | 0.847 | 1.51 | 0.589 | 0.556 | 26 |
  | warp to lines, network 1/1, 0.5 | 0.838 | 0.916 | 1.05 | 0.935 | 0.914 | 127 |
  | warp to lines, network 1/1, 0.99 | 0.739 | 0.828 | 1.14 | 0.854 | 0.805 | 128 |
  | warp to lines, network 1/2, 0.5 | 0.949 | 0.956 | 1.04 | 0.956 | 0.923 | 122 |
  | warp to lines, network 1/2, 0.99 | 0.879 | 0.888 | 1.12 | 0.889 | 0.832 | 83 |
  | warp to lines, network 1/2, blur 3, 0.99 | 0.841 | 0.861 | 1.21 | 0.822 | 0.747 | 83 |

- **At about the same width at the Canny points (0.82 to 0.84):** unsharp 0.5 flickers 1.96 times eeye and gains
  matches (1.09); the warp to raw Canny flickers 1.13 and loses them (0.89); the warp to fitted lines flickers 1.05
  and loses fewer (0.93). The order is the same on each of the three sequences.
- **Both warps are much steadier than unsharp masking and both cost feature matches, which unsharp masking gains.**
  Hypothesis 2's "does not hurt matching" fails for lines found fresh on every frame.
- **Fitted lines against raw Canny: a small margin** (flicker 1.05 against 1.13, matches 0.93 against 0.89 at
  equal width), not a result to rest on.
- **Faults of this run's measures, fixed afterwards:** the overshoot columns of its summary are meaningless (the
  mean of a ratio whose denominator can be near zero; values in the hundreds). The width is biased by grain: the
  median width under eeye is 1.7 px at the Canny points, which is the steepest slope of single noisy profiles, so a
  method that amplifies grain (unsharp masking) reads as narrower than it is. Both are recomputed in the next run
  (profiles averaged along the edge; overshoot relative to eeye's step).
- By eye (harbour 01, frames 1000 to 1299, six-panel video and stills, not kept): the warp to raw Canny breaks
  seabed texture into flat cells; the warp to fitted lines gives the objects clean outlines and leaves the rest,
  but the lines change every frame (patches snap sharp and soft), the outline looks cut out against its soft
  surroundings, and lines lying on streaks pinch hairline creases. `steady.py` (lines tracked through the video,
  each point pulling by the step measured under it, fades over five frames) was written for the first and third.

## 2026-12-31: gate 2, second run: lines tracked through the video, measures repaired

- New since the first run: `steady.py` and the method `steady:MODEL:S:K:SIGMA:STRENGTH` (lines tracked between
  frames, the network every K frames, each point pulling by the step measured under it, fades over five frames);
  width read from profiles averaged over five parallel ones along the edge; overshoot as the excess over eeye's own,
  as a share of eeye's step; the network's response within 6 px of the picture's border ignored.
- On udap2: the same nine stretches and options as the first run, 14 methods, `--out
  runs/2026-12-31-gate2-real-steady`; commit `dce3a7f`, clean tree; 2,700 frames, 26 min. Run folder copied to
  `runs/` here; numbers from its `summary.md`.
- Ratios to eeye alone (width below 1 is sharper; overshoot is a share of the step, 0 for eeye):

  | method | width at Canny | width at lines | overshoot at lines | flicker | matches, 1 | matches, 20 | ms |
  |---|---|---|---|---|---|---|---|
  | unsharp, 0.25 | 0.902 | 0.876 | 0.086 | 1.44 | 1.064 | 1.092 | 5 |
  | unsharp, 0.5 | 0.826 | 0.784 | 0.174 | 1.96 | 1.095 | 1.088 | 5 |
  | unsharp, 1 | 0.717 | 0.649 | 0.354 | 3.26 | 1.118 | 1.113 | 5 |
  | warp to raw Canny (low 40), 0.5 | 0.826 | 0.898 | -0.010 | 1.13 | 0.891 | 0.898 | 26 |
  | warp to raw Canny (low 40), 0.99 | 0.788 | 0.850 | -0.057 | 1.30 | 0.703 | 0.688 | 26 |
  | warp to raw Canny (low 80), 0.99 | 0.797 | 0.933 | -0.030 | 1.14 | 0.853 | 0.847 | 24 |
  | lines fresh each frame, 1/1, 0.5 | 0.922 | 0.871 | -0.013 | 1.05 | 0.935 | 0.915 | 124 |
  | lines fresh each frame, 1/1, 0.99 | 0.841 | 0.767 | -0.043 | 1.14 | 0.854 | 0.812 | 126 |
  | lines fresh each frame, 1/2, 0.99 | 0.889 | 0.847 | -0.019 | 1.12 | 0.889 | 0.835 | 121 |
  | tracked, 1/1, every frame, 0.5 | 0.889 | 0.869 | -0.008 | 1.007 | 0.986 | 0.954 | 222 |
  | tracked, 1/1, every frame, 0.99 | 0.843 | 0.792 | -0.027 | 1.033 | 0.954 | 0.882 | 222 |
  | tracked, 1/1, every 5th frame, 0.99 | 0.832 | 0.788 | -0.032 | 1.051 | 0.934 | 0.842 | 170 |
  | tracked, 1/2, every frame, 0.99 | 0.873 | 0.857 | -0.012 | 1.020 | 0.969 | 0.914 | 161 |
  | tracked, 1/2, every 5th frame, 0.99 | 0.848 | 0.825 | -0.024 | 1.039 | 0.945 | 0.870 | 147 |

- **At about the same width at the lines (0.77 to 0.79):** unsharp 0.5 flickers 1.96 and gains matches (1.10) with
  an overshoot of 0.17 of the step; lines fresh each frame flicker 1.14 and keep 0.85 of the matches; tracked lines
  flicker 1.03 and keep 0.95; with the network every 5th frame 1.05 and 0.93. The same order holds on each of the
  three sequences (tracked, every frame: flicker 1.01 to 1.07, matches 0.93 to 0.98).
- **Tracking removes most of the flicker and most of the loss of matches, and the detector on every 5th frame costs
  little.** The loss of matches is not gone: 0.95 between neighbouring frames, 0.88 across 20, where unsharp
  masking gains. Hypothesis 2's "does not hurt matching" still fails, by less.
- **Against the warp to raw Canny the margin is wide** (flicker 1.03 against 1.30, matches 0.95 against 0.70 at
  strength 0.99), where lines found fresh each frame had only a small one.
- **No warp adds overshoot** (slightly negative: the profiles' excursions shrink); unsharp masking adds 0.09 to
  0.35 of the step. With grain averaged out of the width, unsharp masking's widths hardly moved (0.83 against 0.82
  at the Canny points for amount 0.5): the first run's caution about grain was right in principle and small in
  effect.
- **Steadiness says nothing about correctness** (plan, section 11): a tracker holds a wrong line as steadily as a
  right one, and there is no edge truth here.
- The tracked methods hold two to three times as many lines as a frame's own detection gives (harbour 01: 156
  against 60): tracks are born from the uncovered stretches of detected lines and are not joined, so one edge is
  several short tracks. Not looked at further.
- Time per frame is Python on one udap2 core, 147 to 222 ms for the tracked methods against a 50 ms target on the
  Pi 4; nothing has been done for speed.
- By eye (harbour 01, frames 1000 to 1299, stills from a six-panel video, not kept): the outline of an object stays
  in place over consecutive frames; a first version that fitted each line again on every frame let lines shrink
  into rounded copies beside their edge (fixed before this run, with a test).

## 2027-01-01: gate 2, third run: where the matches go, line finders, joined tracks, strength

- **Where the matches go** (harbour 01, frames 1000 to 1119, tracked redraw at strength 0.99, a scratch script, not
  kept): 15 % of the picture is within 6 px of a line that pulls, and 48 % of ORB's 1000 keypoints are there.
  Inliers between neighbouring frames fall from 320 to 298 near lines (7 %) and from 334 to 331 elsewhere (1 to
  2 %). Of eeye's keypoints, 58 % are found again at the same place in the redrawn frame near lines, 93 % elsewhere.
  The share of ratio-test matches that fit one fundamental matrix hardly moves (0.941 against 0.948 over the
  second run): matches are fewer, not wrong. Letting a point's weight follow the measured one over three frames
  (so the pull cannot change abruptly) changed nothing (match rate near lines 0.612 before, 0.613 after). The
  cause is the warp itself: it alters the patches around edges, which is where feature points are.
- New in the code: `steady.py` with fades and support per point, newly detected stretches joined to the end of the
  line they continue, weights following the measurement slowly; `redraw.LineParams.finder` ("hysteresis",
  "single", "dynamic": one threshold per frame at the mean crest probability, after AddCanny).
- On udap2: the same nine stretches and options as before, 11 methods, `--out runs/2027-01-01-gate2-real-joined`;
  tree at `5ae5930` plus the uncommitted changes above (`uncommitted.patch` in the run folder; committed
  afterwards without change); 2,700 frames, 30 min. Run folder copied to `runs/` here.
- Ratios to eeye alone, network at 1/1 unless said:

  | method | width at lines | flicker | matches, 1 | matches, 20 | lines per frame |
  |---|---|---|---|---|---|
  | unsharp, 0.5 | 0.784 | 1.96 | 1.095 | 1.088 | |
  | lines fresh each frame, hysteresis | 0.767 | 1.140 | 0.854 | 0.812 | 57 |
  | lines fresh each frame, single threshold | 0.754 | 1.127 | 0.858 | 0.803 | 62 |
  | lines fresh each frame, threshold per frame | 0.736 | 1.152 | 0.831 | 0.792 | 91 |
  | tracked, strength 0.25 | 0.924 | 0.998 | 0.999 | 0.983 | 81 |
  | tracked, 0.5 | 0.870 | 1.008 | 0.981 | 0.976 | 81 |
  | tracked, 0.75 | 0.827 | 1.022 | 0.964 | 0.904 | 81 |
  | tracked, 0.99 | 0.793 | 1.038 | 0.950 | 0.866 | 81 |
  | tracked, 0.99, threshold per frame | 0.789 | 1.035 | 0.949 | 0.858 | 107 |
  | tracked, 0.99, network every 5th frame | 0.788 | 1.051 | 0.932 | 0.837 | 125 |
  | tracked, 0.99, network at 1/2 every 5th frame | 0.829 | 1.038 | 0.944 | 0.869 | 106 |

- **Strength is a dial between sharpening and matches.** At 0.25 edges are 8 % narrower with no added flicker and
  no lost matches; at 0.5, 13 % narrower for 2 %; at 0.99, 21 % narrower for 5 % (13 % across 20 frames). Unsharp
  masking at the width of 0.99 flickers 1.96 times eeye and gains matches. Hypothesis 2 is to be restated as this
  trade, not as "does not hurt matching".
- **The line finders make no difference worth having.** A single threshold is level with hysteresis on the
  per-frame method (flicker 1.127 against 1.140), the per-frame threshold is slightly worse and finds more lines;
  on the tracked method the finder does not matter. AddCanny's diagnosis of hysteresis does not carry over to a
  network's probability here. Hysteresis stays.
- **Joining:** the tracked methods now hold 81 lines per frame against the detector's 57 (second run: two to three
  times the detector's). Scores against the second run at the same setting: flicker 1.038 against 1.033, matches
  0.950 against 0.954 at one frame and 0.866 against 0.882 at twenty: level, slightly worse at twenty frames,
  cause not looked at. Time per frame rose from 222 to 241 ms on one udap2 core.
- **UAOC cannot be used:** the repository its paper names (github.com/yiwangtz/UAOC) holds an empty README and
  nothing else (looked at 2027-01-01). Edge truth has to come from the second synthetic set.

## 2027-01-01: gate 4, second synthetic set (seabed, dev) and the redraw scored against truth, first run

- **The set.** `synth-video --profile seabed`, 20 dev clips (seeds 4000000 to 4000019) of 300 frames at 640×512
  and 20 fps, made on udap2 from the clean tree `4a50e65` into `data/synth-seabed-dev` (1.1 GB, 2 m 45 s; on
  udap2 only). Texture on ground and objects, sand ripples, blur 1.2 to 3.0 px, caustics on 70 % of clips, snow,
  parallax, and a sharp reference per frame. Truth holds object outlines only: ripples, texture and caustics are
  not in it.
- **How close to real.** Gradient magnitudes of four seabed clips (median 1.6 to 1.9, 90th centile 3.5 to 4.7,
  99th 10 to 14.6) lie between AQUALOC harbour 01 (2.85, 6.92, 13.37) and harbour 04 (0.96, 2.07, 4.6). Texture
  strength is realistic; the content is still coloured shapes with clear outlines. The set cannot stand in for
  real footage on the choice of detector.
- **The scorer.** `score-redraw` (`score_redraw.py`): precision and recall of the lines the redraw pulls toward
  against truth (d = 2 px), the held, non-pulling lines apart, error against the eeye-corrected sharp reference,
  Canny edges of the output against those of the reference within 1.5 px (the idea of an edge precision and
  recall is ERQA's, read by a subagent only; this is not their implementation and is not to be called ERQA),
  width and offset of the steepest slope at true edge points, flow warping error.
- On udap2: `score-redraw --set data/synth-seabed-dev --workers 8 --samples`, 10 methods,
  `--out runs/2027-01-01-seabed-redraw`; tree at `4a50e65` plus the uncommitted scorer (`uncommitted.patch` in
  the run folder; committed afterwards without change as `55c408a`); 6,000 frames, 28 min, 2.8 GB per worker.
  Run folder copied to `runs/` here.
- Width of the sharp reference at true edges 1.41 px. Network at 1/1 unless said; "err" and "flicker" are ratios
  to eeye alone:

  | method | line P | line R | false line px | width, px | offset, px | edge P | edge R | err | flicker |
  |---|---|---|---|---|---|---|---|---|---|
  | eeye alone | | | | 4.23 | 0.883 | 0.753 | 0.446 | 1.000 | 1.000 |
  | unsharp, 0.5 | | | | 3.55 | 0.968 | 0.570 | 0.629 | 1.219 | 2.086 |
  | unsharp, 1.0 | | | | 3.06 | 1.038 | 0.377 | 0.762 | 1.474 | 3.578 |
  | raw-Canny warp (40, 0.99) | 0.220 | 0.920 | 4301 | 2.57 | 0.683 | 0.732 | 0.463 | 1.012 | 1.113 |
  | lines fresh each frame, 0.99 | 0.559 | 0.758 | 791 | 2.09 | 0.985 | 0.690 | 0.423 | 1.014 | 1.041 |
  | tracked, 0.25 | 0.592 | 0.915 | 833 | 3.24 | 0.700 | 0.763 | 0.455 | 0.989 | 0.992 |
  | tracked, 0.5 | 0.592 | 0.915 | 833 | 2.73 | 0.674 | 0.760 | 0.458 | 0.986 | 0.995 |
  | tracked, 0.99 | 0.592 | 0.915 | 833 | 2.14 | 0.647 | 0.746 | 0.458 | 0.989 | 1.010 |
  | tracked, 0.99, network every 5th frame | 0.347 | 0.917 | 2284 | 2.13 | 0.658 | 0.722 | 0.471 | 0.994 | 1.009 |
  | tracked, 0.99, network at 1/2 every 5th | 0.369 | 0.897 | 2025 | 2.16 | 0.669 | 0.730 | 0.465 | 0.993 | 1.009 |

- **The tracked redraw sharpens without inventing edges, on this set.** At 0.99 the width at true edges halves
  (4.23 to 2.14 px, still wider than the reference), the offset from the true edge falls (0.88 to 0.65 px), the
  share of output edges present in the reference stays at eeye's (0.746 against 0.753), the error against the
  reference is slightly below eeye's and flicker is level.
- **Unsharp masking invents edges.** At 1.0, 38 % of its edges are in the reference, its error is 1.47 times
  eeye's and its flicker 3.6 times.
- **Tracking beats lines found fresh each frame:** recall 0.92 against 0.76, offset 0.65 against 0.99 px.
- **Rejection works:** of the lines held but not pulled toward, 4 % are on true edges.
- **Open, 1:** about 40 % of the pulling line pixels are off a true outline even with the network on every frame.
  Lines on ripples or texture count as false though they exist in the reference; how much of the 40 % that is
  has not been measured.
- **Open, 2:** with the network on every 5th frame line precision falls from 0.59 to 0.35 and false line pixels
  rise from 833 to 2,284 per frame, while the picture measures hardly move. Cause unknown (suspects: the looser
  keep rule between detector frames; objects with parallax leaving the one whole-frame motion). To be diagnosed
  before anything else, since the claim rests on this setting.

## 2027-01-01: gate 4, why the tracker drew more wrong lines with the network on every 5th frame, and the repair

- **Diagnosis** (`runs/2027-01-01-seabed-diag-false-lines`, the one-off script is in the folder; same 20 clips,
  tree `454901a`, 9 min): every point the tracked redraw pulls toward, put in a class against truth (on a strong
  true edge within 2 px; excused; on texture inside an object; beside a true edge, 2 to 6 px; far), with the
  network run on every frame as a test of whether it would confirm the point. Points per frame:

  | | network every frame | every 5th |
  |---|---|---|
  | on a true edge | 672 | 689 |
  | beside | 79 | 101 |
  | far | 328 | 991 |
  | far, not confirmed by the network on that frame | 75 | 761 |
  | far, share older than 25 frames | 0.42 | 0.77 |

- **Cause: the keep rule.** On a detector frame an unconfirmed point lost one step of its fade; on each frame
  between it gained one whenever a step was measured under it. With the network on every 5th frame that is one
  down and four up: a line the network saw once on texture never went. Not parallax (points beside an edge
  hardly rise; under 0.5 % of them are next to an object with parallax), not drift between detector frames (the
  counts are flat over the five frames of a cycle), not caustics (the off-truth share per clip runs from 0.03 to
  0.76 with no relation to caustic amplitude).
- **The 40 % off truth with the network on every frame is mostly the network's:** 77 % of the far points are
  confirmed by it on that frame. Only a quarter of the far points have a Canny edge (1.0, 40) of the sharp
  reference within 1.5 px, so "they are ripples that exist" is not supported; most sit on weak steps of the
  background texture.
- **Repair** (`steady.SteadyParams.confirmed`, on by default): each point remembers whether the network confirmed
  it when it last ran; between detector frames only those points are supported. Test added; 224 pass.
- **Rerun** (`runs/2027-01-01-seabed-redraw-confirmed`, tree `454901a` plus the uncommitted repair, patch in the
  folder; then the diagnosis again, `runs/2027-01-01-seabed-diag-false-lines-confirmed`). Strength 0.99; before
  the repair in brackets:

  | method | line P | line R | false line px | held P | edge P | err | width, px | offset, px | flicker |
  |---|---|---|---|---|---|---|---|---|---|
  | tracked, network every frame | 0.592 | 0.915 | 833 | 0.042 | 0.746 | 0.989 | 2.14 | 0.647 | 1.010 |
  | every 5th | 0.596 (0.347) | 0.901 (0.917) | 808 (2284) | 0.068 | 0.743 (0.722) | 0.989 | 2.12 | 0.652 | 1.009 |
  | at 1/2, every 5th | 0.626 (0.369) | 0.843 (0.897) | 667 (2025) | 0.243 | 0.748 (0.730) | 0.990 | 2.19 | 0.675 | 1.008 |

  Far points per frame at every 5th: 347 (991), of them not confirmed on that frame 162 (761).
- **The network on every 5th frame now matches every frame** on every measure (recall 1.4 points lower). This is
  the setting the claim rests on; on this set the claim holds.
- **At half size the repair costs recall:** 0.843 against 0.897 before, and a quarter of the held, non-pulling
  line pixels are now on true edges (0.243; 0.002 before): true lines the half-size network misses on one run
  fade until the next. A softer rule (fade only after two missed runs) is the thing to try if half size is
  needed for speed.

## 2027-01-01: the repaired keep rule on real video (gate 2, fourth run), and a softer rule tried and not taken

- **Real video** (`runs/2027-01-01-gate2-real-confirmed`, clean tree `88fbda1`, the nine AQUALOC dev stretches of
  the earlier runs, 2,700 frames, 16 min with 6 workers). Ratios to eeye alone, strength 0.99; the third run
  (old keep rule) in brackets. The rows with the network on every frame are identical to the third run, as they
  must be: the repair only acts between detector frames.

  | method | width at lines | flicker | matches, 1 | matches, 20 | share of picture changed | ms |
  |---|---|---|---|---|---|---|
  | tracked, network every frame | 0.793 | 1.038 | 0.950 | 0.866 | 0.41 | 266 |
  | every 5th | 0.795 (0.788) | 1.034 (1.051) | 0.956 (0.932) | 0.858 (0.837) | 0.43 (0.74) | 148 |
  | at 1/2, every 5th | 0.853 (0.829) | 1.021 (1.038) | 0.976 (0.944) | 0.903 (0.869) | 0.32 (0.67) | 130 |

- **On real video too, the network on every 5th frame now equals every frame:** same sharpening, flicker and
  matches, at 148 ms against 266 on one udap2 core. The picture area it changes fell from 0.74 to 0.43, the
  every-frame value: the old rule was pulling toward lines the network had stopped seeing.
- **Half size sharpens less** (0.853 against 0.795) and costs fewer matches; it saves 18 ms.
- **A softer rule** (`steady.SteadyParams.misses`, spec field `:mN`: a point loses support only after N detector
  runs in a row fail to confirm it; default 1, which is the repair as it stands). Seabed dev set,
  `runs/2027-01-01-seabed-redraw-misses`, tree `88fbda1` plus the uncommitted rule (patch in the folder):

  | method | line P | line R | F | false line px | held P |
  |---|---|---|---|---|---|
  | at 1/2, every 5th, N = 1 | 0.626 | 0.843 | 0.718 | 667 | 0.243 |
  | N = 2 | 0.578 | 0.863 | 0.692 | 834 | 0.160 |
  | N = 3 | 0.544 | 0.873 | 0.670 | 966 | 0.114 |
  | at 1/1, every 5th, N = 1 | 0.596 | 0.901 | 0.717 | 808 | 0.068 |
  | N = 2 | 0.543 | 0.907 | 0.694 | 1010 | 0.052 |

  Picture measures do not move (edge P 0.742 to 0.748, err 0.990, width, offset, flicker level).
- **Not taken.** Each allowed miss buys 1 to 2 points of recall for 4 to 5 of precision. The default stays 1; the
  option stays in the code, off. No real-video run was made with it.

## 2027-01-01: gate 5, where the time goes: the tracked redraw stage by stage on the Raspberry Pi 4

- **How:** `time-redraw` (`time_redraw.py`): the pipeline of `steady:...` as gate-real runs it, a clock around each
  stage, times exclusive, 10 frames of warm-up. AQUALOC harbour 01 (dev), frames 1000 to 1299, 640×512,
  strength 0.99, PiDiNet tiny-L. Clean tree `4d499f9` everywhere. Pi: Raspberry Pi 4 Model B Rev 1.5, ONNX Runtime
  1.32.0, OpenCV 5.1.0, 48 °C at the start, 75 °C after the 4-thread run, `get_throttled` 0x80000 before and after
  (the soft temperature limit was reached at some time since boot; no fan state recorded). udap2: Xeon w3-2435,
  one thread, `nice -n 19`. Runs: `runs/2027-01-01-time-redraw-pi4-t4`, `-pi4-t1`, `-udap2-t1`.
- **eeye itself is not the problem:** 1.1 ms per frame on the Pi with 4 threads, 3.2 ms with one (its own figure;
  udap2 0.6 ms).
- **Mean ms per frame, the whole redraw after eeye** (target 50):

  | network | every | Pi 4, 4 threads | Pi 4, 1 thread | udap2, 1 thread |
  |---|---|---|---|---|
  | 1/1 | 1 | 2022 | 2587 | 321 |
  | 1/1 | 5 | 860 | 981 | 140 |
  | 1/2 | 5 | 546 | 586 | 93 |
  | 1/2 | 10 | 467 | 495 | 83 |

- **Pi 4, 4 threads, network at 1/2 every 10th frame, by stage** (ms; 43 lines and 1,086 points on average):

  | stage | detector frames | frames between | mean |
  |---|---|---|---|
  | detector | 141 | | 14 |
  | lines (ridge, trace, fit, link) | 106 | | 11 |
  | track: motion | 30 | 32 | 31 |
  | track: measure | 157 | 115 | 120 |
  | track: doubles | 8 | 9 | 9 |
  | track: rest (support, births, joins, fades) | 284 | 27 | 53 |
  | canvas | 24 | 18 | 18 |
  | warp | 213 | 211 | 211 |
  | total | 961 | 412 | 467 |

- **The network is not what stands in the way.** At 1/2 every 10th frame it is 14 ms of 467. The frames between
  detector runs cost 412 ms, 8 times the budget: the warp 211, the profile measurement 115, the rest of the
  tracker about 90.
- **The Pi is 5 to 6 times slower than a udap2 core on these stages** (warp 211 against 47, measure 120 against
  15, network at 1/2 141 against 21 with 4 threads), and threads hardly help outside the network (467 against
  495).
- **At 1/1 the network takes 564 ms with 4 threads** (1,146 with one): two runs a second at most, on all cores.
- **Found on the way:** the line fitting spends 37 ms (1/2) to 194 ms (1/1) of a detector frame on bridges
  (`link`), which the tracked redraw does not use; and a detector frame spends 284 ms in the tracker's own
  bookkeeping for new lines. Both are Python loops.
- **What 20 frames per second would need:** the warp and the measurement each cut about tenfold, the detector
  frame's work moved off the frame's path (another core, results arriving late), and the tracker's bookkeeping
  in native code. Hypothesis 4 fails as the code stands, by a factor of 9 at the cheapest setting measured.
- **Inside the two big stages** (one-off script kept in `runs/2027-01-01-time-redraw-pi4-parts/`; Pi 4, network at
  1/2 every 10th frame, 110 frames; the copy of the warp it times gives the same picture as the package's, checked
  on every frame). The warp, ms per frame with 4 threads (1 thread the same but the last line, 18):

  | step | ms |
  |---|---|
  | distance transform with labels over the whole picture on the 3× grid | 108 |
  | table of nearest edge points | 31 |
  | picking pixel centres and looking up the nearest point | 16 |
  | direction to the edge | 16 |
  | displacement | 12 |
  | map arrays | 7 |
  | remap (cubic, colour) | 5 |

  The warp moves 9.7 % of the picture's pixels; everything before the remap is computed for all of them, and on a
  grid nine times as large. The measurement is 108 calls per frame of 24 points each at 1.26 ms a call (53 µs a
  point): it is the cost of calling about 25 array routines on short arrays, not of the arithmetic.
- **So the factor of ten is there to be had** without changing what is computed: the warp only in the band around
  the lines (nearest line point found from the line points directly, no whole-picture transform), and the
  measurement for all points in one pass. Neither has been written.

## 2027-01-01: gate 5, the warp only near the lines and the measurement in one pass, same output: 467 to 224 ms on the Pi 4

Two changes in Python that do not change what is computed, then the timing of the entry above repeated on the Pi
4 (harbour 01 frames 1000 to 1299, 290 counted; runs `2027-01-01-time-redraw-pi4-band-t4` and `-t1`, made from
`e424019` with the changes uncommitted, the patch kept in each run folder).

- **Warp** (`redraw.warp_to_edges`; the first version is kept as `warp_to_edges_whole`): the picture is cut into
  tiles of 32 pixels, the distance transform runs only on the rectangles of tiles that have an edge point within
  reach (each with a margin of 23 fine-grid pixels), the arithmetic runs only for the pixels within 3 sigma, and
  only those are resampled.
- **Measurement** (`steady.measure_all`): all lines laid end to end, each with its end values repeated 8 times to
  either side, so that each filter along the line is called once per frame and not once per line. The tracker
  measures all its lines at once (twice a frame), and all new stretches at once on detector frames.
- **Same output, checked:** the new warp against the first on 120 harbour 01 frames at five tile sizes (600
  pictures), every pixel equal; the tracker's state (positions, weights, fades of every line) after each of 120
  frames with the detector on every frame, every 5th and every 10th, every number equal to the old code's. Tests
  hold both (random canvases at four sizes and three grid factors; random lines down to two points). On the Pi the
  mean number of lines and points is the same as in the first timing (43 lines, 1,086 points at 1/2 every 10).

Mean ms per frame after eeye, Pi 4, before and after (budget 50):

| network | 4 threads, before | after | 1 thread, before | after |
|---|---|---|---|---|
| 1/1 every 5 | 860 | 538 | 981 | 666 |
| 1/2 every 5 | 546 | 286 | 586 | 327 |
| 1/2 every 10 | 467 | 224 | 495 | 251 |

The cheapest setting (1/2 every 10, 4 threads), by stage, before and after (mean over all frames):

| stage | before | after |
|---|---|---|
| detector and line fitting | 25 | 25 |
| track: motion | 31 | 29 |
| track: measure | 120 | 14 |
| track: doubles | 9 | 9 |
| track: rest | 53 | 38 |
| canvas | 18 | 19 |
| warp | 211 | 89 |
| total | 467 | 224 |

- **The measurement is 8 times cheaper** (120 to 14 ms), as the call count said it would be.
- **The warp is 2.4 times cheaper, not ten.** Of its 89 ms the distance transform is still 56 (profile in
  `runs/2027-01-01-time-redraw-pi4-band-parts/`): the tiles that have a line within reach are about half of the
  fine grid once their margins are counted (30 rectangles a frame), and that routine cannot be told to stop
  at a distance. The rest is 27 ms of array indexing; the resampling itself is under 1 ms. Keeping the picture
  identical to the distance-transform version caps the gain about here; the claim in the entry above that the
  tenfold is to be had "without changing what is computed" holds for the measurement and not for the warp.
- **A frame between detector runs now costs 170 ms** (was 412): warp 88, motion 29, canvas 19, measure 12, tracker
  rest 12, doubles 9. A detector frame costs 710 (was 961), of which the tracker's bookkeeping for new lines 269.
- **Still 4.5 times over the budget at the cheapest setting.** What is left, in order of size: the warp's nearest
  line point (to be found from the line points themselves on the picture's own grid, which changes the output
  slightly and so needs the scorers rerun); the motion estimate; drawing the canvas segment by segment; the
  detector frame's work, which has to leave the frame's path.

## 2027-01-01: gate 5, the warp from the line points themselves (`:direct`): 224 to 149 ms on the Pi 4, output not the same, not yet scored

`redraw.warp_to_lines` takes the tracked lines as points and needs no canvas: a distance transform on the
picture's own grid names the line point nearest each pixel, the four segments around that point are tried, and the
nearest point on them is found exactly. It is an option, the last field `:direct` of the `steady` spec and
`--direct` of `time-redraw`; the default is unchanged.

- **Time, Pi 4, 4 threads, 1/2 every 10** (run `2027-01-01-time-redraw-pi4-direct-t4`, made from `b8c09f5` with
  the change uncommitted, patch in the run folder): canvas and warp together 38 ms (were 19 + 89), a frame between
  detector runs 97 ms (170), the mean 149 ms (224); at 1/2 every 5 the mean is 206 (286). Of the 38 the distance
  transform is about 12 and the rest is array arithmetic on the band's pixels.
- **The picture is not the same**, unlike the two changes of the entry above. On 120 harbour 01 frames the mean
  absolute difference from the canvas warp is 0.12 grey levels, where the warp itself changes the picture by 0.56;
  1.3 % of pixels differ by more than 2 levels, all along the lines; the share of pixels moved is the same (8.3 %).
  One cause is known: the canvas holds a line to the nearest third of a pixel, so its line can sit a sixth of a
  pixel from the tracked one (7 grey levels on a 120-level step blurred by 2.5, in the test); the direct warp uses
  the line where it is. On a line that lies on the canvas's grid the two agree to 2 levels (tested).
- **Not known:** whether the scores move. The seabed set (line and edge precision, width, offset) and real video
  (width, flicker, matches) have to be rerun with `:direct` beside the default before it can replace it.
- **What is left at the cheapest setting** (149 ms, 3 times the budget): on a frame between detector runs, warp 38,
  motion 25, measure 12, tracker rest 12, doubles 9; a detector frame costs 622, of which the tracker's bookkeeping
  for new lines is 265 and the network 142.

## 2027-01-01: the warp from line points (`:direct`) scored beside the default: no worse on the seabed set or on real video, a little sharper and steadier

Runs `2027-01-01-seabed-redraw-direct` (seabed dev, 20 clips, 6,000 frames) and `2027-01-01-gate2-real-direct`
(AQUALOC dev: harbour 01 and 04, archaeological 06, nine stretches of 300 frames), both from clean `69f1111` on
udap2, each with the default warp and `:direct` at three detector settings. The tracker is the same in both, so
the line scores cannot differ and do not; the default rows repeat the earlier runs' numbers.

Seabed (ratios to eeye where marked ×; default, then direct):

| network | edge P | edge R | err × | width × | offset px | flicker × |
|---|---|---|---|---|---|---|
| 1/1 every frame | 0.746, 0.745 | 0.458, 0.459 | 0.989, 0.989 | 0.505, 0.485 | 0.647, 0.647 | 1.010, 1.009 |
| 1/1 every 5th | 0.743, 0.742 | 0.459, 0.459 | 0.989, 0.989 | 0.501, 0.481 | 0.652, 0.651 | 1.009, 1.007 |
| 1/2 every 5th | 0.748, 0.747 | 0.455, 0.455 | 0.990, 0.990 | 0.517, 0.496 | 0.675, 0.673 | 1.008, 1.006 |

Real video (default, then direct):

| network | width at lines × | width at canny × | flicker × | matches 1 apart × | 5 apart × | 20 apart × |
|---|---|---|---|---|---|---|
| 1/1 every frame | 0.793, 0.783 | 0.850, 0.842 | 1.038, 1.033 | 0.950, 0.956 | 0.910, 0.910 | 0.866, 0.867 |
| 1/1 every 5th | 0.795, 0.786 | 0.840, 0.832 | 1.034, 1.028 | 0.956, 0.967 | 0.892, 0.900 | 0.859, 0.859 |
| 1/2 every 5th | 0.853, 0.846 | 0.870, 0.864 | 1.021, 1.017 | 0.976, 0.981 | 0.921, 0.925 | 0.903, 0.890 |

- **Edges are a little narrower with the direct warp** at every setting on both sets (seabed 0.50 to 0.48 of eeye's
  width; real 1 point), **flicker is a little lower** at every setting on both, and the error against the sharp
  reference, the edge recall and the edge offset are unchanged.
- **Against it:** edge precision on the seabed set is 0.001 lower at every setting, and matches 20 frames apart at
  1/2 every 5th fall from 0.903 to 0.890 while every other match figure is equal or higher. Neither has an error
  bar here; the second is the only figure that moves the wrong way by more than a point.
- **Read:** the direct warp can replace the canvas warp for the tracked redraw without a loss that these scores
  see.
- **Made the default the same day (user's decision):** a `steady` spec now warps from the line points unless it
  ends in `:canvas`, and `time-redraw` does unless given `--canvas`. Every run before this entry used the canvas
  warp under a spec with no such field; to repeat one, add `:canvas`. To watch on the held-out run: matches 20
  frames apart.

## 2027-01-01: gate 3 and 5, the detector's lines handed over late: what the delay costs, and how late they are on the Pi 4

**Built.** `steady.Steady.step(gray, detected, age)`: lines fitted to a frame `age` frames back are carried to the
current frame by the similarities fitted since (kept for `remember` frames) and then used as before; a tracked
point that was outside the picture in the detector's frame is neither confirmed nor missed by that run. The spec
field `:dN` hands every result over N frames late (fixed, so runs repeat); without it nothing changes (the tracker's
state on 120 harbour 01 frames is number for number what it was). Bridges are no longer computed for the tracked
redraw (it never used them). `time-redraw --live` runs the detector in a process of its own with frames due at 20
a second. On the way, the loop that joins new stretches to line ends became array operations, same output.

**Scores with a fixed delay** (runs `2027-01-01-seabed-redraw-late`, `2027-01-01-gate2-real-late`; udap2, from
`542e8fb` with the changes above uncommitted, patch in each run folder; network at 1/2, direct warp; the row 1/2
every 5th on time repeats the earlier run's numbers).

Seabed dev, 20 clips:

| detector | delay | line P | line R | false px | held P | edge P | err × | width × | offset px | flicker × |
|---|---|---|---|---|---|---|---|---|---|---|
| every 10th | 0 | 0.658 | 0.820 | 563 | 0.311 | 0.747 | 0.990 | 0.497 | 0.679 | 1.005 |
| every 10th | 5 | 0.661 | 0.777 | 527 | 0.337 | 0.748 | 0.990 | 0.524 | 0.682 | 1.004 |
| every 10th | 10 | 0.660 | 0.722 | 493 | 0.368 | 0.748 | 0.991 | 0.555 | 0.691 | 1.004 |
| every 5th | 0 | 0.626 | 0.843 | 667 | 0.243 | 0.747 | 0.990 | 0.496 | 0.673 | 1.006 |
| every 5th | 5 | 0.633 | 0.797 | 613 | 0.233 | 0.748 | 0.990 | 0.524 | 0.686 | 1.005 |

AQUALOC dev, nine stretches:

| detector | delay | width at lines × | width at canny × | flicker × | matches 1 apart × | 5 apart × | 20 apart × | changed |
|---|---|---|---|---|---|---|---|---|
| every 10th | 0 | 0.848 | 0.865 | 1.013 | 0.980 | 0.935 | 0.893 | 0.31 |
| every 10th | 5 | 0.863 | 0.878 | 1.011 | 0.981 | 0.931 | 0.896 | 0.28 |
| every 10th | 10 | 0.881 | 0.890 | 1.010 | 0.982 | 0.935 | 0.892 | 0.25 |
| every 5th | 0 | 0.846 | 0.864 | 1.017 | 0.981 | 0.925 | 0.890 | 0.32 |
| every 5th | 5 | 0.864 | 0.876 | 1.014 | 0.979 | 0.925 | 0.905 | 0.29 |

- **Delay costs coverage and nothing else.** Each frame of delay takes about 1 point of line recall on the seabed
  set (0.820, 0.777, 0.722 at 0, 5, 10) and with it some sharpening (width 0.497, 0.524, 0.555 of eeye's; on real
  video 0.848, 0.863, 0.881). Line precision, edge precision, the error against the sharp reference, flicker and
  matches do not get worse: late lines are fewer, not wrong.
- **Part of the loss is the clips' start:** with a delay of N nothing is drawn for the first N frames of a
  300-frame clip and the fade-in follows, 2 to 5 % of the frames at N = 5 to 10. How much of the rest is the strip
  at the leading border and how much lines carried off their edges has not been separated.
- **The detector every 10th frame on time is as good as every 5th** on real video (width 0.848 against 0.846,
  flicker lower, matches equal or higher) and a little lower in recall on the seabed set (0.820 against 0.843)
  with higher precision (0.658 against 0.626). Every 10th had not been scored before.

**How late on the Pi 4** (`time-redraw --live`, harbour 01 frames 1000 to 1299, network at 1/2 in its own process
on 3 threads, the frame path on 1; runs `2027-01-01-time-redraw-pi4-live` before the join loop was rewritten and
`-live2` after):

| detector restarted | frame path, ms (mean, 95th) | frames a second reached | results a second | turnaround, ms (mean, 95th) |
|---|---|---|---|---|
| as soon as free | 191, 326 | 5.2 | 1.9 | 367, 414 |
| 10 frames or more after its last start | 134, 197 | 7.4 | 0.7 | 345, 442 |

- **A result is about 350 ms old when the tracker gets it: 7 frames at 20 a second.** The scores to read for the
  Pi are therefore between the delay 5 and delay 10 rows: on the seabed set line recall about 0.76 and width about
  0.54 of eeye's, against 0.82 and 0.50 on time.
- **The frame path is 134 ms with the detector working beside it** (97 to 107 alone, serial run): the two compete
  for the cores. 7.4 frames a second reached, not 20; at that rate the results were 3 frames old.
- **Serial timing after the join loop** (run `2027-01-01-time-redraw-pi4-attach-t4`, 1/2 every 10, 4 threads): the
  tracker's bookkeeping on a detector frame 65 ms (was 265), a detector frame 395 (was 622), the mean 136 (was 149).
- **Where this leaves the 20 frames a second:** the detector no longer stands in the frame's way; what does is the
  frame path itself, 2 to 3 times the budget in Python (warp 38, motion 25, measure 12, tracker 21, and the
  hand-over on the frames that have one).

## 2027-01-01: gate 5, native port step 1: the warp in C, 38 to 11 ms on the Pi 4, scores unchanged

`native/redraw.c` (`make -C native` builds `native/build/libredraw.so`; loaded through ctypes by `native.py`):
`redraw_warp_to_lines` visits, for each line segment, the pixels within 3 sigma, keeps the nearest segment per
pixel and resamples those pixels with cubic convolution. No distance transform. One thread, no -ffast-math, no
fused multiply-add. `redraw.warp_to_lines(..., impl)` runs it or the Python arithmetic; the environment variable
IEV_NATIVE chooses (1 C, 0 Python, unset: C if built) and every run's provenance now records the choice and the
library's hash.

- **Against the Python warp,** 120 harbour 01 frames: 99.5 % of the moved pixels within one grey level, 0.4 % more
  than two apart (the C version tries every segment within reach, the Python one the four around the nearest line
  point), 0.016 % of the picture moved by one and not the other.
- **Time, Pi 4, 1/2 every 10** (runs `2027-01-01-time-redraw-pi4-cwarp-t4` and `-cwarp-live`, library built on
  the Pi, from `440cb81` with the change uncommitted): the warp 10.9 ms (Python 38), a frame between detector runs
  77 ms (97 to 107), the mean 105 (136). Live, detector in its own process on 3 threads: the frame path 103 ms
  mean, 163 at the 95th centile (134, 197), 9.7 frames a second reached (7.4), results 303 ms old (345).
  The warp was estimated at 2 to 4 ms before it was written; how the 10.9 split between the C call and the Python
  around it has not been measured.
- **Scores** (runs `2027-01-01-seabed-redraw-cwarp`, `2027-01-01-gate2-real-cwarp`, udap2, IEV_NATIVE=1; the
  Python warp's numbers from the entry above in brackets where they differ):

  | set | detector, delay | line P | line R | edge P | err × | width × | offset px | flicker × |
  |---|---|---|---|---|---|---|---|---|
  | seabed | every 10th, 0 | 0.658 | 0.820 | 0.747 | 0.990 | 0.497 | 0.678 (0.679) | 1.005 |
  | seabed | every 10th, 5 | 0.661 | 0.777 | 0.748 | 0.990 | 0.524 | 0.682 | 1.004 |
  | seabed | every 5th, 0 | 0.626 | 0.843 | 0.747 | 0.990 | 0.496 | 0.673 | 1.006 |

  | set | detector, delay | width at lines × | flicker × | matches 1 apart × | 5 apart × | 20 apart × |
  |---|---|---|---|---|---|---|
  | real | every 10th, 0 | 0.848 | 1.012 (1.013) | 0.980 | 0.941 (0.935) | 0.898 (0.893) |
  | real | every 10th, 5 | 0.864 (0.863) | 1.011 | 0.983 (0.981) | 0.934 (0.931) | 0.891 (0.896) |
  | real | every 5th, 0 | 0.846 | 1.016 (1.017) | 0.982 (0.981) | 0.926 (0.925) | 0.891 (0.890) |

- **Read:** no score moves by more than the match figures move between two runs of nearly the same picture (up to
  0.006). The C warp stands in for the Python one.
- **Left on the frame path, Pi, ms:** motion 32, measure 12, tracker 21, warp 11.

## 2027-01-01: gate 5, native port step 2: the measurement in C, scores unchanged; and what the motion estimate is made of

`redraw_measure` in `native/redraw.c` does what `steady.measure_all` does, in the same steps: normals, profiles
across the line (bilinear, as OpenCV 5's remap: positions are not rounded to 1/32 pixel there, checked against
5.1.0), the mean over neighbouring points, the step under each point, the smoothing along the line.
`steady.measure_all(..., impl)` runs it or the Python arithmetic, chosen as for the warp.

- **Against the Python measurement,** 120 harbour 01 frames, 156,000 points: normals equal to 1e-12, weights to
  2e-5, offsets to 2e-5 at the 99.9th centile; a few offsets differ by up to 2 pixels, where two slopes equal to
  rounding change places (mean difference 0.0002 pixels).
- **Time, Pi 4, 1/2 every 10** (runs `2027-01-01-time-redraw-pi4-cmeasure-t4`, `-cmeasure-live`; from `46ca558`
  with the change uncommitted): the measurement on a frame between detector runs 4.3 ms (12.2), such a frame 69 ms
  (77), the mean 97 (105). Live: the frame path 94 ms mean, 152 at the 95th centile (103, 163), 10.5 frames a
  second (9.7).
- **Scores** (runs `2027-01-01-seabed-redraw-cmeasure`, `2027-01-01-gate2-real-cmeasure`; udap2, IEV_NATIVE=1,
  both the warp and the measurement in C): every figure of the three settings is within 0.001 of the entry above,
  but held-line precision on the seabed set (0.316, 0.334, 0.241 against 0.311, 0.337, 0.243) and one match figure
  (5 apart, every 5th: 0.927 against 0.926).
- **The motion estimate on the Pi, one thread** (script and output in `runs/2027-01-01-motion-parts-pi4/`; 150
  harbour 01 frames; not scored, nothing changed in the package): as now 34.5 ms, of which finding corners 17.8,
  following them 16.0, the fit 0.7. Fewer corners saves little (150 corners: 27.7). On the picture at half size
  (300 corners, window 11, 2 levels) it is 9.2 ms and the fitted motion differs from the present one by 0.15 pixels
  at the picture's corners (median; 0.37 at the 95th centile, 0.56 at most).
- **Left on a frame between detector runs, Pi, ms:** motion 32, tracker bookkeeping 21, warp 11, measure 4.

## 2027-01-01: gate 5, the motion between frames fitted at half size (`:motion2`): a frame between detector runs 48.5 ms on the Pi 4, scores nearly unchanged

`steady.SteadyParams.motion_scale` (spec field `:motionN`, `time-redraw --motion-scale N`): the corners are found
and followed on the picture at 1/N (window and pyramid shrunk with it) and the fitted similarity is carried back
to full-size pixel indices. The default stays 1.

**Time, Pi 4, 1/2 every 10, warp and measurement in C** (runs `2027-01-01-time-redraw-pi4-motion2-t4`,
`-motion2-live`; from `0af33e2` with the change uncommitted; full-size motion in brackets):

- serial, 4 threads: motion 10.1 ms (32.2), a frame between detector runs 48.5 ms (68.9), 72.9 at the 95th
  centile, the mean 77.4 (97.3), a detector frame 337 (353);
- live, detector in its own process on 3 threads: the frame path 62 ms mean, 119 at the 95th centile (94, 152),
  59 % of frames over 50 ms (all), 16.0 frames a second reached (10.5), results 275 ms and 5 to 7 frames old.

**Scores** (runs `2027-01-01-seabed-redraw-motion2`, `2027-01-01-gate2-real-motion2`; udap2, IEV_NATIVE=1; the
full-size rows repeat the entry above):

| set | delay | motion | line P | line R | held P | width × | offset px | flicker × |
|---|---|---|---|---|---|---|---|---|
| seabed | 0 | full | 0.658 | 0.821 | 0.316 | 0.497 | 0.679 | 1.005 |
| seabed | 0 | half | 0.658 | 0.822 | 0.335 | 0.494 | 0.673 | 1.003 |
| seabed | 5 | full | 0.661 | 0.777 | 0.334 | 0.525 | 0.681 | 1.004 |
| seabed | 5 | half | 0.659 | 0.777 | 0.333 | 0.520 | 0.688 | 1.003 |
| seabed | 10 | half | 0.648 | 0.710 | 0.407 | 0.558 | 0.696 | 1.003 |

| set | delay | motion | width at lines × | flicker × | matches 1 apart × | 5 apart × | 20 apart × |
|---|---|---|---|---|---|---|---|
| real | 0 | full | 0.848 | 1.012 | 0.980 | 0.940 | 0.898 |
| real | 0 | half | 0.850 | 1.013 | 0.981 | 0.955 | 0.886 |
| real | 5 | full | 0.864 | 1.011 | 0.983 | 0.933 | 0.891 |
| real | 5 | half | 0.869 | 1.011 | 0.983 | 0.930 | 0.886 |
| real | 10 | half | 0.886 | 1.010 | 0.985 | 0.938 | 0.886 |

- **On time, half-size motion costs nothing these scores see** but matches 20 frames apart (0.886 against 0.898;
  5 apart go the other way, 0.955 against 0.940).
- **With late results it costs a little:** at a delay of 5 the real-video width is 0.869 against 0.864 and the
  seabed offset 0.688 against 0.681; at 10 (against the Python-warp run of the delay entry, full-size motion:
  P 0.660, R 0.722, real width 0.881) line precision is 0.648, recall 0.710, real width 0.886. Lines carried over
  more frames gather more of the motion's error.
- **Matches 20 apart are 0.886 in every half-size row**, 0.5 to 1.2 points under the full-size rows. No error
  bar; to watch on the held-out run.
- **Where the 20 frames a second stand on the Pi 4:** a frame between detector runs fits the budget alone (48.5
  ms) and not with the detector working beside it (62 ms mean); the frames where a result is handed over take
  about 120 ms. Left on the frame path, ms: tracker bookkeeping 23, warp 11, motion 10, measure 4.

## 2027-01-01: gate 5, what is left in the tracker on the Pi 4, measured before its port is designed

Measurements only (nothing in the package changed). Pi 4, harbour 01 frames 1000 on, 1/2 every 10, warp and
measurement in C, motion at half size.

- **The tracker's step by profile** (`runs/2027-01-01-tracker-parts-pi4/`, one thread; the profiler inflates the
  Python parts, so shares and not milliseconds): on a frame between detector runs the motion estimate is OpenCV's
  two calls (corners, following), the measurement two C calls, and the rest is loops over the lines in Python:
  dropping doubles (one `polylines` and one look-up per line, about 50 lines) and the step's own per-line
  trimming, support and fading. On a detector frame the additions are, in order: resampling each detected line and
  stretch (113 calls), the join to line ends (52 calls), the two distance transforms over the whole picture that
  say what is near a line, and the measurement of stretches shorter than 5 points, which still goes the Python way.
- **The detector's threads hardly matter to the frame path** (live runs `2027-01-01-time-redraw-pi4-motion2-live`,
  `-live-d2`, `-live-d1`): with 3, 2, 1 threads for the detector's process the frame path is 62, 60, 59 ms mean
  (119, 118, 119 at the 95th centile) and the results are 275, 304, 404 ms old. So the live frame path's 60 ms
  against 48.5 for a serial frame between detector runs is not the two fighting for cores: it is the frames where
  a result is handed over (about 120 ms, one in ten) pulling the mean up.

## 2027-01-01: gate 5, native port step 4a: the tracker's bookkeeping on all lines at once, same numbers: 19.9 frames a second live on the Pi 4

`steady.Steady(together=True)`, the default: within a step the lines are laid end to end in one set of arrays, and
cutting at the picture's border, the pull, the weight, the doubles look-up and (on frames without detector lines)
support, fade and cutting faded ends are done on all of them at once. The mean along each line is
`redraw_mean_along` in C (scipy's running sum, the same to the last bit; tested). `together=False` is the tracker
line by line as before, kept as the reference. The detector frames' second half is still line by line (step 4b).

- **Same numbers:** the tracker's state after each of 120 harbour 01 frames, detector every frame, every 5th,
  every 10th, is equal number for number to the state recorded before the change, with the Python arithmetic and
  with the C library; and `together` against line by line frame by frame likewise. A test holds the two together
  on a scene with lines coming, going and doubling.
- **Time, Pi 4, 1/2 every 10, warp and measurement in C, motion at half size** (runs
  `2027-01-01-time-redraw-pi4-together-t4`, `-together-live`; from `dfafe44` with the change uncommitted; the
  entry before last in brackets):
  - serial: a frame between detector runs 32.4 ms, 43.7 at the 95th centile (48.5, 72.9); the tracker's own part
    of it 6.9 ms (23); the mean 63.6 (77.4); a detector frame 344 (337);
  - live, detector in its own process on 3 threads: the frame path 46.6 ms mean (62), 112 at the 95th centile
    (119), 22 % of frames over 50 ms (59 %), **19.9 frames a second reached** (16.0), results 276 ms and 6 to 8
    frames old.
- **What is still over:** the frames where a result is handed over (one in ten at this setting), about 110 ms.
  That is step 4b.

## 2027-01-01: gate 5, native port step 4b: the hand-over of detector lines on all lines at once and in C: a hand-over frame 116 to 52 ms live on the Pi 4

On a frame where detector lines are handed over, `steady.Steady._hand_over` now works on the lines laid end to end
(support from the detected lines, misses, fade: array operations), and three parts are C in `native/redraw.c`:
`redraw_free_stretches` (the detected lines resampled, the stretches no tracked line covers cut out and resampled),
`redraw_join` (which line end each new stretch joins, or a new line; each line is then put together once), and
`redraw_measure` now also takes lines under 5 points (the new stretches that short were measured in Python, one by
one). The two distance transforms stay OpenCV's. `_support_and_fade` (line by line) is kept as the reference.
Resampling was not moved into the detector's process as first planned: late lines are carried by the motion
before they are resampled, so doing it earlier would change the numbers, and in C it costs next to nothing.

- **Same numbers, but for the short stretches' weights:** with the Python arithmetic the tracker's state after each
  of 120 harbour 01 frames (detector every frame, every 5th, every 10th) is equal number for number to the state
  recorded before 4a. With the C library, against the state recorded before this step: the same lines, the same
  point positions and the same fades in every frame; weights differ by at most 1.5e-5 (the short stretches, now
  measured in C, which agrees with Python to rounding). The resampling and the joins in C give the Python numbers
  to the last bit (tested; a test holds `_hand_over` and the line-by-line path together with late lines, pieces
  that join, and `misses` 1 and 2). No scoring rerun: nothing a score sees has moved.
- **Time, Pi 4, 1/2 every 10, warp and measurement in C, motion at half size** (runs
  `2027-01-01-time-redraw-pi4-handover2-t4`, `-handover2-live`, from `e823410` with the change uncommitted;
  `-handover-*` are the same before the short stretches went to C; step 4a in brackets):
  - serial: on a detector frame the tracker's measurement 4.6 ms (22.7 before the short stretches went to C) and
    its rest 22.1; a frame between detector runs 32.2 ms (32.4);
  - live, detector in its own process on 3 threads: the frame path 39.3 ms mean (46.6), 54.6 at the 95th centile
    (112), 14 % of frames over 50 ms (22 %), 20.0 frames a second reached, results 282 ms and 6 to 7 frames old;
  - of those, the 29 frames with a hand-over: 51.8 ms mean, 71 at most (115.7, 184); the other frames 37.9 ms
    mean, 53 at the 95th centile, 10 % over 50 ms (unchanged: 38.9, 53, 13 %).
- **What is still over:** one ordinary frame in ten runs past 50 ms with the detector working beside it (32 ms
  alone), and a hand-over frame is at 52. In the hand-over the two distance transforms are about 10 ms (step 4c).

## 2027-01-01: gate 5, native port step 4c: nearness to a line by geometry (`:geo`): a hand-over frame 52 to 40 ms on the Pi 4, about 2 points of line recall lost on the seabed dev set; not the default

`steady.SteadyParams.nearness = "geometry"` (spec field `:geo`, `time-redraw --nearness geometry`; default "map"):
where detector lines are handed over, "within `near` of a line" is the distance from the point to the lines'
segments (`steady.near_lines`; in C `redraw_near_points` and `redraw_free_stretches_geo`, segments sorted into
8-pixel cells, the same answers as the Python reference, tested) and not a look-up in a distance transform of the
lines drawn on the picture. The two are not the same at the threshold: the map measures between pixel centres
with OpenCV's 3 x 3 approximation, the geometry is exact.

**Time, Pi 4, 1/2 every 10, half-size motion** (runs `2027-01-01-time-redraw-pi4-geo-t4`, `-geo-live`, from
`614cbf0` with the change uncommitted; maps, step 4b, in brackets):

- serial: the tracker's rest on a detector frame 9.5 ms (22.1);
- live: the 29 frames with a hand-over 39.7 ms mean, 59.5 at most (51.8, 71); the other frames 37.9 (37.9); all
  frames 38.1 mean, 54.2 at the 95th centile, 11 % over 50 ms (39.3, 54.6, 14 %); 20.0 frames a second both.

**Scores** (runs `2027-01-01-seabed-redraw-geo`, `2027-01-01-gate2-real-geo`; udap2, IEV_NATIVE=1, dev data):

| set | delay | nearness | line P | line R | held P | width × | offset px | flicker × |
|---|---|---|---|---|---|---|---|---|
| seabed | 0 | map | 0.658 | 0.822 | 0.335 | 0.494 | 0.673 | 1.003 |
| seabed | 0 | geometry | 0.654 | 0.803 | 0.414 | 0.498 | 0.678 | 1.004 |
| seabed | 5 | map | 0.659 | 0.777 | 0.333 | 0.520 | 0.688 | 1.003 |
| seabed | 5 | geometry | 0.654 | 0.757 | 0.411 | 0.525 | 0.692 | 1.003 |
| seabed | 10 | map | 0.648 | 0.710 | 0.407 | 0.558 | 0.696 | 1.003 |
| seabed | 10 | geometry | 0.644 | 0.691 | 0.454 | 0.566 | 0.699 | 1.003 |

| set | delay | nearness | width at lines × | flicker × | matches 1 apart × | 5 apart × | 20 apart × |
|---|---|---|---|---|---|---|---|
| real | 0 | map | 0.850 | 1.013 | 0.981 | 0.955 | 0.905 |
| real | 0 | geometry | 0.852 | 1.013 | 0.981 | 0.936 | 0.905 |
| real | 5 | map | 0.869 | 1.011 | 0.983 | 0.930 | 0.886 |
| real | 5 | geometry | 0.869 | 1.011 | 0.983 | 0.926 | 0.882 |
| real | 10 | map | 0.886 | 1.010 | 0.985 | 0.938 | 0.886 |
| real | 10 | geometry | 0.888 | 1.010 | 0.982 | 0.935 | 0.887 |

- **Geometry is a little stricter and loses coverage on the seabed set:** line recall 2 points lower at every
  delay, precision 0.4 lower, edges 0.004 to 0.008 wider; held precision higher (0.08 on time). On real video
  the width is 0 to 0.002 wider and nothing else moves beyond the noise below.
- **The map rows repeat the half-size-motion entry** (same settings, hand-over now in C) in every column but
  one: matches 20 apart on time are 0.905 here and were 0.886 there, with weights differing by 1e-5 at most. So
  that column moves by 0.02 on nothing; the 0.886 "in every half-size row" of the earlier entry was not a finding.
  Matches 5 apart (0.955 against 0.936 here) are likely no steadier.
- **Not made the default.** It takes 12 ms off one frame in ten and does not change the frames a second reached.

## 2027-01-01: gate 5, half-size motion is the default; on the Pi 4 giving the frame path its own core changes nothing: the slow frames are the ones during the network's run

**Default changed:** `steady.SteadyParams.motion_scale` is 2 (was 1), a steady spec without `:motionN` means 2
(`:motion1` is full size), `time-redraw --motion-scale` defaults to 2. Every run up to and including
`2027-01-01-gate2-real-geo` and `2027-01-01-time-redraw-pi4-geo-*` was made with 1 unless its spec or command
said otherwise. Scored in the entries above (half against full: the same on time, a little wider with late results).

**Pinning** (`time-redraw --live --pin FRAME:DETECTOR`, cores by `os.sched_setaffinity`; runs
`2027-01-01-time-redraw-pi4-pin-*`, script `runs/2027-01-01-pin-pi4.sh`; Pi 4, 1/2 every 10, 290 frames each,
frames due at 20 a second and all runs reach 20.0):

| frame path on | detector on | its threads | nearness | frame path ms: mean | 95th | 99th | over 50 ms | a hand-over frame | result age, frames |
|---|---|---|---|---|---|---|---|---|---|
| any | any | 3 | map | 42.7, 39.5 | 58.3, 55.1 | 69, 66 | 27 %, 16 % | 56, 53 | 6.1 |
| core 3 | 0, 1, 2 | 3 | map | 39.2, 39.5 | 55.2, 55.5 | 67, 67 | 13 %, 17 % | 52, 54 | 6.0 |
| core 0 | 1, 2, 3 | 3 | map | 39.3, 39.6 | 54.8, 55.7 | 67, 67 | 16 %, 16 % | 52, 52 | 6.0 |
| core 3 | 0, 1, 2 | 2 | map | 38.5, 38.5 | 54.6, 54.8 | 62, 64 | 13 %, 13 % | 53, 53 | 6.2 |
| core 3 | 0, 1, 2 | 1 | map | 37.3 | 54.4 | 66 | 12 % | 54 | 8.7 |
| any | any | 2 | map | 38.9 | 55.9 | 67 | 15 % | 54 | 6.3 |
| any | any | 1 | map | 37.3 | 54.4 | 67 | 13 % | 54 | 8.6 |
| any | any | 3 | geometry | 38.2 | 54.2 | 63 | 10 % | 40 | 6.0 |
| any | any | 2 | geometry | 37.1 | 54.1 | 58 | 8 % | 40 | 6.2 |
| any | any | 1 | geometry | 35.7 | 51.0 | 57 | 6 % | 39 | 8.2 |

(Two numbers: the two runs of that setting. The first unpinned run, 42.7 ms, was the first run after the build.)

- **Pinning does nothing**, on core 3 or core 0: the frame path is not waiting for a core.
- **Where the slow frames are**, by position after a hand-over (3 detector threads, ms): 52 at the hand-over, 35,
  34, 35, 36, then 47, 46, 42, then 32, 29. The detector is started 4 frames after a hand-over; the three frames
  at 42 to 47 ms are the ones during which the network itself runs (140 ms on 3 threads), and the two after, while
  the lines are traced and fitted on one thread, are the fastest of all. So it is the network's run that slows
  the frame path by about 12 ms, on a core of its own or not: the memory they share, not the cores.
- **Fewer detector threads spread that out** (2 threads: 39, 42, 40, 35; 1 thread: no frame above 39 between
  hand-overs) at the price of older results (8.2 to 8.7 frames with 1 thread against 6).
- **What sets the share over 50 ms with the distance maps is the hand-over frame itself** (52 to 54 ms, one in
  ten): 12 to 17 % whatever the threads. With nearness by geometry the hand-over frame is 40 ms and the share is
  10, 8, 6 % for 3, 2, 1 threads, the 99th centile 57 to 63 ms.

## 2027-01-01: gate 5, the whole pipeline in the frame path on the Pi 4: 58 to 60 ms a frame, 16 to 17 frames a second; the correction is 3.7 ms, the colour conversions 16

Until now the live timing started from frames already corrected and held as BGR. `time-redraw --live --whole`
starts from the raw frame as eeye holds it (planar YUV 4:2:2) and ends with the redrawn frame in the same format:
eeye correction (in this process, one thread: `correct.Corrector`, `native/eeye_lib.c`, the two calls `ee_vis`
times; its frames are the runner's byte for byte, tested), YUV to BGR (`frames.from_yuv422`), tracker and redraw
as before, BGR to YUV (`frames.to_yuv422`). Camera capture and display are not in it.

Pi 4, harbour 01 from 1000, 1/2 every 10, 290 frames, frames due at 20 a second (runs
`2027-01-01-time-redraw-pi4-whole-a`, `-whole-b`, `-whole-geo-d2`; from `e055bc0` with the change uncommitted):

| nearness | detector threads | frame path ms: mean | 95th | over 50 ms | frames a second reached | eeye | YUV to BGR | BGR to YUV | the rest |
|---|---|---|---|---|---|---|---|---|---|
| map | 3 | 60.3, 57.9 | 81.2, 71.3 | 79 %, 82 % | 16.4, 17.1 | 3.7, 3.6 | 6.8, 7.2 | 9.1, 9.0 | 40.8, 40.0 |
| geometry | 2 | 58.6 | 78.5 | 73 % | 16.9 | 3.7 | 6.7 | 8.2 | 38.0 |

- **The 20 frames a second of the entries above do not hold for the whole pipeline as it is written:** about 17.
- **The correction is not the cause** (3.7 ms in the frame path; 3.1 alone). The two colour conversions are
  16 ms: they are numpy code written for reading and writing files, and the tracker and warp work on BGR only
  because the scorers do.
- **The rest is what was measured before** (38 to 41 ms against 37 to 39.5).
- What would take the conversions out of the frame path: the tracker reading the corrected luma plane directly,
  the warp applied to the planes, and the BGR picture for the network made in the detector's process. That
  changes the numbers a little (the luma plane is not OpenCV's grey of the BGR picture to the last level; chroma
  is half width) and so needs scoring. Not built.

## 2027-01-01: gate 5, the frame path on eeye's planes (`:luma`) and the warp's search vectorised: the whole pipeline 44 ms a frame and 20 frames a second on the Pi 4, scores unchanged

**The luma path** (spec field `:luma`; `redraw.luma`, `redraw.warp_luma`; `time-redraw --live --whole --luma`):
the tracker reads the corrected luma plane, only that plane is warped, the chroma planes pass through, and the BGR
picture the network needs is made in the detector's process. No colour conversion is left in the frame path. In
the scorers, which hand BGR frames about, the setting takes the frame to eeye's planes, warps Y and comes back.

**The warp's search** (`redraw_warp_to_lines`): the first pass now keeps per pixel the least distance and the
segment that gave it, in a loop gcc turns into vector code (on ARM only once the clamp is written with fmin and
fmax and both arrays are always written; checked with -fopt-info-vec on the Pi); the second pass works the
nearest point out again from that segment. Output identical to the version before on 60 cached harbour 01 frames,
BGR and luma (hashes). On the Pi, a scratch copy with timers, 1056 segments and 32 000 pixels moved: search 4.4
to 2.4 ms; resampling 6.4 ms on three channels, 4.5 on one; the call 11.7 (BGR, before) to 7.5 ms (luma, now).

**Scores** (runs `2027-01-01-seabed-redraw-luma`, `2027-01-01-gate2-real-luma`; udap2, IEV_NATIVE=1, dev data,
1/2 every 10, half-size motion):

| set | delay | path | line P | line R | held P | err × | width × | offset px | flicker × |
|---|---|---|---|---|---|---|---|---|---|
| seabed | 0 | BGR | 0.658 | 0.822 | 0.335 | 0.990 | 0.494 | 0.673 | 1.003 |
| seabed | 0 | luma | 0.658 | 0.822 | 0.326 | 0.989 | 0.493 | 0.672 | 1.003 |
| seabed | 5 | BGR | 0.659 | 0.777 | 0.333 | 0.990 | 0.520 | 0.688 | 1.003 |
| seabed | 5 | luma | 0.658 | 0.777 | 0.333 | 0.990 | 0.519 | 0.688 | 1.003 |

On the AQUALOC dev video the two paths give the same numbers to the third decimal in every column, on time and 5
late (width at lines 0.850 and 0.869, flicker 1.013 and 1.011, matches 0.981 / 0.955 / 0.905 and 0.983 / 0.930 /
0.886). Those frames are grey, so leaving chroma alone cannot show there; the seabed set is coloured and shows
nothing either.

**Time, Pi 4, the whole pipeline live** (raw frame in eeye's format in, redrawn frame out; 290 frames, due at 20
a second; runs `2027-01-01-time-redraw-pi4-whole-*`: `-a`, `-b`, `-bgr2` BGR path; `-luma-*` luma path before
the warp change, `-luma2-*` after its first form, which did not vectorise on ARM, `-luma3-*` as committed):

| path | nearness | detector threads | frame path ms: mean | 95th | 99th | over 50 ms | frames a second |
|---|---|---|---|---|---|---|---|
| BGR | map | 3 | 60.3, 57.9 | 81.2, 71.3 | | 79 %, 82 % | 16.4, 17.1 |
| luma, warp as before | map | 3 | 44.7, 45.2 | 59.6, 61.5 | | 34 %, 38 % | 20.0 |
| luma | map | 3 | 43.7, 43.8 | 60.3, 60.5 | 70, 69 | 31 %, 31 % | 20.0 |
| luma | geometry | 2 | 40.3 | 54.2 | 60 | 13 % | 20.0 |

- **The whole pipeline now keeps 20 frames a second**, at 44 ms a frame of which the correction is 4.
- **A third of the frames still run past 50 ms with the distance maps** (a hand-over frame is 56 ms); with
  geometry and two detector threads it is 13 %, at the price of about 2 points of line recall (entry above).
- My estimate that a one-channel warp would save 4 to 5 ms was wrong: the warp's time was mostly the search, not
  the channels. The luma path saved the 16 ms of conversions and about 1 ms more.

## 2027-01-01: gate 5, corners found every 5th frame and doubles looked for every 5th: the whole pipeline 34 ms a frame on the Pi 4, scores unchanged; with geometry no frame over 50 ms

Two settings of the tracker, both 1 (every frame, as before) by default:

- `steady.SteadyParams.corners_every` (spec `:cornersN`, `time-redraw --corners-every`): the corners the motion is
  fitted to are found every N frames; in between, those that fitted the last motion are followed on from where
  they were followed to, and found afresh sooner when fewer than half are left.
- `steady.SteadyParams.doubles_every` (spec `:doublesN`, `--doubles-every`): lines lying along an older line are
  looked for every N frames, and always on the frame after lines were born or joined.

With both at 1 the tracker's state on 120 harbour 01 frames is the recorded one, number for number.

**Time, Pi 4, the whole pipeline live on the luma path** (290 frames due at 20 a second, all reach 20.0; runs
`2027-01-01-time-redraw-pi4-whole-cuts-*`; from `59b4231` with the change uncommitted):

| corners | doubles | nearness | detector threads | frame path ms: mean | 95th | 99th | over 50 ms | a hand-over frame |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | map | 3 | 42.9 | 57.9 | 68.5 | 27 % | 54.9 |
| 5 | 1 | map | 3 | 38.6 | 58.0 | 70.0 | 18 % | 55.7 |
| 1 | 5 | map | 3 | 40.5 | 55.6 | 67.0 | 20 % | 52.9 |
| 5 | 5 | map | 3 | 33.8, 33.6 | 52.3, 53.1 | 63.6, 63.3 | 8 %, 9 % | 51.0, 51.3 |
| 5 | 5 | geometry | 2 | 31.5 | 44.5 | 47.8 | 0 % | 37.6 |

**Scores** (runs `2027-01-01-seabed-redraw-cuts`, `2027-01-01-gate2-real-cuts`; udap2, IEV_NATIVE=1, dev data,
1/2 every 10, luma path):

| set | delay | corners | doubles | line P | line R | held P | width × | offset px | flicker × |
|---|---|---|---|---|---|---|---|---|---|
| seabed | 0 | 1 | 1 | 0.658 | 0.822 | 0.326 | 0.493 | 0.672 | 1.003 |
| seabed | 0 | 5 | 1 | 0.660 | 0.824 | 0.339 | 0.493 | 0.669 | 1.003 |
| seabed | 0 | 1 | 5 | 0.657 | 0.823 | 0.336 | 0.493 | 0.674 | 1.003 |
| seabed | 0 | 5 | 5 | 0.659 | 0.825 | 0.332 | 0.492 | 0.670 | 1.003 |
| seabed | 5 | 1 | 1 | 0.658 | 0.777 | 0.333 | 0.519 | 0.688 | 1.003 |
| seabed | 5 | 5 | 5 | 0.661 | 0.784 | 0.319 | 0.516 | 0.687 | 1.003 |

| set | delay | corners | doubles | width at lines × | flicker × | matches 1 apart × | 5 apart × | 20 apart × |
|---|---|---|---|---|---|---|---|---|
| real | 0 | 1 | 1 | 0.850 | 1.013 | 0.981 | 0.955 | 0.905 |
| real | 0 | 5 | 1 | 0.850 | 1.013 | 0.980 | 0.946 | 0.895 |
| real | 0 | 1 | 5 | 0.850 | 1.013 | 0.979 | 0.951 | 0.906 |
| real | 0 | 5 | 5 | 0.850 | 1.013 | 0.979 | 0.942 | 0.896 |
| real | 5 | 1 | 1 | 0.869 | 1.011 | 0.983 | 0.930 | 0.886 |
| real | 5 | 5 | 5 | 0.867 | 1.011 | 0.981 | 0.948 | 0.882 |

- **Nothing the scores see moves:** line precision and recall, widths, offsets and flicker are within 0.003 on the
  seabed set (recall 0.007 better at a delay of 5) and the same on real video. The matches columns differ by up
  to 0.018 in both directions, inside what that column does on nothing (entry of step 4c).
- **The two together save 9 ms a frame on the Pi**, more than their sum apart (4 and 2; one run each, so the
  difference may be run-to-run spread; not looked into).
- **With geometry and two detector threads no frame of the run is over 50 ms** (99th centile 47.8); that setting
  still carries geometry's 2 points of line recall.
- **Made the defaults on 2027-01-02** (user's decision): `corners_every` and `doubles_every` are 5, a steady spec
  without `:cornersN` / `:doublesN` means 5 (`:corners1`, `:doubles1`: every frame), and the `time-redraw` flags
  default to 5. Every run up to and including the ones of this entry was made with 1 unless its spec or command
  said otherwise.
- One test moved with the default and is now pinned to corners every frame
  (`test_a_line_fades_in_follows_the_picture_without_the_detector_and_fades_out`): a step is taken out of a toy
  picture and no detector ever runs again. With corners every 5th the motion differs by a few hundredths of a
  pixel, and the last 5 points of the fading line come to rest on a blob of texture that measures as a weak step
  (weight 0.24) and stay. With a detector running, such a remnant is missed and fades; the dev scores above show
  no rise in false lines. Noted because it is the kind of thing the confirmation rule exists for.

## 2027-01-02: freeze declared; error bars in the scorers

- **Freeze** (`docs/FREEZE.md`, tag `freeze-2027-01-02`): the user's decisions of 2027-01-02: distance maps for
  nearness; the headline scored with the detector's lines 6 frames late and an on-time row beside it; seabed
  test seeds 5,000,000 to 5,999,999 confirmed. The file fixes the method, the comparison rows, the held-out
  stretches, how each claim is read, and the order of the run. No held-out data was read to write it.
- **Error bars** (`intervals.py`; `score-redraw` and `gate-real` now also write `intervals.csv` and
  `summary_intervals.md`): 95 % bootstrap intervals over clips or stretches, 2000 draws, the same draw for every
  method, and each method's paired difference from one named by `--versus`. The scorers' summaries now go
  through per-method sums; on four finished dev runs they reproduce the old `summary.csv` to 1e-14.
- **What the intervals look like on dev** (run `2027-01-01-seabed-redraw-cuts`, 20 clips, and
  `2027-01-01-gate2-real-cuts`, 9 stretches; computed locally from the runs' rows): a number alone is wide (line
  precision 0.658 [0.579, 0.732], width × 0.493 [0.478, 0.512], real width at lines × 0.850 [0.772, 0.906]),
  because clips differ; matches 5 apart 0.955 [0.915, 1.039] and 20 apart 0.905 [0.861, 0.964] are as loose as
  they behaved. Differences between methods are read from the paired intervals, not from these.
- **Held-out data stays shut without the record:** `--held-out` on both scorers is refused unless
  `docs/FREEZE.md` exists (tested).

## 2027-01-02: held-out run, claim 4 (speed): holds on the Pi 4, with more of the frames over 50 ms than on dev

`docs/FREEZE.md`, claim 4. Pi 4, clean tree at `freeze-2027-01-02`, `time-redraw --live --whole --luma`, 3 detector
threads, harbour 02 from frame 1885, 300 frames (290 counted), frames due at 20 a second; three runs in turn
(`runs/2027-01-02-heldout-pi4-a`, `-b`, `-c`; script `runs/2027-01-02-heldout-pi4.sh` on the Pi).

| run | frames a second | frame path ms: mean | 95th | 99th | most | over 50 ms | a hand-over frame | result age, frames |
|---|---|---|---|---|---|---|---|---|
| a | 20.0 | 40.7 | 64.9 | 67.8 | 73.1 | 22 % | 62.0 | 6.1, at most 7 |
| b | 20.0 | 39.9 | 61.1 | 66.7 | 67.8 | 23 % | 60.3 | 6.0, at most 6 |
| c | 20.0 | 41.3 | 63.6 | 67.6 | 69.1 | 26 % | 61.8 | 6.0, at most 6 |

- **As the freeze reads it, the claim holds:** 20.0 frames a second reached, mean frame path 40 to 41 ms.
- **It is slower than on the dev stretch** (harbour 01 from 1000: 33.7 ms mean, 8 to 9 % over 50 ms): this stretch
  carries 74 tracked lines and 1558 points on average against 42 and 1035, and the frame path's cost grows with
  them. A quarter of the frames run past 50 ms, none past 74; the frames keep to their times because the mean
  leaves room.
- The detector's results are 6 frames old here too, as the frozen `:d6` assumes.
- The correction is 3.8 to 4.1 ms of the frame. Capture and display are not measured.

## 2027-01-02: held-out run, claims 1 and 2 (scores): the slow detector holds; the redraw is sharper and steadier than the alternatives, but its edge precision is not told apart from the Canny warp's

`docs/FREEZE.md`, claims 1 and 2. udap2, clean tree at `freeze-2027-01-02` (`e58ae8b`, not dirty, recorded in both
runs), script `runs/2027-01-02-heldout.sh`, log `runs/2027-01-02-heldout.nohup.log`. Seabed test set, 20 clips,
seeds 5,000,000 to 5,000,019, `score-redraw --held-out` (`runs/2027-01-02-heldout-seabed`); AQUALOC, 14 held-out
sequences, 42 stretches of 300 frames, `gate-real --held-out` (`runs/2027-01-02-heldout-real`). Headline
`steady:pidinet-tiny-l:2:10:2:0.99:d6:luma`. In brackets 95 % bootstrap intervals; differences are paired, the
other method minus the headline. The full tables are each run's `summary.md` and `summary_intervals.md`.

Seabed (× is against eeye; reference width at true edges 1.40 px):

| method | line P | line R | false line px | edge P | edge R | width × | offset px | warp err × |
|---|---|---|---|---|---|---|---|---|
| eeye | | | | 0.741 | 0.479 | 1.000 | 0.931 | 1.000 |
| headline (every 10th, 6 late) | 0.641 | 0.748 | 603 | 0.728 | 0.482 | 0.526 | 0.661 | 1.007 |
| on time (every 10th) | 0.649 | 0.804 | 626 | 0.728 | 0.484 | 0.498 | 0.636 | 1.007 |
| unsharp | | | | 0.491 | 0.663 | 0.834 | 0.986 | 2.073 |
| Canny warp | 0.386 | 0.933 | 2138 | 0.719 | 0.481 | 0.614 | 0.671 | 1.102 |
| network's lines per frame, no tracker | 0.459 | 0.566 | 964 | 0.656 | 0.447 | 0.526 | 1.333 | 1.052 |
| detector every frame, on time | 0.610 | 0.845 | 779 | 0.730 | 0.483 | 0.506 | 0.642 | 1.010 |
| strength 0.25 | 0.641 | 0.748 | 603 | 0.747 | 0.484 | 0.778 | 0.707 | 0.996 |

AQUALOC (× is against eeye):

| method | width at lines × | width at canny × | warp err × | matches 1 apart × | 5 apart × | 20 apart × | changed |
|---|---|---|---|---|---|---|---|
| headline (every 10th, 6 late) | 0.827 | 0.855 | 1.061 | 0.974 | 0.912 | 0.856 | 0.74 |
| on time (every 10th) | 0.801 | 0.843 | 1.068 | 0.978 | 0.915 | 0.865 | 0.81 |
| unsharp | 0.799 | 0.807 | 1.958 | 1.010 | 1.006 | 1.002 | 2.58 |
| Canny warp | 0.779 | 0.764 | 2.302 | 0.782 | 0.781 | 0.789 | 3.70 |
| network's lines per frame, no tracker | 0.797 | 0.855 | 1.521 | 0.863 | 0.816 | 0.800 | 1.03 |
| detector every frame, on time | 0.806 | 0.848 | 1.094 | 0.966 | 0.925 | 0.890 | 0.76 |
| strength 0.25 | 0.928 | 0.937 | 0.997 | 0.999 | 0.989 | 0.979 | 0.25 |

- **Claim 1, a slow detector is enough: holds.** Against the detector every frame on time, the headline is not
  worse on either measure the freeze names, it is a little better: line precision, every-frame minus headline,
  -0.031 [-0.047, -0.012] (seabed); flow-warping error +0.003 [+0.002, +0.005] (seabed) and +0.033
  [+0.022, +0.045] (AQUALOC). The cost is as expected and a little larger than on dev: line recall 0.748 against
  0.845 (difference 0.097 [0.076, 0.124]); 0.056 [0.038, 0.080] of it is the 6 frames of delay (on time 0.804).
  Width is 0.02 to 0.03 of eeye's wider than with the detector every frame or on time.
- **Claim 2, seabed: four of the five parts hold, one does not.**
  - Width at true edges below eeye's: holds, 0.526 [0.509, 0.547] of it.
  - Edge precision better than unsharp masking's: holds, 0.728 against 0.491, difference -0.237
    [-0.290, -0.185].
  - Edge precision better than the Canny warp's: **does not hold.** 0.728 against 0.719, difference -0.009
    [-0.023, +0.005]; the interval holds no difference.
  - Flow-warping error better than unsharp masking's (2.073, +1.066 [+1.032, +1.092]) and than the Canny warp's
    (1.102, +0.095 [+0.064, +0.134]): holds.
- **Claim 2, AQUALOC: both parts hold.** Width at reference lines 0.827 [0.794, 0.860] of eeye's; flow-warping
  error 1.061 against unsharp masking's 1.958 (+0.897 [+0.858, +0.930]).
- **Reported as they come:** line precision 0.641 [0.533, 0.735], 603 [422, 837] false line pixels a frame: 36 %
  of the pulling line pixels are off a true outline, as on dev (about a third).
- **Against the correction alone the redraw costs a little, and the freeze did not ask this.** Edge precision is
  below eeye's by 0.013 [0.006, 0.021] (seabed); flow-warping error is above it by 0.007 [0.003, 0.013] (seabed)
  and 0.061 [0.039, 0.088] (AQUALOC). Feature matches on AQUALOC fall to 0.974, 0.912 and 0.856 of eeye's at 1,
  5 and 20 frames apart; by the freeze these columns are not used to say two methods differ, but the falls are
  several times the 0.02 they moved by on nothing. Unsharp masking keeps its matches (1.00) and is as narrow at
  the reference lines (0.799, difference -0.028 [-0.068, +0.009]), at twice the flow-warping error and with
  overshoot 0.21 at lines against -0.02.
- **What the tracker buys** (headline against the network's lines drawn per frame): line precision +0.183
  [0.146, 0.219], offset 0.66 px against 1.33, flow-warping error 1.061 against 1.521 on AQUALOC, at the same
  width on the seabed set.
- **Strength 0.25** is the only redraw at or below eeye's flow-warping error (0.996 seabed, 0.997 AQUALOC) and
  keeps the matches (0.979 at 20 apart), with about half of the narrowing (width 0.778 seabed, 0.928 AQUALOC).
- Nothing was changed after the freeze; no run was repeated.
