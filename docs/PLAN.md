# Plan: low-resolution learned edges, refined to full resolution by vectors

Draft 1, 2026-12-21. **Provenance:** drafted by Claude (Opus 5.5) from H. Oğuz Bolat's idea; record this for an AI
disclosure. No paper has been read for this plan yet: every method named below is a candidate to read in full
before it is used or cited.

## 1. The idea

An ROV pilot gets the enhanced picture with crisp edges drawn over it, at full resolution, **in real time on
video**: every frame, in order, within electric-eye's frame budget on a Raspberry Pi 4 (33 ms at 30 fps for
everything at 1280×720; the frame period of each source otherwise: 50 ms at 20 fps, 67 ms at 15 fps). Real-time
video is the main focus (decided 2026-12-21): the headline results are per-frame latency, stability of the overlay
over time, and accuracy on video; stills are for testing components.

```
raw ─► eeye correction (full res) ─┬─► downscale ─► CNN edges ─► vectors ─► LS refinement ─► overlay ─► pilot
                                   │                                         ▲                 ▲
                                   └────────── full-res corrected luma ──────┴─────────────────┘
```

1. **eeye correction** at full resolution: grey-world, percentile stretch and gamma, CLAHE (electric-eye
   `auto_vis.c`, about 0.55 ms at 720p on 4 x86 cores). On video it runs as eeye runs it, with its smoothing over
   time (`ee_vis` without `--still`); still mode only for stills.
2. **Downscale** the corrected frame by a factor s (2 or 4: 640×360 or 320×180).
3. **CNN edge detection** on the small frame. The only learned step, and the reason for the downscale: on the Pi 4,
   MobileIE took 870 ms at 720p and 76 ms at 256×256 (uie_bench `docs/RESULTS_LOG.md`).
4. **Vectorize** the low-resolution edge map: thin it, trace chains, split them at junctions, fit polylines.
5. **Least-squares refinement against the full-resolution corrected luma.** Each segment is placed where the real
   gradient is, to sub-pixel precision, and split where one segment no longer fits. Its cost scales with edge length
   times band width, not with the frame's area.
6. **Overlay** the refined vectors, anti-aliased, on the full-resolution corrected frame. The vectors can also be
   published on the frame bus.

**What the plan has to establish:**
- **H1 (refinement).** Steps 4–5 recover full-resolution edge accuracy from a low-resolution edge map better than
  upsampling it does, at a cost the Pi can afford.
- **H2 (learned detector).** A CNN at low resolution finds edges more reliably than Canny at the same resolution,
  and in particular rejects the noise CLAHE amplifies.
- **H3 (the main risk).** Recall is bounded by step 3. A structure too thin to survive the downscale (a cable, a
  tether) cannot be brought back by step 5. Measure how thin is too thin, at each s.
- **H4 (temporal coherence).** On video, refinement started from the previous frame's refined vectors (moved by
  the image motion) costs less and jitters less than refining every frame from scratch, at no loss of accuracy.
  This is where vectors should beat a raster edge map most clearly: a raster map cannot be carried from frame to
  frame.

**Out of scope for now:** a learned guided upsampler (arm G, optional, section 4) and any training. Training,
including a smoke test, needs an explicit go.

## 2. Data

Split decided 2026-12-21 (H. Oğuz Bolat), from metadata only. The records, with frame counts, hashes, prior use
and what was seen before splitting, are `splits/*.json`, written by `scripts/make_splits.py`. Every split is by
whole sequence, clip or image, never by time within a sequence. **Test data is not opened, run or evaluated in this
study until the user declares a freeze (section 7).**

| Set | Kind | Dev | Test (held out) | Edge truth | Role |
|---|---|---|---|---|---|
| Synthetic video (section 3, M0b) | colour, moving camera | seeds 2,000,000–2,999,999 | seeds 3,000,000–3,999,999 | exact | **headline**: accuracy and stability against truth |
| AQUALOC harbour | mono 640×512, 20 fps, moving ROV; 7 seq., 25 min | 01, 04 | 02, 03, 05, 06, 07 | none | **headline real video**: stability, latency, fidelity |
| AQUALOC archaeological | mono 968×608, 20 fps, 270–380 m, spotlight; 10 seq., 80 min | 06 | 01–05, 07–10 | none | second real site |
| Brackish | colour 1920×1080, 15 fps, fixed camera; 89 clips, 5 categories, 16.8 min | 15 clips (3 per category) | other 74 clips | none | the only colour real video; supporting |
| Synthetic stills (section 3) | colour | seeds 0–999,999 | seeds 1,000,000–1,999,999 | exact | component tests (M1, M2) |
| UIEB | 890 colour stills | all | — | none | debugging and visual checks |
| 3D TURBID | tank stills, clean references; 60 pairs | — | all | edges of the clean reference | secondary: real turbidity, stills |

- **Real video has no edge truth.** On AQUALOC and Brackish the results are temporal stability, latency, and
  **fidelity** to a full-resolution reference, reported as fidelity, never as accuracy. A full-resolution Canny map is
  a reference, not ground truth: scoring against it rewards reproducing Canny's mistakes and would count the CNN's
  rejection of noise (H2) as misses. On Brackish, whose camera is fixed, a cleaner reference for the static scene
  comes from edges of a clip's temporal median.
- **Accuracy** comes from synthetic video (exact truth) and 3D TURBID (edges found at full resolution on each pair's
  clean reference; that detector and its settings are fixed before the freeze).
- **Why these dev/test choices:** AQUALOC keeps uie_bench's division, so the sequences already studied in depth stay
  development. Brackish's dev clips are the 15 uie_bench used; their frames have been looked at, the other 74 have
  not. uie_bench opened its held-out sets for other questions after its own freeze; no edge detector has run on any
  of them, and nothing in this study is tuned on them.
- **AQUALOC is monochrome:** eeye's cast removal does nothing there; its stretch, gamma and CLAHE act on luma.
- **Considered, not adopted (2026-12-21 search; no paper read):** no underwater video dataset with edge maps was
  found. Underwater video sets with per-frame object masks exist; their outlines would give recall on annotated
  objects only (no precision: unannotated edges are everywhere) and are accurate to a few pixels. One may be added
  as a secondary recall check after reading its paper and licence.

## 3. Synthetic scenes

A generator renders scenes whose edges are known analytically, then degrades them as water would.

- **Content:** polygons and ellipses at random positions, sizes and contrasts; textured fills, so not every
  intensity change is an edge; **thin lines** (cables) of width 0.5, 1, 1.5, 2, 3 and 4 px at full resolution, in
  several contrasts and orientations.
- **Rendering:** analytic: each pixel's coverage is the box filter of the boundary along its normal, from the
  shape's signed distance, so edges are anti-aliased and their true position is known to
  sub-pixel precision.
- **Water:** per-channel attenuation (red first), backscatter veiling light, blur, Poisson–Gaussian noise, and
  optionally JPEG at the quality the camera produces.
- **Truth written per image:** dense samples (every 0.2 px) along every visible boundary and cable centreline,
  with normals, cable widths, and luma contrast in the clean and the degraded scene; rasterised at scoring time,
  not stored as a map. Parts of a boundary hidden by a nearer shape, or within 1 px of one, are dropped.
- **Provenance:** writes argv, parameters, seed, code commit, library versions; exits nonzero if it produces
  nothing. Dev and test scenes come from disjoint seed ranges, fixed before the first run: **dev 0–999,999,
  test 1,000,000–1,999,999** (`synth.DEV_SEEDS`, `synth.TEST_SEEDS`).
- **Truth is geometric.** Coverage is composited in linear light, so the 50 % level of a rendered step lies on the
  true edge there; in sRGB, gamma bends the step towards its bright side, as in a real camera, and localization
  against the geometric truth includes that bias for every arm alike.
- **Luma contrast is drawn explicitly** (shape luma = background luma ± a drawn amount, 30 % of shapes faint),
  because random RGB colours are often near-isoluminant and detectors see luma.

**Synthetic video (M0b, to build).** The same scenes seen by a moving camera: per frame, a smooth camera path
(translation, rotation, zoom; occasional fast moves) transforms the whole geometry, so every frame's truth is exact
and the true motion between frames is known. Sensor noise is drawn fresh per frame; JPEG per frame; drifting
particles (marine snow) in front of the scene, don't-care in scoring (not required, and an edge on one is not
counted as false; how well an arm ignores them is reported on its own). Seeds per sequence: dev 2,000,000–2,999,999,
test 3,000,000–3,999,999 (`splits/synthetic.json`). Rendered at 1280×720 at 30 fps, the size eeye runs at.

## 4. Arms

Every arm sees the eeye-corrected frame unless stated.

| Arm | Detection | Back to full res | Role |
|---|---|---|---|
| A | Canny, full res | — | what eeye can do today; reference for fidelity |
| B | CNN, full res | — | quality ceiling (too slow for the Pi) |
| C | Canny, 1/s | upsample, then thin | baseline for H1 |
| D | CNN, 1/s | upsample, then thin | baseline for H1 with the CNN |
| E | Canny, 1/s | vectors + LS refinement | H1 without the CNN |
| **F** | **CNN, 1/s** | **vectors + LS refinement** | **the proposal** |
| G (optional) | CNN, 1/s | small learned guided upsampler | the alternative asked about; needs training |

**Ablations, on F:**
- Refine against corrected luma vs raw luma: CLAHE strengthens real gradients and noise alike.
- With and without the eeye correction ahead of everything.
- s = 2 and s = 4.

## 5. Methods to build

### Vectorize (step 4)
Threshold the edge map (or use non-maximum suppression on a CNN probability map), thin to one pixel, trace
8-connected chains, split at junctions and endpoints, drop chains shorter than a minimum length, and simplify each
chain to a polyline by recursive split at the point of largest least-squares residual.

### Refine (step 5)
For each segment, scaled to full-res coordinates:
1. Sample points along it every k full-res pixels.
2. At each point, sample the full-res luma gradient along the segment's normal over ±r pixels (r ≈ s + 1), with
   bilinear interpolation.
3. Take the gradient peak; fit a parabola through it and its neighbours for the sub-pixel position. Reject the
   point if the peak is at the band's end, or weaker than a threshold.
4. Fit the segment to the accepted points by total least squares, robustly (Huber weights, a few IRLS iterations).
5. If the largest residual exceeds τ, split there and refit both halves; merge neighbours that become collinear.
6. Drop a segment with too few accepted points. Refinement therefore also verifies edges: a false edge from the
   coarse pass finds no gradient at full res.

Parameters (k, r, threshold, τ, minimum support) are set on dev data only, and fixed at the freeze.

### Overlay (step 6)
Anti-aliased lines in one colour over the corrected frame. In eeye this means writing chroma at edge pixels only,
which departs from the edge operators' "chroma 128" rule only in overlay mode.

### CNN candidates (step 3)
Lightweight edge networks with public weights: PiDiNet, TEED, HED, DexiNed. For each, before use: read the paper in
full, check the weights' licence, export to ONNX (as uie_bench does, with a sidecar and an ONNX-vs-PyTorch check),
and time it on the Pi 4 at 320×180 and 640×360. A candidate goes into the arms only if its low-res latency leaves
room in the frame budget (threshold set in section 7). Off-the-shelf weights first; fine-tuning on underwater data
is a later decision.

## 6. Metrics

Headline metrics, on video: **per-frame latency**, **temporal stability** and **accuracy on synthetic video**.

- **Edge accuracy** (synthetic video and stills, 3D TURBID: against truth) and **fidelity** (AQUALOC, Brackish,
  UIEB: against a full-resolution reference, reported under that name): precision, recall and F-measure, matching
  edges one-to-one within a tolerance of d full-res pixels (d = 1 and 2). Thresholds are swept on dev; the F-measure
  at the dev-optimal threshold is reported on test (no per-image thresholds).
- **Localization** (synthetic): RMS distance from matched output edges to the true edge, in full-res pixels.
- **Thin-structure recall** (synthetic, H3): recall of cables against width × s × contrast.
- **Temporal stability** (all video): flow warping error of the edge map, raw flow and occlusion masks as in
  uie_bench `warp` (code copied with a provenance note); frame-to-frame vertex jitter of the vectors; on synthetic
  video, with the true motion instead of flow, and the frame-to-frame change of each truth edge's detection
  (an edge that blinks on and off).
- **Latency** (headline, per frame, frames in order): median and p99 against the source's frame period, and the
  share of frames over it.
- **Cost:**
  - CNN: ONNX Runtime on the Pi 4, 1 and 4 threads, median and p99 ms, as uie_bench measures it.
  - Correction, downscale, vectorize, refine, overlay: the Python prototype is for correctness only, its timing
    means nothing. Report operation counts per frame (edge length, samples, IRLS iterations) until a C version
    exists; that version is timed on the Pi.

## 7. Decisions before the test run (open)

To be fixed by the user before any held-out data is opened:
- **Test sets:** decided 2026-12-21, section 2 and `splits/*.json`.
- **Go/no-go for an eeye port.** Proposed shape, thresholds to be set:
  - F beats D (and E beats C) on F-measure at d = 1, on dev and on test;
  - F is within X of B on F-measure at d = 1;
  - CNN at 1/s costs at most Y ms on the Pi 4 with 4 threads, so the whole pipeline fits 33 ms;
  - thin-structure recall reported, whatever it is (H3 is a limit to state, not a gate).
- **Freeze:** parameters, models and scoring code fixed at a tagged commit, recorded in `docs/FREEZE.md`.

## 8. Steps

| Step | Work | Output |
|---|---|---|
| M0 | Synthetic generator, metrics, tests; copy in the eeye correction (`ee_vis`) with provenance | scored synthetic dev set (done) |
| M0b | Synthetic video generator with per-frame truth and true motion; video scoring (stability, latency) | synthetic dev video set |
| M1 | Arms A and C | how much a plain downscale loses, at s = 2 and 4 |
| M2 | Vectorize and refine; arm E, per frame and carried from frame to frame (H4) | H1 and H4 tested with Canny, before any CNN |
| M3 | Read the CNN candidates, export, time on the Pi | one or two CNNs that fit the budget |
| M4 | Arms B, D, F on dev video; ablations | dev results, parameters chosen |
| M5 | Freeze (section 7), then the held-out run | test results |
| M6 | Port decision; if go, C implementation in electric-eye as an effect with overlay | eeye mode |

M2 comes before the CNN on purpose: if refinement does not beat upsampling with Canny, the CNN cannot rescue the
pipeline, and the plan changes before any model work.

## 9. Repository layout (proposed)

```
src/image_enhance_vectors/
  correct.py     eeye correction through native/ee_vis
  detect.py      Canny; CNNs through ONNX Runtime
  vectorize.py   thinning, tracing, polylines
  refine.py      normal profiles, sub-pixel peaks, robust TLS, split and merge
  render.py      anti-aliased overlay
  synth.py       synthetic scenes with truth
  metrics.py     matching, F-measure, localization, warp error
  cli.py
native/          copied electric-eye correction and ee_vis, with PROVENANCE.md
splits/          dev/test records (*.json), written by scripts/make_splits.py
models/          ONNX files (not committed) and their sidecars (committed)
docs/            PLAN.md, RESULTS_LOG.md, FREEZE.md
tests/
```

Dependencies (`uv add`): numpy, opencv-contrib-python-headless, onnxruntime, scikit-image; pytest in dev; the
export group (CPU PyTorch, onnx) as in uie_bench.
