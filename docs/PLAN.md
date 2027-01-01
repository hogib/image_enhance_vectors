# Plan: low-resolution learned edges, refined to full resolution by vectors

Draft 1, 2026-12-21. **Provenance:** drafted by Claude (Opus 5.5) from H. Oğuz Bolat's idea; record this for an AI
disclosure. No paper has been read for this plan yet: every method named below is a candidate to read in full
before it is used or cited.

**Redirected 2026-12-31: section 11 states the current claim, design, evaluation and order of work, and replaces
sections 1, 4, 7 and 8 where they differ.** Sections 2, 3, 5 and 6 still describe what is built.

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

### Refine (step 5), revised 2026-12-21
Two variants are built and compared on the synthetic sets; the numbers decide.

**Baseline: peaks, then lines.** Along each traced chain, every k full-res pixels, read the luma profile across the
edge (±r px along the normal, r ≈ s + 1, a few neighbouring profiles averaged). Take the gradient peak nearest the
predicted position (parabola for the sub-pixel part), reject weak or band-end peaks and peaks of the wrong polarity.
Fit straight lines through the accepted points by robust total least squares (Huber, IRLS); split where the
residual exceeds τ; rejoin neighbours at their intersection; drop segments with too little support.

**Candidate: measured offsets with uncertainty, then one penalized least squares per chain.**
1. *Measurement.* At control points every k px along the chain, fit a blurred-step model (two levels, position,
   blur width) to the averaged profile by least squares on the pixel values. This gives each point a normal offset
   m_i **and its variance** (from the fit's residual and slope), instead of a hard peak decision. A point whose fit
   is not significant (step height against its standard error) gets weight zero. Only the offset along the normal
   is estimated: along the edge, position is not observable locally (the aperture problem).
2. *Geometry.* The chain's offsets d_i minimise
   Σ w_i (d_i − m_i)² + λ Σ (d_{i−1} − 2 d_i + d_{i+1})², with w_i = 1 / variance: confident points are followed,
   weak ones are bridged by their neighbours, with a robust weight on the bending term so corners are not rounded.
   One banded linear solve per chain, O(n); no split and merge rules.
3. *Verification.* A chain (or a run of it) whose points are mostly insignificant is dropped.
4. *Video (H4).* Add Σ q_i (d_i − d_i^pred)², the previous frame's result moved by the image motion, with q_i from
   its variance: a Kalman filter in information form, per control point. A crisp edge follows its measurement (no
   lag); a faint one leans on its history (no shimmer). Detection of new edges need not run every frame.

Why not one state per straight segment (proposed first): segments split and merge differently from frame to frame,
so "the same segment" is not defined, while control points along a curve are.

Refinement reads **linear-light raw luma** by default, not the corrected picture (design review, point 3); the
corrected picture is the ablation. Thresholds are signal-to-noise ratios, not grey levels.

Parameters (k, r, λ, significance level, averaging window) are set on dev data only, and fixed at the freeze.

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
| M2 | Vectorize and refine (two variants, section 5); arm E per frame and carried between frames (H4); also on full-resolution Canny (section 10, point 2) | H1 and H4 tested with Canny, before any CNN |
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

## 10. Design review, 2026-12-21

A pass over the whole design by Claude (Fable 5.2) at the user's request. Open until each point is decided.

1. **Scoring bug: the F-measure has an angle-dependent ceiling.** Truth is rasterised as every pixel the edge
   touches (a 4-connected staircase), output edges are thin. A perfect detection of a perfect straight edge scores
   recall 0.82 at 15° and precision 0.95 at 30° (checked on rendered edges; 1.00 at 0° and 45°). Every arm is hit,
   thin vector output most. Fix: thin both sides to minimal 8-connected lines before matching, then rerun M1 and
   the video baseline. Rankings so far probably stand; the numbers will move.
2. **With Canny as the detector the pipeline has no cost case.** Full-resolution Canny is a few ms in eeye and
   already scores F 0.956 and flicker 0.05 on synthetic video. Downscaling pays only for an expensive detector
   (the CNN). So: (a) add the arm *full-resolution Canny + vectors + temporal filter*, which may be a product by
   itself; (b) the pipeline's case rests on the CNN, untested so far.
3. **Refining against the corrected picture gains nothing in theory.** A pointwise monotone map (gamma, stretch,
   CLAHE) scales signal and noise by the same local slope: signal-to-noise is unchanged, and the bent step biases a
   symmetric model. The correction helps a fixed-threshold detector (it equalises contrast across the frame); a
   least-squares fit does not need it. Expectation to verify: raw linear luma is as good or better, and removes the
   gamma bias from localization.
4. **Thin cables at 1/4 may be a detector problem, not lost information.** Area downscaling divides a thin line's
   contrast by s/w but the noise by s: per-pixel signal-to-noise of a 1 px cable is about the same at 1/4 as at
   full resolution. Canny looks for steps with one threshold; a ridge detector at low resolution, with a ridge
   model in refinement, should recover cables. The M1 conclusion ("lost before refinement can act") was too strong.
5. **Budget tension, and a way out.** Cables favour s = 2 with Canny; a CNN at 640×360 on a Pi 4 is unlikely to fit
   a frame period (MobileIE at 256² took 76 ms). With vectors tracked every frame by cheap refinement, the detector
   need not run every frame: a slow detector proposes edges (a few Hz), the tracker keeps them at frame rate. The
   early objection to "every Nth frame" (edges drift off the picture) applied to raster maps, not to tracked
   vectors. This makes the vectors the core of the design, not an upsampling trick. Time a candidate CNN on the Pi
   early: it decides the architecture.
6. **Synthetic scenes are too easy for H2.** Clean shapes on soft texture give Canny F 0.96; a CNN's advantage is
   ignoring structure that is not an object edge. Add distractors that are real intensity edges but not truth:
   caustics (moving light patterns), sand ripples, denser snow. Without them H2 cannot show.
7. **Synthetic video flatters tracking.** One plane, one similarity: no parallax, no independently moving things.
   Add parallax by range (objects already have ranges) and a few moving objects, and check on AQUALOC dev video
   early rather than at the end.
8. **No uncertainty on any reported number.** Per-clip F spans 0.63–0.96; differences of 0.02 (eeye against
   degraded) may be noise. Add paired bootstrap intervals over scenes and clips (per-image rows are stored).
9. **Smaller points.** Blink toggles when an edge sits exactly at distance d (add hysteresis). The don't-care rule
   uses contrast in grey levels although visibility depends on contrast over noise. Each tolerance picks its own
   setting, a deployed system has one. Whether a pilot wants edges at all is untested: the overlay option for
   eeye's existing Canny (the first proposal of this project) is still the cheapest check.

## 11. Redirection, 2026-12-31: tracked vector edges that redraw the picture

**Provenance:** drafted by Claude (Fable 5.2) with H. Oğuz Bolat, who made the decisions marked below; record this
for an AI disclosure. Papers named here were read in full by Claude subagents on 2026-12-26
(`~/Manuscripts/vector_litreview/READ_LOG.md`), not by a human; each is to be read in full again before it is cited.

### Why

- **The synthetic set misled us.** Its clean shapes on smooth water made Canny score 0.97 and a network look
  unnecessary. On the first real video (AQUALOC harbour 01, dev, frames 1000 to 1299) Canny gives either a few
  scraps or texture everywhere (1,230 edge pixels at low 80, 16,500 at 40, about 30,000 at 20, one frame, full
  resolution), while PiDiNet's map follows object and rock boundaries. Our steps after the detector then dropped
  most of the network's soft boundaries (about 180 points per frame against Canny's 750). Looked at by eye only.
- **What the user had in mind** (2026-12-26) is not an overlay: capture the edges, join the loose ends, smooth
  the lines by least squares, and **redraw a clearer picture**. A scratch demo of that exists
  (network, hysteresis on the crests, smoothing spline weighted by confidence, bridges across gaps up to 16 px,
  pixels pulled toward the nearest line); it is not in the repository.
- **Literature** (six searches, 84 papers read by subagents): each step has prior work. The single-image loop is
  Orzan et al. 2008 (diffusion curves); the redraw is grid warping (Krylov, Nasonova, Nasonov 2014, after Arad and
  Gotsman 1999); the tracker's mechanics are close to Klein and Murray 2008 and Tarrio and Pedre 2015, which give
  camera pose and no edge map. Not found: the steps as one real-time video method on a Pi-class board, a tracker
  that lets a slow edge network run on some frames only with a steady edge map as the product, edge flicker or
  false-structure numbers, anything of this kind underwater, a learned edge detector timed on ARM. Work after about
  2020 was covered thinly, and the papers in `TO_GET.md` are unread.

### Second literature pass, 2026-12-31 (35 more papers read by subagents; 119 in all)

Nothing found takes the claim as a whole. Three statements are withdrawn, one rule is added, two things are adopted:

- **Not claimed:** that detecting rarely and tracking lines in between is new (Quan, Chai, Liu 2021 and Fu et al.
  2022 do it for straight segments in odometry, Klein and Murray 2008 for edge points); that measuring invented
  edges is new (ERQA, Kirillova et al. 2022, counts edge pixels in the output that are absent from the truth); that
  no learned edge detector has been timed on a Raspberry Pi or tried underwater (an abstract reports PiDiNet on a
  Pi 3B at about 49 s per image; Guo and Li 2024 retrained LDC and TEED on underwater welding images).
- **Rule: steadiness is never reported alone.** Tang and Lai 2026 (preprint) argue that filtering over time keeps
  invented detail that persists, so a steadiness score rewards output that is steady and wrong; Azulay et al. 2022
  give the same warning. The tracker holds a wrong line as steadily as a right one. Every flicker number is
  reported with correctness over the same frames, and the false-structure measure gets a fourth category: a line
  kept alive by the tracker after its evidence is gone.
- **Adopt:** ERQA's edge precision and recall against truth as the pixel-level false-structure score (its public
  code, after reading the paper); the UAOC underwater contour set (1,766 annotated images, public; the paper was
  not obtained) as a candidate for real underwater edge truth, once looked at and split.
- At the time of this pass Li et al. 2022, Antón-Canalís et al. 2006 and Wu et al. had no open copy; they were
  obtained and read afterwards (next subsection).

### The three gate papers, read in full by Claude on 2026-12-31 (PDFs fetched by H. Oğuz Bolat)

Notes: `~/Manuscripts/vector_litreview/READ_LOG.md`, last section. **None takes the claim; the literature gate is
passed for these three.** Still unread: the other items of `TO_GET.md`, and the journal version of Wu et al.

- **Li et al. 2022** (IEEE TVCG 28(9), 10.1109/TVCG.2021.3061131) is the closest prior work and is to be cited as
  such: natural video turned into diffusion curves with temporal coherence, also shown as an upsampler. It runs
  Canny on every frame, propagates only faint curves (by optical flow, each curve as a rigid body), states that
  propagating strong curves "will bring visual artifacts on edges", steadies strong curves using the previous and
  the next frame, takes 2 to 7.5 s per frame at about 400x250, and replaces the picture by a diffusion fill (its
  own limitation: rocks and waves blurred). To answer in the paper: we carry strong edges and it works because each
  point is measured against the picture again on every frame (gate 2, second run); the flow warping error as the
  steadiness measure is not ours.
- **Antón-Canalís et al. 2006, AddCanny** (10.1007/11864349_46): a per-frame detector, nothing tracked. It names
  "blinking edges" and proposes a measure (squared difference of the distance transforms of consecutive edge maps,
  no motion compensation). **Not to be claimed: that edge flicker in video has not been measured.** It blames
  Canny's two-threshold hysteresis for the blinking, which is the step `redraw.lines_from_probability` applies to
  the network's crests.
- **Wu, Wang, Chiu 2013** (SiPS, 10.1109/sips.2013.6674482; ICIP, 10.1109/icip.2013.6738177): the still-image idea
  in a simple form (Canny map, staircase smoothed, cubic splines, up-scaled curves mark where a bicubic result is
  enhanced); no fit against the picture, no video, no numbers. To be cited for the idea.
- **To try (from AddCanny):** a line finder that does not hang a line on single pixels above the high threshold,
  against the present hysteresis, on the per-frame method of gate 2.

### Claim

A slow learned edge detector can drive steady, sub-pixel vector edges on live underwater video on a small board,
because a tracker carries the lines between detector runs. The lines redraw the picture sharper (headline) and can
be drawn over it (fallback); we measure how often the redraw draws what is not there.

### Decisions (H. Oğuz Bolat, 2026-12-31)

- **Headline output: the redrawn picture.** The overlay is the fallback if gate 2 fails.
- **Detector: PiDiNet is acceptable for the paper** despite its research-only licence; TEED (MIT) is the one that
  could ship in electric-eye.
- **Target: Raspberry Pi 4, 640×512 at 20 frames per second** (AQUALOC's format, 50 ms per frame for everything).
- **Venues:** a six-page paper for ASYU 2027 (the 2026 edition: deadline 1 June, six pages, IEEE template; 2027 not
  announced), then a journal version with the full evaluation (IEEE Journal of Oceanic Engineering is the
  candidate). The conference paper holds back the false-structure and odometry results for the journal.

### Method

| stage | what | status |
|---|---|---|
| 1 correct | eeye, full resolution | built |
| 2 detect | small network at 1/s in its own thread; its result arrives some frames late; confidence kept, no hard threshold | network runs; late arrival to build |
| 3 vectorize | crests of the confidence map into chains, a confidence per point | built (`detect.ridge`, `vectorize`) |
| 4 measure | each point moved onto the brightness step at full resolution; a point that cannot be measured is kept and labelled, not dropped | built, drops soft edges: to change |
| 5 fit | least-squares smoothing of each line, weighted by measurement quality and confidence | demo only |
| 6 link | ends facing each other across a short gap joined if the picture supports it | demo only |
| 7 track | lines carried and re-measured every frame; a late detection is moved forward through the stored motions and merged | built; merging late results to build |
| 8 output | redraw from measured lines by default; overlay with the three labels drawn differently | demo only |

Every point carries one of three labels through the pipeline: **measured**, **unmeasured**, **bridged**.

### Evaluation

- **Data:** synthetic video, second version (seabed texture, soft edges, parallax, distractors); AQUALOC and
  Brackish dev for real video; held-out sequences and 3D TURBID only after the freeze.
- **Measures:** accuracy and position error against truth (synthetic); steadiness (edge flicker; for the redrawn
  video, frame-to-frame error after motion compensation); false structure (synthetic: share of drawn and redrawn
  edges with no true edge, by label; 3D TURBID: distance to the clean reference against the input's); task
  (feature matching and visual odometry on AQUALOC, uie_bench's protocol, vendored); cost per stage on the Pi 4.
- **Baselines:** eeye alone; unsharp masking; grid warping from raw Canny per frame; the network's edges per frame
  without the tracker; tracked Canny.
- **Ablations:** no tracker, no measurement, no fit, no linking, detector every K frames, result L frames late.

### Hypotheses (numeric thresholds are set after the first real-video numbers and before the freeze)

1. With the detector every K frames, accuracy stays close to every frame, and flicker is several times lower.
2. (Restated 2027-01-01, after the dev results below and before any freeze; the first wording, "the redraw does
   not hurt matching or odometry against eeye alone", failed on dev.) The redraw's strength is a trade between
   sharpening and feature matches, with a setting that sharpens at no cost in matches or flicker; at every
   strength it beats unsharp masking and raw-Canny grid warping on fidelity and steadiness, and it adds no edges
   that the sharp picture does not have.
3. Bridged and unmeasured lines are wrong more often than measured ones, by a reported margin; lines the tracker
   keeps after their evidence is gone are counted separately.
4. The whole pipeline holds 20 frames per second at 640×512 on the Pi 4.

### Where the hypotheses stand on dev data, 2027-01-01 (results log, entries of 2026-12-31 and 2027-01-01)

- **1:** holds on the seabed dev set and on AQUALOC dev, after a repair to the tracker's keep rule (a line the
  network had stopped seeing never went). Network every 5th frame against every frame: line precision 0.596
  against 0.592, recall 0.901 against 0.915, same width, offset, error, flicker and matches. "Flicker several
  times lower" is against unsharp masking (1.03 against 1.96 times eeye), not against lines found fresh each
  frame (1.14).
- **2, as restated:** holds. Strength 0.25: edges 8 % narrower, flicker and matches level with eeye. Strength 0.99:
  21 % narrower on AQUALOC, matches 0.95 (0.87 across 20 frames). Seabed set: width at true edges halved, offset
  from the true edge smaller, the share of output edges present in the sharp reference level with eeye's (0.746
  against 0.753; unsharp masking 0.377 to 0.570), error against the reference slightly below eeye's.
- **3:** not tested; labels and bridges are not in the tracked redraw. Related finding: about 40 % of the pulling
  line pixels are off a true outline, and 77 % of those are the network's own (it confirms them on that frame),
  mostly on weak steps of the background texture. The picture measures do not show harm from them on this set.
- **4:** not tested. 130 to 266 ms per frame on one udap2 core in Python.
- **Half size** (network at 1/2 every 5th frame) sharpens less on real video (0.853 against 0.795) and loses
  recall on the seabed set (0.843 against 0.901); allowing missed detector runs does not repair it (tried, not
  taken).

### Order of work, with gates

1. **Literature gate:** obtain and read Li et al. 2022 (10.1109/tvcg.2021.3061131), Antón-Canalís et al. 2006
   (10.1007/11864349_46), Wu, Wang, Chiu 2013 (10.1109/sips.2013.6674482); a second search pass for work after
   2020. If one of them does what the claim says, stop and rethink.
2. **Real-video gate:** baselines and the steadiness and matching measures; the demo redraw against them on
   AQUALOC dev. If the redraw loses, the paper is overlay-first.
3. **Pipeline:** soft edges and labels, fit, link, late detections.
4. **Synthetic set, second version.**
5. **Speed** on the Pi 4.
6. **Freeze and held-out run.**

### Risks

- **Speed.** The tracker takes about 41 ms per frame on one server core in Python; a Pi 4 core is several times
  slower. Hypothesis 4 probably needs the tracker in native code. For a June deadline this is the item most likely
  to slip; the conference paper then states the measured rate.
- **Parallax.** The tracker moves the whole picture as one similarity; real seabed has depth. On the seabed dev set
  (parallax strength up to 0.19) it is not a source of wrong lines: under 0.5 % of the points beside a true edge
  are next to an object with parallax. Untested on real footage with strong relief.
- **Hypothesis 2 may fail:** one paper read (Summers, Jones, Seale 2025) found sharpening made underwater feature
  matching worse.
- **Dropped, 2027-01-01 (user's decision):** scoring TEED on the first synthetic set. The run of 2026-12-26 was
  killed for memory on udap2 after 12 of 20 clips and nothing was saved; it would only add a score on the set
  that misled us. TEED stays the detector to ship in eeye (MIT) and is to be compared on the seabed set and on
  real video when the licence question comes up.
