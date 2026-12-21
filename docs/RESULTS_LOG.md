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
