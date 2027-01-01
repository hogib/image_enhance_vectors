# Freeze, 2027-01-02

Declared by H. Oğuz Bolat on 2027-01-02. The commit is the one tagged `freeze-2027-01-02`. From that commit on,
parameters, models and scoring code are fixed for the held-out run; everything below is applied to the held-out
data unchanged. Anything changed afterwards is said in the paper, with the held-out numbers from before it.

Up to this commit no held-out clip, sequence or picture has been scored or used for a choice in this study. One
slip is on record: on 2026-12-31 a sloppy path match read 300 frames of harbour 06 for about a minute; the output
was deleted unseen and nothing was taken from it.

## The method

| | spec |
|---|---|
| Headline | `steady:pidinet-tiny-l:2:10:2:0.99:d6:luma` |
| On time, beside it | `steady:pidinet-tiny-l:2:10:2:0.99:luma` |

What the spec means, with the defaults of the tagged commit written out:

- eeye correction as on video (`native/vendor/electric-eye`, unmodified).
- Edge network PiDiNet tiny-l at half size, run every 10th frame; lines fitted to its probability with the
  `hysteresis` finder and `redraw.LineParams()` as they stand; no bridges.
- Its lines reach the tracker 6 frames late (`:d6`), as measured on the Pi 4 (mean 6.0, at most 7). The on-time
  row is the upper bound.
- Tracker `steady.SteadyParams()` as it stands: motion fitted at half size, corners found every 5th frame, doubles
  looked for every 5th frame, nearness by distance maps, a point loses support at the first detector run that
  misses it, fade over 5 frames.
- Redraw: warp from the line points, sigma 2, strength 0.99, on the luma plane only (`:luma`).
- The C library (`native/redraw.c`) is used (`IEV_NATIVE=1`); every run records its hash.

Models (sha256; how each was exported is recorded in `models/*.json`):

- `pidinet-tiny-l_320x256.onnx` `7b02b2c32bbdd00d2ef1decdede17a253449d2f7cadc414e1ba2eeb14320575e` (half size)
- `pidinet-tiny-l_640x512.onnx` `d27e053e389c6edeb655ada75e3beda66bad75c94811750ba445ceb2519dde3a` (full size:
  the real-video reference lines, `--ref-model`)

## Compared with

Each is the one setting fixed from the dev runs; none is tuned on held-out data.

| row | spec |
|---|---|
| correction alone | `eeye` |
| unsharp masking | `unsharp:2:0.5` |
| warp toward raw Canny edges, per frame | `cannywarp:1:40:2:0.99` |
| the network's lines per frame, no tracker | `lines:pidinet-tiny-l:2:2:0.99` |
| ablation: detector every frame, on time | `steady:pidinet-tiny-l:2:1:2:0.99:luma` |
| ablation: strength 0.25 | `steady:pidinet-tiny-l:2:10:2:0.25:d6:luma` |

## Held-out data

- **Seabed, synthetic:** 20 clips, seeds 5,000,000 to 5,000,019 (range confirmed by the user 2027-01-02), made by
  `synth-video --profile seabed --split test --n 20 --seconds 15 --fps 20 --width 640 --height 512`, the dev
  set's command with the split changed, from the tagged commit.
- **AQUALOC harbour** 02, 03, 05, 06, 07 and **archaeological** 01 to 05 and 07 to 10 (`splits/*.json`): three
  stretches of 300 frames per sequence, centred at one quarter, one half and three quarters of its length. First
  frames:
  - harbour 02: 1885, 3921, 5956; 03: 1137, 2425, 3713; 05: 714, 1579, 2443; 06: 484, 1118, 1752; 07: 415, 980,
    1545;
  - archaeological 01: 4246, 8643, 13039; 02: 2096, 4343, 6590; 03: 1433, 3017, 4600; 04: 3196, 6542, 9888;
    05: 845, 1841, 2837; 07: 2694, 5538, 8382; 08: 2197, 4545, 6893; 09: 1598, 3346, 5094; 10: 3423, 6996, 10569.
- Not in this run: Brackish, 3D TURBID, UIEB.

## Scoring

- `score-redraw` (seabed) and `gate-real` (AQUALOC, `--ref-model pidinet-tiny-l`) as in the tagged commit, with
  `--held-out`, which they refuse unless this file exists. `--versus` names the headline spec.
- Every number is reported with a 95 % bootstrap interval over clips (seabed) or stretches (AQUALOC), 2000 draws,
  seed 0, the same draw for every method (`intervals.py`); each method's difference from the headline is a paired
  difference with its own interval.
- Feature matches (the "inliers" columns) moved by 0.02 on dev with nothing changed. They are reported with
  their intervals and are not used to say that two methods differ.

## What is claimed, and how it is read

1. **A slow detector is enough.** Headline against the detector every frame on time: "holds" if the paired
   differences keep line precision within 0.03 and flow-warping error within 0.01 of it (the unfavourable end of
   each interval). Line recall is expected lower (dev: about 0.78 against 0.82 on time at every 10th) and is
   reported as the cost.
2. **The redraw sharpens without drawing what is not there more than the alternatives do.** On the seabed set:
   width at true edges below eeye's, and the share of output edges present in the sharp reference and the
   flow-warping error better than unsharp masking and than the Canny warp, each with an interval that leaves out
   no difference. On AQUALOC: width at reference lines below eeye's, flow-warping error below unsharp masking's.
   Line precision and the false line pixels per frame are reported as they come; on dev about a third of the
   pulling line pixels are off a true outline.
3. **Labels** (measured, unmeasured, bridged): not built, not claimed.
4. **Speed.** Pi 4, `time-redraw --live --whole --luma`, 3 detector threads, frames due at 20 a second, on the
   first held-out harbour stretch (02 from 1885, 300 frames): "holds" if 19.9 frames a second or more are reached
   and the mean frame path is 50 ms or less. The 95th and 99th centile and the share of frames over 50 ms are
   reported beside it. Capture and display are not in the measurement.

## Order of the held-out run

1. Seabed test set generated on udap2 from the tagged commit.
2. `score-redraw --held-out` on it, `gate-real --held-out` on the AQUALOC stretches, on udap2.
3. The Pi 4 timing.
4. Results into `docs/RESULTS_LOG.md` as they come, whatever they are.
