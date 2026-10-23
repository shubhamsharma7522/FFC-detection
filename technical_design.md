# FFC Detection: Technical Design

Source for `technical_design.pdf` (build with `python build_design_pdf.py`).
It describes the code in `src/` as of 2026-10-19.

## 1. Problem and event definition

The input is a side-on video of one cricket delivery. The output is the frame
of **front foot contact (FFC)**: the earliest frame with visible contact
between any part of the front shoe and the pitch. Toe-first contact counts
while the heel is still raised. The frame where the foot is flat and still is
reported as **settling** and is never substituted for FFC. Success is
`|predicted − reference| ≤ 1` frame.

## 2. Inputs, outputs and conventions

- **Input.** Any OpenCV-readable video (`--input`). The FPS is read from the
  container and rejected if it is ≤ 0, NaN or > 2000; `--fps-override`
  replaces it.
- **Frame index.** Zero-based, in decode order, end to end. Frames are
  decoded sequentially, never by container seeking, which is frame-inaccurate
  for H.264.
- **Time.** `t = index / fps`. With an unverified container FPS this is a
  nominal time; frame indices do not depend on it.
- **Coordinates.** Original full-frame pixels, x to the right, y downward. An
  optional pose crop (`--pose-roi`) is mapped back by adding the ROI origin.
- **Body length (BL).** The bowler's median torso length (shoulder midpoint
  to hip midpoint). Thresholds are expressed in BL or BL/s, and windows in ms
  converted with the actual FPS.
- **Outputs.** `prediction.json`, CSV traces, the annotated video, a contact
  clip and diagnostic images (section 11).

## 3. Architecture

<!-- diagram:architecture -->

| Module | Responsibility |
|---|---|
| `video_io.py` | metadata, FPS validation, streaming and selective decode, ROI mapping |
| `pose_estimator.py` | MediaPipe PoseLandmarker (Tasks API, VIDEO mode), up to 4 poses/frame, model download |
| `tracker.py` | tracklets, bowler selection, per-frame identity status |
| `features.py` | foot tracks, label-swap resolution, smoothing, speeds, delivery phase, front foot |
| `ground.py` | stance-based local ground, independent contact ground and uncertainty |
| `ffc_detector.py` | coarse kinematic candidate search; confidence rules |
| `contact_events.py` | sole-edge arrival and the first-contact state machine |
| `contact_verifier.py` | baseline method A only (stabilisation image score) |
| `evaluation.py` | label validation, ±1-frame metric, `evaluation.csv` |
| `annotator.py` | annotated video, contact clip, diagnostic images and plots |
| `main.py` | CLI, orchestration, method comparison |

The video is decoded three times: pose extraction (also collecting
contact-sheet thumbnails), the ~150 frames around the candidates, and the
annotated video. No full-video frame buffer is kept.

## 4. Bowler tracking and front-foot identification

**Tracking.** The PoseLandmarker's per-frame pose order is not an identity.
Detections are summarised by hip centre, torso length and bounding box, then
linked greedily. A link must pass:
- a scale-ratio gate (≤ 1.5);
- a jump gate: 0.35 BL + 15 BL/s × gap.

A tracklet never bridges more than 150 ms. A frame is marked `uncertain` when
the second-best match is nearly as good.

**Bowler selection.** Among tracklets lasting ≥ 0.5 s and travelling ≥ 2 BL,
the one with the largest median scale is chosen (the near-camera bowler).
Compatible tracklets within 500 ms are chained to it. The choice is flagged
ambiguous when an overlapping rival has ≥ 0.8× its scale; `--target-roi`
overrides it. Gaps stay gaps and are never filled from another person.

On this clip: 45 tracklets; the bowler is track 44, frames 1293–2059, all 767
frames tracked, median torso 66.5 px. The distant players' torsos are
27–34 px.

**Foot identity.** MediaPipe's left/right foot labels swapped 29 times in the
bowler track. Each frame's two foot points are re-assigned to continuous
tracks A and B by minimum total displacement. The anatomical side is reported
only as the label majority and marked unverified.

**Front foot.** First the bound is located: the identity-confirmed run of at
least 40 ms where both feet are more than 0.4 BL above the local ground, with
the highest clearance. After it, the first foot to settle is the back foot
and the other is the front foot. On this clip: bound 1522–1556, back foot
settles at 1587, front foot at 1629, search window 1557–1676. The
longest-stride rule is only a fallback, because this bowler's follow-through
stride (2.15 BL) is longer than the delivery stride.

## 5. Pose features and smoothing

| Step | Setting |
|---|---|
| Foot point | heel+toe (mean x, lowest y), else heel, toe, ankle; visibility ≥ 0.25 |
| Outlier removal | Hampel filter, 60 ms window, threshold max(3·MAD, 0.15 BL) |
| Gap filling | linear for gaps ≤ 25 ms; longer gaps stay NaN |
| Foot trajectory | median 20 ms + Savitzky–Golay 30 ms, order 2 |
| Toe/heel contact tracks | 15 ms smoothing; vertical velocity by central difference over 10 ms (px/s, +down) |
| Speed | displacement over a fixed 20 ms baseline, in BL/s |

The fixed time baselines stop 1 px landmark jitter from turning into hundreds
of px/s at 240 FPS. The outlier filter removed 22 foot points on this clip,
including toe glitches at 1621 and 1628.

## 6. Local ground estimation

- **Stance samples.** Foot points of the tracked bowler moving slower than
  2 BL/s for at least 40 ms. Other people's feet are never used.
- **Fit.** At column x, a Gaussian-kernel (bandwidth 1.5 BL) weighted linear
  fit, falling back to a local constant when the samples have little x-spread.
- **Fit confidence.** `min(1, n_eff/20) · exp(−MAD / 0.1 BL)`, halved when
  only one stance segment contributes.
- **Contact ground.** The model is refitted without the front foot's own
  landing plant (samples after the bound within 0.75 BL of the landing x).
  Its uncertainty is `σ = sqrt(MAD² + ((y_full − y_independent)/2)²)`.
- **Sign convention.** `d = ground_y − y`, positive above ground. A point
  more than 0.5 BL below the ground is treated as implausible.

On this clip the independent ground at the toe is 396.7 px versus 402.1 px
from the full model, with σ = 6.4 px (0.097 BL) and confidence 0.41. The
sole actually comes to rest near 407 px, so the ground estimate is too coarse
to time contact by itself.

## 7. First-contact detection

**Sole-edge arrival (image evidence).** This uses fixed image columns across
the toe zone: 0.35 BL from the settled toe towards the heel, 28 columns here.
- **Edge.** In every consecutive original frame, the edge in each column is
  the strongest vertical intensity gradient of the shoe's polarity
  (threshold 12 grey levels/px).
- **Polarity.** Taken from the settled frames as the sign of the lowest
  strong edge, because the sole is the shoe's lowest boundary.
- **Resting row.** The column's median edge 40–80 ms after the foot settles.
- **Arrival.** A column arrives at frame t when its edge was ≥ 3 px above the
  resting row 10 ms earlier, and stays within tolerance of it for the next
  20 ms.
- **Onsets.** Strict onset = 2nd-earliest arrival at 1 px tolerance; early
  onset = earliest arrival at 2 px.
- **Unavailable.** If fewer than 3 columns arrive, or the settled frames are
  missing, the cue is unavailable. It is never set to zero.

The resting row serves only as the arrest reference for its column. Descent
and persistence are both required, which rejects static edges. Shadows are
not used.

**Landmark cues**, for toe and heel separately:
- **Geometry.** `g = exp(−max(d − tol, 0) / 0.05 BL)` with
  `tol = 0.05 BL + 2σ`. Its weight is multiplied by the ground confidence.
- **Arrest.** `a = clip(downward speed over the prior 25 ms / 3 BL/s) ·
  exp(−|vy| over the next 20 ms / 1.5 BL/s)`.

**State machine.** The contact score is
`S = Σ w·c / Σ w` over the available cues, with weights image 0.5, geometry
0.25 × ground confidence, and arrest 0.25.
- **AIRBORNE.** The lowest foot point is more than 0.15 BL beyond the
  tolerance band, and the image cue has not arrived.
- **FIRST_CONTACT.** The first frame after AIRBORNE with `S ≥ 0.5`, held for
  20 ms.
- **CONTACT / SETTLING.** CONTACT follows, then SETTLING once the whole-foot
  speed stays below 2 BL/s for 40 ms.
- **Interval.** The entry frames at thresholds 0.35 and 0.65.

Frames without a tracked identity carry no score, so a transition cannot
occur inside a gap.

![First-contact evidence on the supplied clip (outputs/contact_evidence.png)](outputs/contact_evidence.png)

## 8. Scores and confidence

Three different quantities are reported and must not be confused:
- **Contact score S** (0.778 here): a heuristic combination of cues used for
  the state transition. It is not a probability.
- **Uncertainty interval** (1625–1626): the frames between the low- and
  high-threshold entries.
- **Confidence category**: rules over evidence quality.

| Category | Rule |
|---|---|
| UNCERTAIN | identity not tracked through the event window, ambiguous bowler or front foot, no local ground, or no FIRST_CONTACT transition |
| LOW | no image evidence, interval > 3 frames, landmark-only and image onsets > 3 frames apart, or toe/heel visibility < 0.5 |
| MEDIUM | any HIGH criterion fails |
| HIGH | interval ≤ 1, onset agreement ≤ 1, independent ground with confidence ≥ 0.6 and σ ≤ 0.05 BL, visibility ≥ 0.7 |

Kinematic and stabilisation scores are not inputs to the rules, so a high
heuristic score cannot raise the category (tested). This clip is MEDIUM
because ground confidence is 0.41 and σ is 0.097 BL.

## 9. Candidate search and verification

The coarse kinematic score `q·(0.30 G + 0.40 M + 0.30 D)` is used only to
find where the landing happens. Its terms are:
- G: ground proximity;
- M: moving before × still after (40 ms windows);
- D: front-foot lead relative to the longest stride;
- q: visibility × identity factor.

Candidates come from the delivery search window, with non-maximum suppression
over 150 ms. The state machine then runs on [−100 ms, +80 ms] around the top
two candidates, in rank order, and the first window with a valid transition
gives the prediction. Here, candidate 1627 gives 1626. Candidate 1664 has no
image arrival, and the method reports that.

The previous fine verifier (`contact_verifier.py`, method A) fuses the
kinematic score with a shoe-crop "motion before vs. after" term. Both are
settling measures, and A predicts 1630. It is kept only for the comparison
in `experiments.csv`.

## 10. Evaluation

`evaluation.py` accepts a reference frame only together with a provenance
(`manual_visual_inspection` or `independent_annotator`) and within the video
range. The label is PROVISIONAL unless `--gt-confirmed` is given. Error is
`|pred − gt|`, and PASS means error ≤ 1. Without a label the status is
`NOT_EVALUATED` and any stale `evaluation.csv` is deleted. The prediction is
never written into the label field.

On this clip the reference is 1626 (confirmed frame by frame), the error is
0, and the result passes. Because the detector was developed on this clip,
this is a single-case check rather than a held-out evaluation.

## 11. Annotated outputs and diagnostics

- `annotated_video.mp4`: bowler box and status; toe point; the ground
  estimate ±σ inside the event window; distinct labels for predicted first
  contact (with confidence), the other interval frames, and the settling
  frame. The predicted frame is held for 1 s; drawn frame numbers and
  timestamps are the original ones.
- `contact_clip.mp4`: ±250 ms around the prediction at 30 FPS (about 8×
  slow motion).
- `contact_evidence.png`: per-column sole-edge offset from the resting row,
  toe/heel versus ground ±σ, and the cues and score, with the prediction,
  interval and settling marked.
- `contact_diagnostic.jpg` with `contact_frames/` (lossless PNGs): zoomed shoe
  crops with landmarks, ground band, resting rows and state.
- `contact_events.csv`: the full per-frame trace.

![Shoe crops 1623–1633 with toe (green), heel (magenta), ground ± tolerance (orange) and sole-edge resting rows (cyan) (outputs/contact_diagnostic.jpg)](outputs/contact_diagnostic.jpg)

## 12. Limitations and validation plan

- **Generalisation.** One clip, used both to develop the detector and to
  check it. Generalisation has not been established.
- **Image cue.** It needs shoe/pitch contrast at the sole, an unoccluded toe
  zone and a few settled frames. A sliding foot or heavy motion blur can make
  it unavailable, and confidence then drops to LOW.
- **Ground.** The stance-based ground is imprecise near the landing spot.
- **Bowler selection.** Assumes the bowler is the largest moving person.
- **Timing.** 848×478 H.264 blurs the shoe edge by 1–2 px, hence an
  interval. The container FPS is unverified.

Validation plan:
1. Label 20 or more deliveries (different bowlers, shoes, pitches, cameras
   and frame rates) with two independent annotators each.
2. Report the error distribution and the ±1-frame rate per method.
3. Fit the confidence rules to observed error.
4. Test low-contrast and occluded feet explicitly.

## 13. Reproducibility and testing

```
python .\src\main.py --input "<video>" --output outputs --ground-truth 1626 --gt-provenance manual_visual_inspection --gt-confirmed --contact-diag-range 1623,1633
python -m pytest -q
```

- **Environment:** Python 3.13.3, mediapipe 1.1.1, OpenCV 5.0.0, numpy
  2.3.1, scipy 1.17.1, matplotlib 3.10.3, CPU only.
- **Determinism:** a second run of the same command produced byte-identical
  CSV outputs and identical prediction, confidence and evaluation blocks.
- **Tests:** 132 pass. They cover tracking continuity and ambiguity, ROI
  mapping, FPS handling, units and FPS-scaled windows, label-swap resolution,
  ground sign and invalid estimates, first contact versus settling, raised
  heel, noisy or missing landmarks, missing image evidence, frame numbering,
  hold placement in the annotated video, confidence rules and ground-truth
  integrity.
