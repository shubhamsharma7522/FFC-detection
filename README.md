# Front Foot Contact (FFC) Detection

Detects the frame in which a cricket bowler's front foot first touches the
pitch in a side-on video, and produces an annotated video, diagnostics and an
evaluation against a manual label.

## Problem and event definition

FFC is the **earliest frame with visible contact between any part of the front
shoe and the pitch**. Toe-first contact counts even while the heel is raised.
The later frame where the foot is flat and still is reported separately as
the *settling* frame and is never used as the FFC frame. The target accuracy
is ±1 frame against a manually verified label.

## Result on the supplied clip

| | |
|---|---|
| Video | `WhatsApp Video 2026-10-16 at 6.30.38 PM.mp4`, 848×478, 2060 frames, H.264 |
| Predicted FFC frame | **1626** (zero-based) |
| Uncertainty interval | 1625–1626 |
| Settling frame | 1629 |
| Timestamp | 6.7895 s, using the container FPS of 239.4875 (not independently verified) |
| Confidence | **MEDIUM** (rule-based category, see below) |
| Contact score | 0.778 (heuristic evidence combination, not a probability) |
| Reference label | 1626, manual frame-by-frame inspection, confirmed |
| Error | 0 frames (within ±1) |

The detector was developed while inspecting this same clip, so this is a
single-case result. It does not show that the method generalises to other
bowlers, cameras or frame rates.

## Approach

```
video ─► pose (MediaPipe, up to 4 people/frame)
      ─► tracker: link detections into tracks, pick the near-camera bowler
      ─► features: re-associate feet across MediaPipe left/right swaps,
                   toe/heel tracks, speeds in body-lengths/s
      ─► ground: local ground from the bowler's own stance phases
      ─► delivery phase: bound (both feet up) → back foot lands → front foot
      ─► coarse search: kinematic score locates the landing (discovery only)
      ─► first-contact detector (E_hybrid), on consecutive original frames:
           shoe sole-edge arrival (image) + toe/heel ground geometry
           + vertical arrest  ─► AIRBORNE → FIRST_CONTACT → SETTLING
      ─► confidence rules, evaluation, annotated video, diagnostics
```

The deciding evidence is image-based. In fixed image columns across the toe
zone, the shoe's lower edge is tracked frame by frame. A column has "arrived"
when its edge, having descended, reaches its resting row and stays there for
20 ms. The landmark geometry contributes, weighted by ground confidence; it
is too uncertain on this clip to time contact by itself. Details are in
`technical_design.pdf`.

## Setup

Python 3.13 (tested with 3.13.3 on Windows 11, CPU only). From the
`ffc-detection` directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On first run, the MediaPipe model `pose_landmarker_full.task` (~9 MB) is
downloaded to `data/`. Without network access, download it from the URL in
the error message, or pass `--model-path`.

## Run

The input video is not included in this package. Copy the supplied clip into
`data\input\`, or pass its full path to `--input`. This command reproduces
the reported result:

```powershell
python .\src\main.py --input ".\data\input\WhatsApp Video 2026-10-16 at 6.30.38 PM.mp4" --output outputs --ground-truth 1626 --gt-provenance manual_visual_inspection --gt-confirmed --contact-diag-range 1623,1633
```

For any other video:

```powershell
python .\src\main.py --input "<path\to\video.mp4>" --output outputs
```

The pre-generated results from this run are already in `outputs\`.

- **Run time:** about 2–3 minutes on CPU, most of it pose extraction.
- **Without a label:** omit the three `--gt…` flags. The evaluation is then
  `NOT_EVALUATED`.
- **`--gt-confirmed`:** pass it only when a person has checked the label on
  consecutive original-resolution frames. Without it the label is recorded as
  PROVISIONAL.

Main options (`python .\src\main.py --help` lists all of them):

| Flag | Default | Purpose |
|---|---|---|
| `--input` | required | Input video |
| `--output` | `outputs` | Output directory |
| `--method` | `E_hybrid` | Detector used for the prediction (`D_state_machine_landmarks`, `C_toe_ground_geometry` for comparison) |
| `--ground-truth`, `--gt-provenance` | none | Reference frame and how it was obtained (`manual_visual_inspection` or `independent_annotator`) |
| `--gt-confirmed` | off | Mark the label as confirmed (otherwise PROVISIONAL) |
| `--contact-diag-range` | prediction ±5 | Frames for `contact_diagnostic.jpg` and `contact_frames/` |
| `--fps-override` | none | Use when the container FPS is known to be wrong |
| `--target-roi`, `--target-frame` | none | Select the bowler manually if the automatic choice is wrong |
| `--num-poses` | 4 | People per frame passed to MediaPipe |
| `--hold-seconds` | 1.0 | Pause on the predicted frame in the annotated video |
| `--no-video` | off | Skip the video outputs |

To make a numbered frame strip for manual labelling:

```powershell
python .\src\frame_strip.py --input "VIDEO.mp4" --start 1580 --end 1650 --crop 180,250,320,180 --out outputs\manual_strip
```

## Outputs (`--output` directory)

| File | Content |
|---|---|
| `prediction.json` | Prediction, interval, settling frame, cue values at the frame, image-evidence summary, track and front-foot evidence, ground estimate and uncertainty, confidence with reasons, evaluation |
| `evaluation.csv` | Written only when a valid label is given: label, provenance, label status, error, ±1 result |
| `experiments.csv` | Methods A–E from the same run, with error against the label |
| `contact_events.csv` | Per-frame state-machine trace: landmarks, ground, distances, velocities, cues, state |
| `contact_evidence.png` | Why the frame was chosen: per-column sole-edge arrival, toe/heel vs. ground, cue scores |
| `contact_diagnostic.jpg` | Zoomed shoe crops over the diagnostic range with landmarks, ground band and state |
| `contact_frames/` | Lossless original frames for the diagnostic range |
| `annotated_video.mp4` | Full video; bowler box, toe point, ground estimate ±σ near the event, labels for first contact / interval / settling; the predicted frame is held for 1 s |
| `contact_clip.mp4` | ±250 ms around the prediction, slowed to 30 FPS |
| `diagnostic_plots.png`, `tracking_diagnostics.jpg` | Trajectories and score components; selected bowler vs. other detected people |
| `landmarks.csv`, `detections.csv`, `candidates.csv`, `fine_verification.csv` | Intermediate data; `fine_verification.csv` belongs to baseline method A only |

## Evaluation and confidence

- **Error:** `|predicted − label|`. The result passes when the error is ≤ 1
  frame.
- **Label handling:** the label is a separate input and is never derived from
  the prediction. A label without a valid provenance is rejected (exit code 6).
- **Confidence:** a category computed from evidence quality, not a
  probability.
  - UNCERTAIN: identity, front-foot or ground problems, or no contact
    transition.
  - LOW: no image evidence, an interval wider than 3 frames, or the landmark
    and image onsets more than 3 frames apart.
  - HIGH: needs a ≤ 1-frame interval, ≤ 1-frame agreement, and an
    independent, precise ground estimate.
- **This clip:** MEDIUM, because the ground near the landing spot has
  confidence 0.41 and an uncertainty of 0.097 body lengths (≈ 6.4 px).

## Limitations

- **One labelled clip.** Generalisation has not been tested.
- **Image cue requirements.** First-contact timing depends on a visible
  shoe/pitch edge and on a few settled frames after landing. If the edge
  cannot be measured, the result falls back to landmarks and confidence drops
  to LOW.
- **Ground estimate.** The local ground near the landing spot is imprecise.
  Geometry alone would place contact about 10 frames early on this clip.
- **Left/right side.** MediaPipe's left/right foot labels swapped 29 times in
  this side-on view. Feet are tracked by continuity, and the anatomical side
  is reported as unverified.
- **Bowler selection.** The automatic choice is the largest moving person.
  Use `--target-roi` if someone else is closer to the camera.
- **Timing.** Timestamps depend on the container FPS. Compression blurs the
  shoe edge by 1–2 px, hence the 1625–1626 interval.

## Tests

```powershell
python -m pytest -q
```

Result on 2026-10-19: 132 passed. `pytest.ini` adds `src` to the import path.

## Repository layout

```
src/main.py             CLI and pipeline
src/tracker.py          multi-person tracks, bowler selection
src/features.py         foot tracks, units, delivery phase, front foot
src/ground.py           local ground model and contact-ground uncertainty
src/ffc_detector.py     coarse candidate search, confidence rules
src/contact_events.py   sole-edge arrival and first-contact state machine
src/contact_verifier.py baseline method A (kept for comparison)
src/pose_estimator.py   MediaPipe Tasks wrapper, model download
src/video_io.py         metadata, FPS checks, streaming decode, ROI mapping
src/evaluation.py       label validation, ±1-frame metric
src/annotator.py        video, clip, images, plots
src/frame_strip.py      frame strips for manual labelling
tests/                  pytest suite
experiment_report.md    experiment log (methods A–E)
technical_design.pdf    design document (built from technical_design.md
                        by build_design_pdf.py)
```
