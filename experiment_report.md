# Experiment report: FFC detection on the supplied clip

Date: 2026-10-19. Code: `src/` as of this report. All numbers come from one
pipeline run and were reproduced byte-for-byte in a second run (section 7).

## 1. Objective

Find the earliest frame in which any part of the bowler's front shoe visibly
contacts the pitch. Toe-first contact counts; the frame where the foot is flat
and still ("settling") does not. The run succeeds if
`|predicted − reference| ≤ 1` frame.

## 2. Data and reference label

| Item | Value |
|---|---|
| Video | `WhatsApp Video 2026-10-16 at 6.30.38 PM.mp4` |
| Resolution / codec | 848×478, H.264 |
| Frames | 2060, indexed from 0 in decode order |
| FPS | 239.4875 from the container. Not verified as the capture rate; timestamps are conditional on it |
| Bowler | Track 44, frames 1293–2059, 767/767 frames `tracked`, median torso 66.5 px, no comparable rival track |
| Front foot | Second foot to land after the pre-delivery bound (bound 1522–1556; back foot settles 1587, front foot 1629). Anatomical side unverified: MediaPipe left/right labels swapped 29 times |
| Reference | Frame 1626, `manual_visual_inspection`, confirmed frame by frame by the user on original-resolution frames |

The same clip was used to develop the detector and to label the event. The
result below is therefore a single-case check, not a held-out evaluation.

## 3. Methods compared

All five run in the same invocation on the same pose data and decoded frames.

| Method | What it does (from the code) |
|---|---|
| `A_baseline_fused_stabilisation` | The previous pipeline. Coarse kinematic score fused with an image term that measures shoe-crop motion before vs. after each frame (`contact_verifier.py`): `0.65·kinematic + 0.35·E`, argmax within ±60 ms of the top 3 coarse candidates. |
| `B_kinematic_only` | Top coarse candidate: `q·(0.30·G + 0.40·M + 0.30·D)` over the delivery window. G = ground proximity, M = moving-then-still, D = stride; q = visibility × identity. |
| `C_toe_ground_geometry` | State machine using only toe/heel distance to the local ground (tolerance 0.05 BL + 2σ). |
| `D_state_machine_landmarks` | State machine with geometry plus landmark vertical arrest (downward speed before, near-zero after). |
| `E_hybrid` | D plus the sole-edge image cue: per-column arrival of the shoe's lower edge at its resting row, with descent before and 20 ms persistence after. Default method. |

C, D and E use the window [−100 ms, +80 ms] around the top coarse candidate
(1627), i.e. frames 1603–1646. Entry to FIRST_CONTACT needs score ≥ 0.5 for
20 ms after a confirmed AIRBORNE state.

## 4. Results

| Method | Predicted | Interval | Error vs 1626 | ±1 frame | Notes |
|---|---|---|---|---|---|
| A baseline | 1630 | 1629–1630 | 4 | fail | Picks the frame where the heel side settles |
| B kinematic | 1627 | – | 1 | pass | A settling-driven peak; passes by proximity, not by detecting contact |
| C geometry | 1616 | 1616–1617 | 10 | fail | Ground σ ≈ 6.4 px widens the tolerance to ≈ 16 px, so the band is entered early |
| D landmarks | 1627 | 1625–1627 | 1 | pass | Toe vertical arrest is blurred by landmark noise |
| **E hybrid** | **1626** | **1625–1626** | **0** | **pass** | Settling reported separately at 1629 |

E_hybrid at the predicted frame (`prediction.json`):
- contact score 0.778 (heuristic);
- image cue 1.0, with strict onset 1626 and relaxed onset 1625; 26 of 28
  toe-zone columns arrived;
- geometry cue 1.0 with a tolerance of 16.2 px;
- arrest cue 0.24;
- landmark-only onset 1627, one frame after the image onset.

## 5. Why the hybrid method, and what decides 1626

Per-frame values are in `outputs/contact_events.csv`. The pictures are
`contact_evidence.png` and `contact_diagnostic.jpg`.

- **1624–1625.** The toe-end sole edge is still descending: 4–5 px, then
  2–3 px above its resting row. At the strict 1 px tolerance it has not
  arrived. At 1625 it is within the relaxed 2 px tolerance, which is why 1625
  is the lower bound of the interval.
- **1626.** The toe-end columns reach the resting row and stay there for the
  next 20 ms. This is the earliest frame with image evidence of contact, and
  the state machine enters FIRST_CONTACT here.
- **1627–1628.** Columns further toward the heel arrive: the foot is rolling
  down after toe contact. The coarse score peaks at 1627 because its ground
  and stillness terms favour the foot reaching its resting level.
- **1629.** Whole-foot speed drops below 2 BL/s and stays there for 40 ms,
  so this is SETTLING. Method A's image term peaks at 1630–1631 for the same
  reason, which is why the baseline was 4 frames late.

The hybrid is preferred because it is the only method whose timing comes
from a direct observation of the shoe meeting the pitch. Geometry alone fails
on this clip, and the kinematic and baseline methods measure settling by
construction.

## 6. Failure modes and uncertainty

- **Ground.** The ground model that excludes the front foot's own plant
  estimates 396.7 px at the toe, the full model 402.1 px, and the sole
  actually rests at about 407 px. Confidence is 0.41 and σ ≈ 0.097 BL, which
  is why confidence is MEDIUM rather than HIGH.
- **Resolution.** At 848×478 with H.264, the shoe edge is blurred by 1–2 px.
  1625 cannot be ruled out from the pixels alone.
- **Foot identity.** MediaPipe left/right labels swap in this view. Feet are
  re-associated by continuity; two single-frame toe glitches (1621, 1628)
  were removed as outliers.
- **Tracking.** The automatic bowler choice (largest moving person) was
  unambiguous here, but would fail if another person were closer to the
  camera. `--target-roi` is the manual fallback.
- **Frame rate.** The container FPS is unverified, so timestamps are nominal.
  Frame indices are unaffected.
- **Validation.** One clip, developed and checked on the same footage.

## 7. Reproducibility

Command (PowerShell, from `ffc-detection/`):

```powershell
python .\src\main.py --input "C:\Users\shubh\Downloads\WhatsApp Video 2026-10-16 at 6.30.38 PM.mp4" --output outputs --ground-truth 1626 --gt-provenance manual_visual_inspection --gt-confirmed --contact-diag-range 1623,1633
```

- **Environment:** Python 3.13.3, mediapipe 1.1.1, OpenCV 5.0.0, numpy 2.3.1,
  scipy 1.17.1, matplotlib 3.10.3, CPU only. Run time was about 140 s.
- **Reproduction:** the same command was run into a separate directory. The
  `prediction`, `confidence` and `evaluation` blocks were identical, and so
  were `experiments.csv`, `contact_events.csv`, `candidates.csv`,
  `fine_verification.csv`, `evaluation.csv`, `landmarks.csv` and
  `detections.csv` (byte-identical).
- **Tests:** `python -m pytest -q` → 132 passed.

## 8. Conclusion

On this clip, the hybrid detector places first contact at frame 1626
(interval 1625–1626), matching the confirmed manual label. The previous
stabilisation-based pipeline was 4 frames late. The fix comes from measuring
contact directly instead of measuring when the foot stops moving.

What remains unproven:
- performance on other bowlers, pitches, lighting, shoes and frame rates;
- whether the image cue holds up with low contrast or occlusion;
- a calibrated confidence measure.

All three need more labelled deliveries.
