# InkSense V5.1 Scan repair

## What failed

Recognition history had six distinct inputs and a duplicate 4 submission. The original PNGs were recovered from the local Screenshots folder using the saved filenames and dimensions. Replaying the originals reproduced every saved prediction and confidence. None has the same SHA-256 as a demo PNG.

The browser forwards the original bytes when rotation and crop are untouched. A deliberate edit is rendered to PNG before upload. The server decodes the image, applies EXIF orientation and composites transparency over white. Browser tests confirmed the untouched-file behavior on both sets of images.

Write starts with a clean canvas. Dark screenshot borders contaminated the Scan polarity estimate. On H, the mask kept the light paper. On 4, b, R and 7, local contrast correction and component filtering kept bright wedges and frame fragments. The bounding box and centered 28 × 28 tensor then described the wrong foreground. A already had a usable crop. The original demo check used different files and reported three digits in Digits only mode. Those examples are now verified with the browser default of All 62, with the alternate digit-only results listed separately.

## Repair

Scan estimates polarity using interior pixels before identifying frames. It trims near-full spans at the edge, with a guard for an isolated edge attached to a glyph. Automatic mode also detects thin near-page-width rules. It interpolates the underlying paper across the rules and retains darker ink and stroke crossings. When a frame or rules are detected, the V4 illumination, thresholding, component, scaling and centering stages process the cleaned region. These stages retain nearby disconnected ink, preserve aspect ratio and adapt especially thin or thick strokes. The bounding box is returned in original input coordinates. Clean inputs use their previous preprocessing routes, as do Write and Batch.

The Scan UI includes **Automatic**, **Remove borders only**, and **Off**. The manual crop, rotation and mode controls feed inference. The **cleaned** stage compares the cleaned image with the original, and the Zoom control expands the normalized input up to 5×.

## Recovered screenshot results

V3 + existing V4 means the previous adaptive V4 production routing. MNIST applies to the digit cases.

| Expected | V5 before | V5.1 after | V3 baseline | V3 + existing V4 | V3 + updated | MNIST before | MNIST after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H | B (80.39%) | H (94.39%) | B (46.21%) | B (46.21%) | H (71.88%) | — | — |
| A | A (82.74%) | A (82.74%) | A (27.07%) | A (27.07%) | A (27.07%) | — | — |
| 4 | a (30.62%) | 4 (99.46%) | a (50.50%) | 1 (16.27%) | 4 (98.14%) | 2 (75.00%) | 4 (99.52%) |
| b | Z (24.09%) | b (99.67%) | B (83.90%) | i (37.92%) | b (99.56%) | — | — |
| R | z (46.82%) | R (99.57%) | B (95.55%) | t (62.49%) | R (98.67%) | — | — |
| 7 | t (65.03%) | 7 (96.24%) | a (67.51%) | t (76.58%) | 7 (95.29%) | 4 (57.64%) | 7 (100.00%) |

The before and after comparison (local runtime only) shows the originals, masks, cropped glyphs, normalized inputs and top five predictions. The evaluation JSON (local runtime only) records alternatives, confidence, crop bounds and timings. These files and the source screenshots are stored under the ignored local runtime folder.

## Paired regression benchmark

The benchmark used the same PNG bytes and CNN checkpoints before and after. The baseline used the previous production route with cleanup Off. The stratified official test cohorts use fixed seeds and exclude curated demo indices. Simulated development uses separate glyphs from the official training splits. Simulated held-out uses official test glyphs under a separate seed. The screenshot and opt-in cohorts are local development evidence. Times are CPU API wall-clock milliseconds. Diagnostics are enabled for the demo and recovered cases.

| Cohort | n | Accuracy | Macro F1 | Top 3 | Median ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| curated demo character originals | 15 | 100.0% → 100.0% | 1.000 → 1.000 | 100.0% → 100.0% | 16.9 → 20.6 | 40.9 → 24.1 |
| MNIST official test clean | 20 | 85.0% → 85.0% | 0.847 → 0.847 | 90.0% → 90.0% | 8.5 → 9.9 | 10.4 → 11.7 |
| MNIST simulated paper development | 20 | 65.0% → 85.0% | 0.713 → 0.880 | 80.0% → 100.0% | 8.3 → 9.7 | 11.0 → 12.8 |
| MNIST simulated paper development, standard V4 candidate | 20 | 65.0% → 85.0% | 0.713 → 0.880 | 80.0% → 100.0% | 8.3 → 9.6 | 11.0 → 13.1 |
| MNIST simulated paper held-out | 20 | 60.0% → 75.0% | 0.630 → 0.760 | 80.0% → 95.0% | 9.0 → 11.3 | 20.7 → 26.8 |
| EMNIST official test clean | 124 | 71.8% → 71.8% | 0.676 → 0.676 | 94.4% → 94.4% | 9.6 → 11.2 | 12.3 → 13.6 |
| EMNIST simulated paper development | 124 | 66.9% → 75.8% | 0.646 → 0.734 | 80.6% → 94.4% | 10.7 → 12.9 | 18.4 → 24.4 |
| EMNIST simulated paper development, standard V4 candidate | 124 | 66.9% → 75.8% | 0.646 → 0.733 | 80.6% → 94.4% | 10.7 → 12.9 | 18.4 → 20.7 |
| EMNIST simulated paper held-out | 124 | 59.7% → 66.9% | 0.560 → 0.643 | 82.3% → 94.4% | 11.3 → 13.7 | 16.9 → 22.8 |
| synthetic handwriting-style glyphs | 10 | 70.0% → 90.0% | 0.667 → 0.900 | 70.0% → 90.0% | 10.4 → 11.5 | 16.4 → 15.5 |
| local opt-in development | 8 | 50.0% → 100.0% | 0.467 → 1.000 | 50.0% → 100.0% | 23.3 → 19.4 | 43.3 → 53.4 |
| local opt-in heldout | 0 | — | — | — | — | — |
| reported screenshots (selected regressions) | 6 | 16.7% → 100.0% | 0.167 → 1.000 | 16.7% → 100.0% | 28.5 → 26.2 | 31.6 → 28.9 |

### Held-out capture effects

| Simulated input | Count | Correct before → after | Top 3 before → after |
| --- | ---: | ---: | ---: |
| frame | 18 | 1 → 13 | 5.6% → 100.0% |
| horizontal rules | 11 | 9 → 10 | 100.0% → 100.0% |
| vertical rules | 23 | 15 → 14 | 87.0% → 91.3% |
| gray shadow | 22 | 16 → 16 | 100.0% → 100.0% |
| thin | 19 | 10 → 10 | 84.2% → 84.2% |
| thick | 20 | 12 → 12 | 95.0% → 95.0% |
| rotated | 13 | 10 → 10 | 100.0% → 100.0% |
| off-center | 18 | 13 → 13 | 88.9% → 88.9% |

The standard and adaptive-stroke V4 candidates tied on development top-1 accuracy. The adaptive version gave a small EMNIST macro F1 gain and retained thin strokes in the recovered crops. It runs only after Scan detects paper artifacts. All four benchmark blanks now return HTTP 422, including the frame-only and rule-only cases that previously received labels.

## Demo pack and verification

- The manifest covers all 29 demo PNGs and preserves their checksums. Chrome confirmed the unchanged bytes, settings, predictions and confidences for 25 character and batch glyphs, plus blank rejection. The same default Scan check records the three document PNGs as out-of-scope character inputs. Their intended transcriptions were verified through the document endpoint. The sentence output still includes an extra space before the period. [Demo manifest](../assets/demos/manifest.json)
- The challenging t remains marked uncertain. The default digit 4 is marked for review. The recording guide identifies these cases and the more reliable examples. [Recording guide](../assets/demos/README.md)
- All 37 automated Python tests passed, including actual TrOCR inference and the six recovered Scan cases. The preprocessing figure script ran with a noninteractive renderer.
- The existing Chrome suite passed all nine scenarios, including Write pointer input at device pixel ratio 2, thin and thick brushes, recognition modes, label saving, live response ordering and exports. The Scan-specific suite verified exact-byte uploads, diagnostics, zoom, cleanup settings, mode selection, rotation and crop. TypeScript, lint and the production build passed.

## Limits and training decision

The strongest held-out gain is on framed scans. Vertical ruling removal reduced top-1 performance by one sample in this benchmark while improving top-three results. Gray shadows, small rotations and unusual stroke widths still cause errors. The clean official test cohorts retained their previous accuracy. The selected screenshots and opt-in development cases are small samples, and there are zero independent local held-out cases.

The existing CNN handles all six reported images once preprocessing isolates the glyph, so these failures do not justify further training. A larger labeled set of real scans held out from development would be needed to establish whether training could address the remaining errors. No training or GitHub publication took place.

To repeat the benchmark, run this command from the project directory with the local datasets and research dependencies installed. The history and sample options are only needed for the private cohorts.

`./.venv/Scripts/python.exe -m ml.evaluation.benchmark_scan_v51 --out runtime/v51-repeat --history-source runtime/v51-diagnostics --local-samples runtime/studio-samples`
