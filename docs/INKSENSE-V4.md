# InkSense V4 recognition notebook

## What the saved inputs showed

Two user-reported errors were recovered from the local recognition history as full-size 640 Ã— 400 grayscale inputs. The expected labels come from the userâ€™s report.

| Intended character | Original result | Ink on bottom row | Foreground in the normalized tensor |
| --- | --- | ---: | ---: |
| H | 4 at 37.93% | 14 pixels | 7.40% |
| 4 | 1 at 33.82% | 5 pixels | 7.91% |

These samples both touch the bitmap edge. Their tensors are centered, with centers of mass within about 0.002 pixels of (13.5, 13.5). Their 85th-percentile stroke radius statistic is about 0.96 pixels. The reference median is 1.91 pixels and 21.68% foreground, measured using 372 authentic EMNIST ByClass glyphs from the existing validation split. The examples show a stroke-density mismatch and edge contact. They cannot establish which missing or ambiguous strokes caused each classifier decision. The reported lowercase b example did not have a matching saved drawing.

The drawing view in the original app used a 640 Ã— 400 bitmap and matching CSS aspect ratio. The pointer transformation was proportional and the CSS guide dots were excluded. Transparent input was composited on white. Torch loads the same checkpoints and ByClass label mapping. EMNIST benchmark input is transposed once from IDX into the training orientation. Application input is already upright.

Replaying the two recovered images still gives the original errors through the V4 default route. The experimental stroke-width variant reads the 4 correctly, and reads the H as lowercase h. These two selected failures cannot estimate human handwriting accuracy. The opt-in held-out application set needs independent samples.

## Preprocessing and inference

The old foreground polarity rule flipped at a fixed border brightness of 127.5. Synthetic dark ink on mid-gray paper reproduced the issue. V4 chooses a foreground polarity from border and ink contrast. Its adaptive path estimates uneven paper brightness, filters distant dust using connected components, preserves nearby disjoint ink such as dots, and uses aspect-preserving grayscale resampling and constrained centering. The UI flags ink that touches an image boundary. It shows the actual normalized tensor and keeps confidence, candidate gap, and review status distinct.

Clean inputs use the validated legacy normalization. The adaptive path is used when border contrast is uneven or the original polarity decision conflicts with observed ink contrast. The original pipeline remains selectable in Write. Two controlled rotations/translations and two scale/translation views were tested through probability aggregation. A conditional thickening/thinning variant was also tested. These alternatives are benchmark profiles. They did not justify enabling the extra transformations globally.

The original confidence / candidate-gap cutoffs remain heuristic. Their implications can be checked in the benchmark JSON by flags, sample counts and correct results. Edge contact now prevents a clear-lead flag. No confidence value is presented as a guarantee.

## App-input measurements

All figures here are from measured model outputs. Latency is the median local CPU prediction time with preprocessing and no Grad-CAM or network transfer. Counts include all fixtures in each row.

| Cohort | Count | Baseline accuracy | V4 accuracy | Baseline macro F1 | V4 macro F1 | Median ms, baseline → V4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean synthetic development | 372 | 76.88% | 76.88% | .7200 | .7200 | 4.26 → 4.49 |
| Clean synthetic holdout | 372 | 70.97% | 70.97% | .6712 | .6712 | 3.73 → 4.27 |
| Mid-gray synthetic scan development | 124 | 1.61% | 74.19% | .0005 | .6792 | 2.29 → 5.11 |
| Mid-gray synthetic scan holdout | 124 | 1.61% | 70.16% | .0005 | .6518 | 2.13 → 4.56 |
| Synthetic browser pointer fixtures | 6 | 3 of 6 | 3 of 6 | .6667 | .6667 | 33.44 → 35.56 |

On the scan holdout, the adaptive five-view variant scored 69.35% versus 70.16% for single-view routing. Universal adaptive five-view inference also fell from 70.97% to 68.28% against baseline on clean holdout. Conditional stroke-width adjustment alone scored 69.09% on the clean holdout and 4 of 6 on the browser fixtures. The browser subset is too small to select a default. Among V4 scan-holdout results flagged as clear leads, 64 of 70 were correct. The clean holdout had 182 correct out of 198 clear leads. These are synthetic observations and provide no calibrated real-world guarantee.

Local results are in `runtime/v4-benchmark/results.json`. The benchmark also generates the figure `runtime/v4-benchmark/input-diagnostics.png`, including synthetic PNGs exported by the real browser when those fixtures have been generated. The selected original recordings and their diagnostics stay local under `runtime/v4-benchmark`.

## Reproduce and collect real inputs

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m ml.evaluation.benchmark_studio
.\.venv\Scripts\python.exe -m ml.evaluation.compare_saved_drawings 9:H 10:4
```

Use **Write â†’ Correct or save a labeled sample**. Select a candidate or type the intended symbol. Save development examples when iterating on the pipeline. Collect held-out examples from a separate session or writer, save them before looking at the prediction, and reserve them for final evaluation. Include all 62 symbols and vary writer, input device, position, size, and pen width. Scan also accepts a correction for an analyzed image. Storage is local under `runtime/studio-samples`, with case-safe directories for labels and separate directories for development and held-out inputs. The benchmark emits accuracy, macro F1, per-class precision/recall/F1, latency percentiles, and selected errors for each supported cohort. Macro F1 uses labels present in the cohort, so check class coverage before interpreting a small sample.

Synthetic fixtures are font-rendered or driven by programmatic pointer trajectories. The scan stress set deliberately targets a low-contrast paper polarity failure. The browser figures are actual exported PNGs. The 372-glyph EMNIST cohort is used as an authentic dataset shape reference, separate from the app-input cohorts. The original independent-test artifacts and results are unchanged. The two selected user examples stay in ignored runtime storage.

## Optional fine-tuning

The unresolved H/4/b reports and absent independent application sample coverage justify collecting labels first. Once there is adequate development data and an independent held-out set, the staged CPU script can assess a candidate initialized from EMNIST V3. It reuses the existing training/validation split, balances classes, applies seeded mild affine and pen-width/noise variation, optionally includes only development captures, and saves a separate checkpoint only on a validation macro-F1 gain. Compare any candidate separately on the untouched application holdout before replacing the runtime model.

```powershell
.\.venv\Scripts\python.exe -m ml.training.finetune_studio_v4 --help
```

## Launch

Double-click **Launch InkSense.bat**. It uses the installed Python environment and Node dependencies. Alternatively, run `./.venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and `npm.cmd --prefix frontend run dev -- --host localhost --port 5173` in separate PowerShell windows.

The browser test uses a local Chrome installation and optional Playwright. Point it at an isolated frontend with its proxy pointed to a test API, set the backendâ€™s `INKSENSE_HISTORY_DB` and `INKSENSE_SAMPLE_DIR` to temporary paths, and set `INKSENSE_BROWSER_URL` in the browser test shell. Generate PNGs and screenshots by running `node tests/browser-v4.mjs`. Fixture outputs go under `runtime` by default.


## Files and verification

- API and recognition · `backend/main.py`, `backend/samples.py`, `ml/recognition/engine.py`, `ml/preprocessing/character_v4.py`.
- Evaluation and staged training · `ml/evaluation/benchmark_studio.py`, `ml/evaluation/compare_saved_drawings.py`, `ml/training/finetune_studio_v4.py`.
- Frontend · `frontend/public/favicon.svg` and the app shell, Write, Scan, Transcribe, Batch, Intelligence, Library, sample collection, API types, result controls, and notebook styles in `frontend/src`.
- QA and delivery · `tests/test_v4_recognition.py`, `tests/browser-v4.mjs`, the launcher, README, this report, and the Home, Write, and dark mobile screenshots.

The Python suite passed 24 tests, including actual cached TrOCR inference. Eight browser scenarios passed with a real local API and Chrome, including superseded live responses, DPR 2 pointer exports, all five modes, theme and responsive layouts, and downloads. TypeScript, lint, and the Vite production build passed. Original training, experiment, and checkpoint files were checksum-verified.
