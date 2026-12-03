# InkSense V5 — Robust Recognition Edition

V5 fine-tunes the general 62-class classifier from the original EMNIST V3 checkpoint. The recommended path uses that new checkpoint with V4’s adaptive scan routing, standard single-view input, and validation-fitted temperature scaling. **Digits only** still uses the original MNIST V1 model. **Studio V4 comparison** and **Original V3** remain in Write. The notebook theme is preserved, with compact desktop writing controls and an optional placement box that stays out of exported images.

## Training configuration and evidence

- Three CPU epochs, 24,000 sampled training presentations per epoch, batch size 128, three PyTorch threads, seed 5125.
- AdamW with a cosine schedule from 0.00018 toward 0.00004. Checkpoint selection used a weighted score from native validation, shifted validation, and three local development drawings. The run had one epoch of early-stopping patience and completed all three epochs.
- Square-root class sampling and quarter-power loss weighting. Bounded translations, rotations, scale, shear, stroke variation, foreground intensity, and antialiasing. Native examples also use a small distillation loss from V3.
- The training presentations come from the existing training indices only. The three human drawings were reserved for checkpoint and pipeline selection. A separate partition of existing validation images calibrated each classifier independently, and another validation partition provided the audit.
- The measured training loop, including epoch validation, took **85.56 seconds**. Epoch 3 was selected. The checkpoint and scheduler can resume at the most recent completed epoch.

## Evaluation and release decision

| Cohort | Samples | V4 accuracy | V5 accuracy | V4 macro F1 | V5 macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native EMNIST validation audit | 2,480 | 75.77% | 75.32% | .7393 | .7379 |
| Shifted EMNIST validation audit | 2,480 | 57.14% | 70.04% | .5441 | .6835 |
| Clean synthetic app holdout | 372 | 70.97% | 74.19% | .6712 | .7067 |
| Mid-gray synthetic scan holdout | 124 | 70.16% | 72.58% | .6518 | .6857 |
| Synthetic browser exports | 6 | 3/6 | 4/6 | .6667 | .7778 |
| Human development captures | 3 | 0/3 | 3/3 | .0000 | 1.0000 |
| Previously recovered reports | 2 | 0/2 | 2/2 | .0000 | 1.0000 |
| Separately saved human holdout | 0 | Unavailable | Unavailable | Unavailable | Unavailable |

On the independent official test set of 116,323 glyphs, the original recorded EMNIST V3 result was **86.33% accuracy / .7545 macro F1**. V5 measured **85.45% / .7491**. The V5 model therefore trades **0.87 percentage points** of native official test accuracy for gains on shifted and application-style cohorts. This was within the predeclared release tolerance. The official test was run after profile selection.

| Official independent test metric | V3 archived | V5 measured |
| --- | ---: | ---: |
| Top-3 accuracy | 98.92% | 98.87% |
| Top-5 accuracy | 99.66% | 99.60% |
| Expected calibration error | .0261 | .0444 |
| Digits | 93.81% | 93.21% |
| Uppercase | 82.39% | 79.83% |
| Lowercase | 74.87% | 75.37% |

Shifted-audit top-3 accuracy was **85.20% → 96.09%**, top-5 accuracy **90.89% → 98.39%**, and calibration error **.0605 → .0214**. The clean synthetic holdout measured **6.33 → 6.34 ms median** and **15.38 → 15.32 ms P95** for local preprocessing and one score calculation. Absolute timings vary with image size and system load. Full results include per-class metrics, per-category accuracy, calibration bins and latency for each profile and cohort.

The V5 experiment compared baseline normalization, conditional stroke changes, enlarged glyphs, blended centering, and three controlled views. Standard single-view processing led the weighted selection criteria. The specialist experiment calibrated MNIST and EMNIST separately, then redistributed at most the existing digit probability mass when EMNIST assigned at least .48 probability to digits. That blend did not improve the weighted development/validation score and stayed out of the default path.

## Recovered failures and real input

- **H:** the same saved input changed from **4 at 37.93%** to **H at 71.60%**.
- **4:** the same saved input changed from **1 at 33.82%** to **4 at 53.28%**. Lowercase **t** is still the runner-up.
- Both labeled development 4s became **4**, at **73.05%** and **58.25%**. The third development example was **L** and also became correct. Development performance influenced selection.
- There is no separately saved human holdout. These five cases are useful checks of specific inputs. They cannot establish general human handwriting accuracy or reliability for other writers. No matched original **b → I** drawing was available.

## Artifacts and reproduction

Installed runtime weights, decision metadata, and numeric reports are in `artifacts/emnist_v5`. The original MNIST V1 and EMNIST V2/V3 weights and results were preserved. The active checkpoint and model identity are used for Grad-CAM. The resumable optimizer checkpoint is under the local, ignored `runtime/v5-training` directory.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m ml.training.finetune_studio_v5 --output runtime/v5-training --epochs 3 --images-per-epoch 24000 --threads 3
.\.venv\Scripts\python.exe -m ml.evaluation.benchmark_studio_v5 --training runtime/v5-training --output runtime/v5-audit --official
```

The same training output path and arguments resume the same run when its local development manifest has not changed. Use a fresh output directory for a changed training configuration. Evaluation uses the optional official test only after writing a frozen selection; the audit may retain V4 if a preset release bound fails.

## Verification and launch

Double-click **Launch InkSense.bat** in the Desktop project. It starts or reuses the current UI and V5 API and opens the browser once they’re ready. Close an older InkSense API console on port 8000 before using the updated launcher.

The production API supplies the active model and its result-view metadata. Intelligence reads the verified V5 report rather than estimating metrics from a UI session.


The Desktop project passed **27 backend tests**, including real cached TrOCR. The isolated Chrome regression suite passed **nine scenarios**, including the 1366 × 768 compact desktop check, DPR 2 pointer drawing, all recognition modes, V3/V4 comparison, the live-request race, Grad-CAM, OCR, batch, and model analytics. TypeScript, lint, and the production build passed.

[Compact Write workspace](screenshots/v5.2-write.png)
