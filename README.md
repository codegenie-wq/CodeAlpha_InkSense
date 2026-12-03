
<h1 align="center">InkSense V5.2 Studio Edition</h1>
<p align="center"><strong>CodeAlpha Machine Learning Internship · Task 3</strong></p>
<p align="center">A local handwriting notebook for isolated-character recognition, editable transcription, and model analysis.</p>

![The final Write workspace with an original test drawing, ranked candidates, and its normalized model input](docs/screenshots/v5.2-write.png)

[Home](docs/screenshots/v5.2-home.png) · [Scan](docs/screenshots/v5.2-scan.png) · [Transcribe](docs/screenshots/v5.2-transcribe.png) · [Release notes](docs/RELEASE.md) · [Demo pack](assets/demos/)

## Workspaces

| Workspace | What it does |
| --- | --- |
| Write | Draw one character with pen and eraser, undo or redo, and export a clean PNG. Use live preview or save recognition results in any of five modes. |
| Scan | Upload or paste an isolated symbol. Rotate or crop it, remove detected frames and ruling lines, and compare original, cleaned, and normalized images. |
| Transcribe | Clean up paper contrast and ruling, detect and edit line regions, compare the original and cleaned page, and export editable text as TXT or PDF. |
| Batch | Queue isolated glyphs, review results, retry failures, and export CSV or JSON. |
| Intelligence | Inspect training curves, per-class metrics, calibration, available error matrices, and local dataset statistics. |
| Library and Settings | Review saved results, export history, configure retention, and set the theme and default recognition mode. |

Grad-CAM and ranked candidates are available for character predictions. Saving labeled development or held-out examples records local samples for later experiments.

## Development journey

| Release | Change |
| --- | --- |
| V1 | Trained the ten-class MNIST CNN from scratch for digit recognition. |
| V2 | Trained a separate 62-class CNN on EMNIST ByClass with the correct IDX orientation and a seeded, stratified train and validation split. |
| V3 | Fine-tuned the V2 checkpoint with inverse-square-root class weighting and evaluated it on the official independent EMNIST test set. |
| V4 Studio | Built the local notebook workspaces, including pretrained OCR, and introduced adaptive character polarity, foreground extraction, and centering with the saved V3 weights. |
| V5 Studio | Fine-tuned V3 using seeded handwriting-style variations, calibrated the scores, and selected standalone EMNIST V5 for general character recognition. MNIST V1 stayed active in Digits only. |
| V5.1 | Repaired Scan when dark frames and paper rules were mistaken for handwriting. Added automatic cleanup, frame-only and off settings, original and cleaned comparison, and a larger normalized-input preview. |
| V5.2 | Repaired Transcribe with frame and ruling suppression, illumination correction, slight straightening, and padded native-resolution line crops. Cleaned page previews, editable regions, and top-to-bottom reading order are available. Clearly separated multiline uploads can also be detected from the default mode. |

The MNIST and EMNIST CNNs were trained in this project. V3 and V5 were initialized from earlier InkSense checkpoints. **Microsoft TrOCR Small Handwritten** is a separate pretrained model used as published. InkSense loads it for transcription and does not fine-tune it. [TrOCR model card](https://huggingface.co/microsoft/trocr-small-handwritten)

## Measured results

| Model | Split | Samples | Accuracy | Macro F1 | Top 3 |
| --- | --- | --- | --- | --- | --- |
| MNIST CNN V1 | Independent MNIST test | 10,000 | 98.96% | 0.9895 | 99.94% |
| EMNIST CNN V2 | EMNIST validation | 69,794 | 85.79% | 0.7222 | 98.84% |
| EMNIST CNN V3 | Independent EMNIST test | 116,323 | 86.33% | 0.7545 | 98.92% |
| EMNIST CNN V5 | Independent EMNIST test | 116,323 | 85.45% | 0.7491 | 98.87% |

| Capture benchmark | Before | After |
| --- | --- | --- |
| Scan held-out simulated paper, 144 glyphs | 59.7% | 68.1% |
| Transcribe held-out simulated documents, character error | 80.7% | 11.5% |
| Transcribe held-out simulated documents, strict word error | 178.2% | 61.8% |
| Transcribe median warm CPU time | 1.62 s | 1.88 s |

V5 improved on shifted and synthetic application inputs while scoring 0.87 percentage points lower than V3 on the official independent EMNIST test. The frozen V5.1 Scan comparison recovered all six selected screenshots and improved held-out simulated paper accuracy from 59.7% to 68.1% across 144 examples. V5.2 recovered the wording of the two reported transcription failures. The same TrOCR model still makes punctuation, capitalization, and unusual-word errors.

[Complete metrics, cohorts and latency](docs/BENCHMARKS.md) · [V4](docs/INKSENSE-V4.md) · [V5](docs/INKSENSE-V5.md) · [V5.1](docs/INKSENSE-V5.1.md) · [V5.2](docs/INKSENSE-V5.2.md)

## Install and launch

Use Windows with Python 3.13, Node.js 24, and npm. From the checkout root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

Place authorized copies of the three runtime checkpoints at the paths below. The source release keeps all trained weights separate. The original Desktop installation already has the frozen weights.

| Required local file | Usage |
| --- | --- |
| `artifacts/mnist_v1/best_model.pth` | Digits-only recognition |
| `artifacts/emnist_v3/best_model.pth` | Legacy comparison and fallbacks |
| `artifacts/emnist_v5/best_model.pth` | V5.2 general character recognition |

Use the [frozen checkpoint checksums](docs/checkpoints.sha256) when provisioning original weights. The [model and dataset guide](docs/RELEASE.md#models-data-and-permissions) explains lawful sources and how to reproduce compatible models in a separate research workspace.

Double-click **Launch InkSense.bat** or run `.\'Launch InkSense.bat'` from PowerShell. The launcher starts the V5.2 API and the frontend, then opens [InkSense on localhost](http://localhost:5173). If a previous release is still serving port 8000, close that API console before launching V5.2.

To start the two services manually, run each command in its own PowerShell window from the checkout root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend run dev -- --host localhost --port 5173
```

The first Transcribe request obtains Microsoft’s pretrained TrOCR from its original host if it is absent from the local cache. Once cached, set `$env:HF_HUB_OFFLINE='1'` for offline transcription. Raw labeled datasets are optional for inference and supply the Dataset Workshop gallery and research scripts.

## Architecture and layout

```mermaid
flowchart LR
    A["React · Write, Scan, Batch, Transcribe"] --> B["FastAPI · Pillow decode"]
    B --> C["OpenCV · glyph cleanup"] --> D["PyTorch CNNs · candidates and Grad-CAM"]
    B --> P["OpenCV · document cleanup and line regions"] --> E["Pretrained TrOCR · editable transcript"]
    D --> H[("Local SQLite history")]
    E --> H
    B --> F["Saved experiment metrics"]
```

| Path | Contents |
| --- | --- |
| `backend/` | FastAPI, decoding, OCR routes, analytics, and SQLite storage |
| `frontend/` | React and TypeScript app, Vite build, and locked dependencies |
| `ml/` | PyTorch models, OpenCV preprocessing, evaluation, and research training scripts |
| `artifacts/` | Saved metrics, experiment metadata, class mappings, and local checkpoint slots |
| `assets/demos/` | Audited recording inputs and observed predictions |
| `docs/` | Final screenshots, benchmark provenance, development reports, and release notes |
| `tests/` | API and Chrome regression tests |
| `runtime/` | Ignored history, labeled samples, and local diagnostic files |

The running API exposes [Swagger documentation](http://127.0.0.1:8000/docs). Image endpoints accept static PNG, JPEG, WebP, and BMP, up to 10 MiB and 16 megapixels with an 8192-pixel side limit.

## Verification

The frozen installation passed **41 Python tests**, including genuine cached TrOCR inference and recovered Scan and Transcribe inputs. Chrome passed the nine shared workspace scenarios and both targeted regression suites. TypeScript, lint, production build, and the Python package consistency check passed. [Verification commands and fixture requirements](docs/RELEASE.md#verification)

## Scope and attribution

Scan expects an isolated glyph. Similar shapes such as `4` and `t` can still be ambiguous. Transcribe performs best on single-column handwriting with distinct lines. The capture benchmarks include simulated inputs and selected regression cases. There is no independent local handwriting-photo holdout.

See the [release rights and attribution](docs/RELEASE.md#models-data-and-permissions) for model, dataset, and screenshot provenance. Saved uploads and local history stay outside the repository.
