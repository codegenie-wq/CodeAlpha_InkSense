
# InkSense V5.2 Studio Edition release notes

## Release scope

Development is frozen after the owner's manual acceptance of Write, Scan and Transcribe. V5.1 fixed screenshot borders and paper ruling in Scan. V5.2 added document cleanup, native-resolution line cropping, line detection with manual region editing, and original and cleaned previews. The application retains its V5 character checkpoints and Microsoft’s pretrained TrOCR Small Handwritten model.

The intended destination is the existing [CodeAlpha_InkSense repository](https://github.com/codegenie-wq/CodeAlpha_InkSense). Publish from the audited **InkSense V5.2 Release** checkout. The Desktop project contains the live runtime, full local demo pack, and checkpoint files. [Final benchmark results](BENCHMARKS.md)

## Models, data and permissions

| Material | Release treatment |
| --- | --- |
| MNIST V1 and EMNIST V2, V3 and V5 checkpoint binaries | The original best and resume checkpoints stay local. The public source includes checksum references and research code. The available dataset terms and guidance do not establish a clear basis for distributing these trained binaries as part of this release. |
| MNIST raw dataset | Obtain it from its authorized source. The distributed demo digit PNGs retain CC BY-SA 3.0, attribution and transformation notes in the manifest. |
| EMNIST ByClass | Obtain the original dataset through NIST or its publisher. The publisher records CC BY-ND 4.0. The source release excludes the raw dataset, extracted letter demo PNGs and raw glyph montages. Aggregate metrics, label mappings and split indices are included. |
| TrOCR Small Handwritten | The runtime fetches the pretrained model from Microsoft’s official Hugging Face model page. Weights, model caches and tokenizer files are not vendored. |
| Synthetic documents and release screenshots | Document text is original test material rendered to bitmap using the local Windows Segoe Script font. Screenshots use original test drawings or the synthetic document fixtures. No font files or personal uploads are distributed. |

[MNIST terms](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [EMNIST rights record](https://researchdata.edu.au/extended-mnist-emnist-dataset/2368050) · [NIST download](https://www.nist.gov/itl/products-and-services/emnist-dataset) · [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) · [Creative Commons AI guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) · [TrOCR model card](https://huggingface.co/microsoft/trocr-small-handwritten) · [Microsoft font output guidance](https://learn.microsoft.com/en-us/typography/fonts/font-faq)

### Provisioning or reproducing the models

For the exact frozen application, obtain the three weights listed in the [installation guide](../README.md#install-and-launch) from an authorized source and verify the [SHA-256 manifest](checkpoints.sha256). The V2 slot is historical. The [original model card](https://huggingface.co/microsoft/trocr-small-handwritten) is the download route for TrOCR.

If your dataset terms and applicable permissions allow local research, you can obtain the data directly and reproduce compatible classifiers in a **separate research checkout**. The V1, V2 and V3 training entry points overwrite outputs within their own experiment folders. A separate checkout protects the frozen installation. The V5 recipe depends on the V1 and V3 checkpoints, the V2 split and its own augmentation run. Three private development examples contributed to the historical selection score, so a public rerun should use a separately collected lawful set or leave that cohort empty. Reproduction can create compatible weights and new metrics. The archived hashes identify only the original weights.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv\Scripts\python.exe -c "from torchvision.datasets import MNIST, EMNIST; MNIST('data', download=True); EMNIST('data', split='byclass', download=True)"
.\.venv\Scripts\python.exe -m ml.training.train_mnist
.\.venv\Scripts\python.exe -m ml.training.train_emnist
.\.venv\Scripts\python.exe -m ml.training.finetune_emnist
.\.venv\Scripts\python.exe -m ml.training.finetune_studio_v5 --output runtime/reproduced-v5 --epochs 3 --images-per-epoch 24000 --threads 3
.\.venv\Scripts\python.exe -m ml.evaluation.benchmark_studio_v5 --training runtime/reproduced-v5 --output runtime/reproduced-audit --official
```

The V5 benchmark writes a candidate report and deployment decision under the requested local directory. Activate a reproduced candidate only after verifying its own evaluation and decision against the supplied scripts. V5.1 and V5.2 were preprocessing patches and use those same runtime CNN and OCR weights.

## Demonstrations

The full 29-image local manifest was replayed in final Chrome. Every PNG was checked in Scan using the default All 62 and Automatic settings. Three alternate Digits-only cases were checked. The three document PNGs were also run in their native Transcribe layouts, and all ten batch labels were verified in the native queue. The manifest stores actual text and confidence, including the spacing before some OCR punctuation. The public manifest lists only the assets shipped in the rights-audited source checkout.

[Demo manifest and guide](../assets/demos/) · [Final screenshots](screenshots/)

## Verification

| Check | Result |
| --- | --- |
| Python application tests with cached TrOCR and the private originals | **41 passed** |
| Shared Chrome workspace suite | **9 scenarios passed** |
| Chrome Scan suite | Six recovered uploads, all demo probes, cleanup and digit settings, zoom, crop, rotation |
| Chrome Transcribe suite | Both recovered failures, both prior successful examples, original and cleaned previews, multiline fallback and edited regions |
| Release demo browser replay | 29 Scan probes, 3 alternate Digit-only cases, 3 Transcribe inputs, 10 Batch outputs |
| TypeScript, lint, and Vite production build | Passed |
| Python package consistency | Passed |

The Python suite counted the private recovery inputs and real OCR tests. Public-only runs can skip fixture-dependent tests. The existing shared Chrome suite requires local EMNIST IDX data for its dataset gallery check. Chrome integration uses the production preview and a test API.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
$env:INKSENSE_TEST_OCR='1'
.\.venv\Scripts\python.exe -m pytest -q tests
npm.cmd --prefix frontend exec -- tsc -b frontend
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
node tests/browser-v4.mjs
node tests/browser-scan-v51.mjs
node tests/browser-transcribe-v52.mjs
```

Start the API with `$env:INKSENSE_HISTORY_DB` and `$env:INKSENSE_SAMPLE_DIR` set to throwaway paths before the browser runs. Set `INKSENSE_BROWSER_URL` to your frontend preview URL and `INKSENSE_CHROME_PATH` if Chrome is installed outside its default location. The private recovery suites accept `INKSENSE_SCAN_REGRESSION_DIR` and `INKSENSE_DOCUMENT_REGRESSION_DIR`. The Transcribe Chrome suite requires its private recovery folder.

## Publication inventory

The public checkout omits private samples, local databases, raw datasets, unverified binaries, historical screenshots, dependency trees, build output and caches. It retains numeric aggregates from the saved evaluations. Per-input records tied to local development or history were removed from the exported V5 report copy. The Desktop original report and checkpoints are preserved. Use the inventory report supplied alongside the checkout to cross-check the files before publishing.

The source, metrics and cleared media are ready for manual publication. A fresh checkout requires provisioned CNN weights before the API starts.
