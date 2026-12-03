# InkSense V5.2 recording sample pack

The public pack ships 15 PNGs from the 29-image pack verified in the final V5.2 Chrome build. The fourteen EMNIST letter PNGs stay local. Scan used All 62 and Automatic cleanup. All three document PNGs were also verified in Transcribe and all ten Batch files in the actual queue. The examples are curated for recording.

## Recording sequence

1. Open **Scan** and use [digit 2](character-scan/digit-2.png) to show the normalized input and Grad-CAM.
2. Use [the digit 4 on mid-gray paper](character-scan/gray-paper-4.png) to show adaptive preprocessing.
3. Use [digit 4](character-scan/digit-4.png) to show review status, then [blank paper](character-scan/blank-paper.png) to show a rejected input.
4. In **Transcribe**, choose page mode for the [two-line synthetic document](document-transcription/synthetic-multiline.png). The [word](document-transcription/synthetic-word.png) and [sentence](document-transcription/synthetic-sentence.png) use line mode.
5. In **Batch**, select the three included digit PNGs. The table records default Scan, and the manifest also lists the native Batch outputs.

[Machine-readable manifest](manifest.json) includes the actual predictions, model identities, candidate probabilities, source indices, transformations, and file checksums.

## Character scans

Use **Digits only** to demonstrate MNIST CNN V1. The manifest lists those alternate results for the three digit examples. The default 4 result is marked for review.

| File | Expected | Observed | Mode | Purpose |
| --- | --- | --- | --- | --- |
| [digit-2.png](character-scan/digit-2.png) | 2 | 2 · confident (97.01%) | All 62 | Show the default digit prediction and compare with Digits only. |
| [digit-4.png](character-scan/digit-4.png) | 4 | 4 · review (57.25%) | All 62 | Show the default digit prediction and compare with Digits only. |
| [digit-7.png](character-scan/digit-7.png) | 7 | 7 · confident (99.96%) | All 62 | Show the default digit prediction and compare with Digits only. |
| [thin-stroke-7.png](character-scan/thin-stroke-7.png) | 7 | 7 · confident (98.74%) | All 62 | Compare the normalized input for a fine pen stroke. |
| [thick-stroke-2.png](character-scan/thick-stroke-2.png) | 2 | 2 · confident (83.18%) | All 62 | Compare the normalized input for a broad pen stroke. |
| [gray-paper-4.png](character-scan/gray-paper-4.png) | 4 | 4 · confident (99.44%) | All 62 | Show adaptive scan preprocessing on mid-gray paper. |
| [off-center-7.png](character-scan/off-center-7.png) | 7 | 7 · confident (99.96%) | All 62 | Show foreground cropping and recentering. |
| [rotated-2.png](character-scan/rotated-2.png) | 2 | 2 · confident (95.32%) | All 62 | Show a small counterclockwise rotation. |
| [blank-paper.png](character-scan/blank-paper.png) | Blank | HTTP 422 · Blank or low-contrast image | All 62 | Demonstrate blank-input rejection. |

## Document transcription

| File | Expected | Observed | Mode | Purpose |
| --- | --- | --- | --- | --- |
| [synthetic-word.png](document-transcription/synthetic-word.png) | Hello | Hello | Line | Demonstrate single-word transcription. |
| [synthetic-sentence.png](document-transcription/synthetic-sentence.png) | The fox jumps. | The fox jumps . | Line | Demonstrate single-line transcription and editable text. |
| [synthetic-multiline.png](document-transcription/synthetic-multiline.png) | The quick brown fox / jumps over the dog | The quick brown fox / jumps over the dog | Page | Demonstrate line detection, page transcription and PDF export. |

## Batch files in default Scan

| File | Expected | Observed | Mode | Purpose |
| --- | --- | --- | --- | --- |
| [01-digit-2.png](batch/01-digit-2.png) | 2 | 2 · confident (97.01%) | All 62 | Demonstrate individual labels and candidate scores in Batch. |
| [02-digit-4.png](batch/02-digit-4.png) | 4 | 4 · review (57.25%) | All 62 | Demonstrate individual labels and candidate scores in Batch. |
| [03-digit-7.png](batch/03-digit-7.png) | 7 | 7 · confident (99.96%) | All 62 | Demonstrate individual labels and candidate scores in Batch. |

## Sources and rights

- **MNIST** glyphs come from the official test split. Credit Yann LeCun, Corinna Cortes, and Christopher Burges. These files adapt the original glyph masks. The manifest records each transform, and these adaptations remain under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [Upstream licensing information](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data)
- **EMNIST ByClass** letter PNGs stay in the verified local pack. Use the [original dataset distributor](https://www.nist.gov/itl/products-and-services/emnist-dataset) and respect the [publisher’s access and rights record](https://researchdata.edu.au/extended-mnist-emnist-dataset/2368050).
- **OCR documents** are synthetic, using original demonstration text rasterized in Segoe Script. They contain no font files or genuine handwriting. The sentence output contains an extra space before its period. [Microsoft guidance on rendered font output](https://learn.microsoft.com/en-us/typography/fonts/font-faq)
- **Batch files** are unchanged copies of the corresponding character scans, with the same per-file rights and attribution. The blank file is an original solid-white fixture. No files come from private recognition history or personal handwriting samples.
