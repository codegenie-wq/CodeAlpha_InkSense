# InkSense V5.2 Transcribe reliability patch

## Confirmed causes

The four original PNGs were recovered from Downloads using filenames and dimensions stored in recognition history. Replay reproduced the saved text for each uploaded layout. The 160-pixel thumbnails in history were not used for inference.

- The ruled InkSense sentence contained four notebook rules, blue ink and uneven paper illumination. The previous single-line route sent the entire 2172 × 724 image to the model. Its image processor resized that whole image to 384 × 384 pixels, leaving relatively little text detail. Using the detected text crop on the original ruled pixels still yielded unrelated text. The cleaned crop recovered the sentence.
- The grocery list was submitted in single-line mode. Page mode also collapsed the framed input into one region with the old detector, which misread the dark frame and text as a continuous block. Removing the rectangular frame and interior rules made the three text rows separable.
- The previously accepted report photo had dark desk wedges along the top and left edges. The first saved region included a wedge, and the stored output began with extra words. Suppressing the margin recovered the intended line. The fox sentence produced the same text before and after.

The same TrOCR Small Handwritten checkpoint is used throughout. The new route normalizes illumination at full output resolution, neutralizes supported paper frames and narrow dark edge wedges, and reduces long horizontal rulings while retaining locally darker ink and crossings. It straightens slight rotations when long edges provide consistent angle evidence. It finds text rows on the cleaned image and includes nearby accents, dots, punctuation and descenders. OCR sees a padded native-resolution crop per row before its existing model resize. A clearly segmented multiline upload in the default line mode is read in top-to-bottom order. Page mode retains detection and editable line rectangles. Rotated region overlays are drawn on the aligned cleaned view.

The original versus cleaned montage (local runtime only) shows the recovered inputs and the regions used on both routes. The benchmark JSON (local runtime only) contains the full output, per-input errors, preprocessing details and timing.

## Measured transcription

CER and WER use case-sensitive edit distance after Unicode NFC normalization. CER includes spaces, line breaks and punctuation. WER splits on whitespace and counts punctuation attached to words. TrOCR output is returned as decoded. Latencies are warmed CPU timings in milliseconds. Both paths include image decoding and recognition. The V5.2 timing also includes cleanup and line extraction. Browser transfer, preview encoding and cold model startup are outside these timings.

| Case and layout | Reference | V5.1 output | V5.2 output | CER | WER | Processing ms |
| --- | --- | --- | --- | ---: | ---: | ---: |
| history-65-line | The quick brown fox jumps over the lazy dog. | The quick brown fox jumps over the lazy dog . | The quick brown fox jumps over the lazy dog . | 2.3% → 2.3% | 22.2% → 22.2% | 1614 → 1882 |
| history-67-line | InkSense can transcribe handwritten notes. | management opportunities . It is | InkSense can transcribe handwritten notes . | 76.2% → 2.4% | 100.0% → 40.0% | 1231 → 1787 |
| history-68-page | Please review the report / before the final release. | # Release review the reports / before the final release . | Please review the report / before the final release . | 12.0% → 2.0% | 62.5% → 25.0% | 2220 → 2550 |
| history-69-line | Milk / Bread / Apples | increase - | MILK / Bread / Apples | 76.5% → 17.6% | 100.0% → 33.3% | 889 → 2965 |
| history-69-page | Milk / Bread / Apples | increase - | MILK / Bread / Apples | 76.5% → 17.6% | 100.0% → 33.3% | 911 → 2939 |

### Fresh simulated holdout

Nine new documents were rendered after the cleanup settings were selected, using three handwriting-style Windows fonts and blue or black ink. They cover white and shaded paper, ruled paper, borders, single lines, multiline notes, shopping lists, uncommon words, punctuation and slight rotations. This cohort has no independently collected handwriting photographs.

| Case | Reference | V5.1 output | V5.2 output | CER | WER | Processing ms |
| --- | --- | --- | --- | ---: | ---: | ---: |
| plain-black | Clouds drifted over the bay. | clouds drifted over the bay . | Clouds drifted over the bay . | 7.1% → 3.6% | 60.0% → 40.0% | 1235 → 1064 |
| ruled-blue | The library closes at seven. | a b c d e f g h i j k l h i j k l h o | The library' closes at seven : | 114.3% → 10.7% | 380.0% → 60.0% | 1796 → 1211 |
| ruled-border-list | Peaches / Oats / Cheese | women - | Peaches / Oats / cheese | 94.7% → 5.3% | 100.0% → 33.3% | 600 → 1905 |
| plain-blue-note | We booked a table for four. / Meet me outside the cafe. | displaystyle x_ 0_ 0_ 0_ 0_ 0_ 0_ 0_ 0_ 0_ 0_ 0_ 0 / a b c d e f g h. It is a similar time . It is very very | We booked a table for four . / Meet me outside the cafe . | 166.0% → 3.8% | 281.8% → 36.4% | 4473 → 1892 |
| rotated-ruled-note | Hang your coat by the stairs. / The kitchen window is open. | # Savage Johnson won the third season / the election window . is opposed | Hang your coat by the stairs . / The kitchen window is open . | 68.4% → 3.5% | 90.9% → 36.4% | 1843 → 1984 |
| rotated-shopping-list | Limes / Rice / Celery | James . . | ( i.nnes . / rice / celery | 82.4% → 52.9% | 100.0% → 166.7% | 714 → 2108 |
| uncommon-words | Quokka, feldspar, and sycamore. | a b c d e f g h e f g h i j k l h i j | Quotkha , Feldspar , and sycarmore . | 106.5% → 22.6% | 475.0% → 150.0% | 1973 → 1448 |
| punctuation-descenders | Is it $2.75? / Yes, bring a bag! | In the STEP . / Yes , bring a bag ! | 1st 42. 753 / Yes , bring a bag ! | 40.0% → 26.7% | 114.3% → 100.0% | 1619 → 1879 |
| tilted-plain | Drivers should use the side gate. | Drivers should use the side gate . | Drivers should use the side gate . | 3.0% → 3.0% | 33.3% → 33.3% | 888 → 1323 |

Across the simulated holdout, micro CER was **80.7% → 11.5%**, micro WER was **178.2% → 61.8%**, and median processing was **1619 → 1879 ms**. With case and punctuation ignored for scoring only, lexical WER was **153.6% → 14.3%**. A wrong number of detected lines and long false outputs can make the error rates exceed 100%.


## Verification and limits

- The complete Python suite passed 41 tests, including all recovered Transcribe inputs and the V5.1 Scan regressions. Tests cover rule crossings, disconnected dots, descenders, borders, deskew, region coordinates and blank ruled paper.
- The Chrome suites verified the recovered Transcribe inputs, original and cleaned preview switching, fallback from the default mode, edited regions, the previous Transcribe examples, Write, Scan, Batch, Library and Intelligence. TypeScript, lint and production build passed.
- Output still contains model errors, including punctuation spacing, case errors and difficult words. The three list items are recovered in order, with TrOCR emitting uppercase **MILK**. The scope remains single-column handwriting. Heavy perspective distortion, overlapping lines and layouts with columns are outside this verification.
- The frozen model succeeded on the lexical content of both reported failures after correcting the inputs. These failures do not justify a larger model or training. The original model, classifier checkpoints, benchmarks and project history were retained. GitHub publication remains paused.

To reproduce the benchmark locally with the existing cached model and the private uploads, run:

`./.venv/Scripts/python.exe -m ml.evaluation.benchmark_transcribe --out runtime/v52-repeat --history runtime/v52-diagnostics`
