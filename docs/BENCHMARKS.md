# InkSense V5.2 saved measurements

All values below come from saved evaluation artifacts. The tables distinguish official dataset evaluation, simulated capture conditions and selected regression inputs. Timings were measured on the original local CPU under each experiment’s own protocol.

## Official classifier evaluations

| Model | Split | Samples | Accuracy | Macro F1 | Top 3 |
| --- | --- | --- | --- | --- | --- |
| MNIST CNN V1 | Independent MNIST test | 10,000 | 98.96% | 0.9895 | 99.94% |
| EMNIST CNN V2 | EMNIST validation | 69,794 | 85.79% | 0.7222 | 98.84% |
| EMNIST CNN V3 | Independent EMNIST test | 116,323 | 86.33% | 0.7545 | 98.92% |
| EMNIST CNN V5 | Independent EMNIST test | 116,323 | 85.45% | 0.7491 | 98.87% |

| Saved inference timing | Median | P95 |
| --- | ---: | ---: |
| MNIST V1, single-image CPU timing | 0.555 ms | 0.579 ms |
| EMNIST V5, official independent CPU timing (128 images) | 0.533 ms | 0.941 ms |

V2 used held-out validation data from the training split. V3 and V5 used the official independent EMNIST test split. Calibration and class scores are available in the JSON reports. V5 training and validation took 85.56 seconds across three CPU epochs with 24,000 sampled training presentations per epoch. TrOCR did not participate in these classifier benchmarks.

[MNIST V1 metrics](../artifacts/mnist_v1/test_metrics.json) · [EMNIST V2 metrics](../artifacts/emnist_v2/validation_metrics.json) · [EMNIST V3 metrics](../artifacts/emnist_v3/test_metrics.json) · [EMNIST V5 evaluation](../artifacts/emnist_v5/report.json) · [V5 training metadata](../artifacts/emnist_v5/training.json)

## V4 app preprocessing

The arrows compare the prior baseline and V4 adaptive routing with the same weights. The simulated gray-paper cohort targeted a polarity failure. Timing is local prediction and preprocessing.

| Cohort | n | Accuracy | Macro F1 | Top 3 | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Clean synthetic holdout | 372 | 70.97% → 70.97% | 0.6712 → 0.6712 | 95.16% → 95.16% | 3.73 → 4.27 | 8.80 → 10.39 |
| Mid-gray synthetic scan holdout | 124 | 1.61% → 70.16% | 0.0005 → 0.6518 | 5.65% → 96.77% | 2.13 → 4.56 | 3.27 → 6.40 |
| Synthetic browser pointers | 6 | 50.00% → 50.00% | 0.6667 → 0.6667 | 50.00% → 50.00% | 33.44 → 35.56 | 37.43 → 39.46 |

## V5 app recognition

The arrows compare V4 with V5 on the saved audit. The native and shifted validation cohorts use the same official validation partition under different image conditions. The other fixtures are simulated app inputs.

| Cohort | n | Accuracy | Macro F1 | Top 3 | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Native validation audit | 2480 | 75.77% → 75.32% | 0.7393 → 0.7379 | 98.10% → 97.78% | 0.93 → 0.84 | 1.87 → 1.95 |
| Shifted validation audit | 2480 | 57.14% → 70.04% | 0.5441 → 0.6835 | 85.20% → 96.09% | 0.77 → 0.51 | 0.99 → 1.00 |
| Clean synthetic app holdout | 372 | 70.97% → 74.19% | 0.6712 → 0.7067 | 95.16% → 96.77% | 6.33 → 6.34 | 15.38 → 15.32 |
| Mid-gray synthetic scan holdout | 124 | 70.16% → 72.58% | 0.6518 → 0.6857 | 96.77% → 97.58% | 9.69 → 9.53 | 10.88 → 10.62 |
| Synthetic browser pointers | 6 | 50.00% → 66.67% | 0.6667 → 0.7778 | 50.00% → 66.67% | 57.00 → 56.49 | 75.59 → 75.11 |

## V5.1 Scan

The arrows compare the previous production path against automatic Scan cleanup with the same checkpoints. These are paired API timings, with diagnostics enabled for the selected screenshots. The screenshot result is a regression check and there were zero independent local held-out samples.

| Cohort | n | Accuracy | Macro F1 | Top 3 | Median ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST official test clean | 20 | 85.00% → 85.00% | 0.8467 → 0.8467 | 90.00% → 90.00% | 8.47 → 9.86 | 10.38 → 11.75 |
| EMNIST official test clean | 124 | 71.77% → 71.77% | 0.6757 → 0.6757 | 94.35% → 94.35% | 9.56 → 11.22 | 12.31 → 13.60 |
| MNIST simulated paper held-out | 20 | 60.00% → 75.00% | 0.6300 → 0.7600 | 80.00% → 95.00% | 9.04 → 11.30 | 20.65 → 26.81 |
| EMNIST simulated paper held-out | 124 | 59.68% → 66.94% | 0.5595 → 0.6432 | 82.26% → 94.35% | 11.31 → 13.71 | 16.91 → 22.79 |
| simulated held-out / frame | 18 | 5.56% → 72.22% | 0.0667 → 0.6000 | 5.56% → 100.00% | 13.21 → 13.68 | 22.54 → 26.88 |
| simulated held-out / horizontal rules | 11 | 81.82% → 90.91% | 0.7778 → 0.8889 | 100.00% → 100.00% | 9.93 → 14.69 | 12.83 → 23.50 |
| simulated held-out / vertical rules | 23 | 65.22% → 60.87% | 0.5833 → 0.5926 | 86.96% → 91.30% | 10.59 → 14.90 | 16.33 → 61.79 |
| reported screenshots (selected regressions) | 6 | 16.67% → 100.00% | 0.1667 → 1.0000 | 16.67% → 100.00% | 28.54 → 26.21 | 31.58 → 28.89 |

## V5.2 Transcribe

The same pretrained TrOCR checkpoint processed nine fresh simulated documents with paper, ink, layout and rotation variations. Character error counts case, spaces, punctuation and line breaks. Strict word error treats punctuation attached to a word as part of the token. Lexical word error folds case and ignores punctuation for scoring. Actual decoded output is preserved. Insertions can push an error rate above 100%.

| Metric | Before | After |
| --- | --- | --- |
| Character error rate | 80.7% | 11.5% |
| Strict word error rate | 178.2% | 61.8% |
| Lexical word error rate | 153.6% | 14.3% |
| Median CPU ms | 1619 | 1879 |
| P95 CPU ms | 3473 | 2058 |

| Fixture | Character error | Strict word error | Lexical word error | Warm CPU ms |
| --- | --- | --- | --- | --- |
| plain-black | 7.1% → 3.6% | 60.0% → 40.0% | 0.0% → 0.0% | 1235 → 1064 |
| ruled-blue | 114.3% → 10.7% | 380.0% → 60.0% | 380.0% → 0.0% | 1796 → 1211 |
| ruled-border-list | 94.7% → 5.3% | 100.0% → 33.3% | 100.0% → 0.0% | 600 → 1905 |
| plain-blue-note | 166.0% → 3.8% | 281.8% → 36.4% | 272.7% → 0.0% | 4473 → 1892 |
| rotated-ruled-note | 68.4% → 3.5% | 90.9% → 36.4% | 72.7% → 0.0% | 1843 → 1984 |
| rotated-shopping-list | 82.4% → 52.9% | 100.0% → 166.7% | 100.0% → 66.7% | 714 → 2108 |
| uncommon-words | 106.5% → 22.6% | 475.0% → 150.0% | 475.0% → 50.0% | 1973 → 1448 |
| punctuation-descenders | 40.0% → 26.7% | 114.3% → 100.0% | 50.0% → 50.0% | 1619 → 1879 |
| tilted-plain | 3.0% → 3.0% | 33.3% → 33.3% | 0.0% → 0.0% | 888 → 1323 |

The original failed uploads were replayed and checked in Chrome. The ruled sentence’s character error fell from 76.2% to 2.4%. The framed list’s character error fell from 76.5% to 17.6%. TrOCR kept the list in order and emitted uppercase MILK. Difficult words, punctuation and a rotated list still produced errors. The cohort contains simulated documents and establishes no independent accuracy rate for real handwriting photos.

[Saved aggregate release data and synthetic OCR outputs](../artifacts/release/v5.2-evaluation.json) · [V5.1 repair](INKSENSE-V5.1.md) · [V5.2 repair](INKSENSE-V5.2.md)
