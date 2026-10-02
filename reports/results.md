# Measured results — MVTec AD 2 public test

Generated from real trained models on the full public test split of three categories.
Thresholds were frozen from normal validation data before public-test inference.
This is a local public-split experiment, not an official private leaderboard result.

| Category | Method | Image AUROC | Pixel AUROC (128px) | Pixel AP | Defect recall* | Normal flagged* | Normal auto-reject | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| can | patchcore | 0.494 | 0.658 | 0.000077 | 71.1% | 65.3% | 61.1% | 37.1 |
| can | autoencoder | 0.490 | 0.800 | 0.000216 | 5.6% | 1.4% | 0.0% | 20.9 |
| fabric | patchcore | 0.596 | 0.766 | 0.133582 | 18.9% | 22.7% | 13.6% | 62.6 |
| fabric | autoencoder | 0.498 | 0.599 | 0.011093 | 2.2% | 3.0% | 0.0% | 46.4 |
| walnuts | patchcore | 0.871 | 0.961 | 0.510758 | 75.6% | 18.3% | 11.7% | 72.1 |
| walnuts | autoencoder | 0.780 | 0.883 | 0.132488 | 44.4% | 10.0% | 0.0% | 36.8 |
| can | patchcore_hd | 0.522 | 0.737 | 0.000177 | 60.0% | 54.2% | 38.9% | 169.0 |
| fabric | patchcore_hd | 0.715 | 0.688 | 0.050296 | 15.6% | 27.3% | 21.2% | 193.8 |
| walnuts | patchcore_hd | 0.901 | 0.965 | 0.532402 | 74.4% | 13.3% | 5.0% | 186.5 |

*Flagged = review or reject, at validation q95. Automatic rejection uses q99.
Quantiles estimated from 43–48 normals per category do not guarantee population error rates.
Pixel metrics are computed after resizing predictions and masks to 128x128; they are not official full-resolution AUPRO.
Latency includes decode-to-tensor preprocessing and model scoring, excludes disk reading, API transport and overlays; CUDA is synchronized.

## Pre-registered hypotheses

H1 macro AUROC: {"autoencoder": 0.5894182566404789, "patchcore": 0.653872989150767, "patchcore_hd": 0.7127244668911334}.
H1 supported on these three categories.
H2/H3 are descriptive with group counts below; empty or small strata cannot establish a general claim.

## Illumination and synthetic brightness stress

The 640px PatchCore HD variant is exploratory: the resolution hypothesis was formed after inspecting the initial public-test results. See EXPLORATION.md. The original 320px results remain available in baseline320/.

### can / patchcore

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 27 | 13.3% | 0.0% |
| regular | 27 | 13.3% | 0.0% |
| shift_1 | 27 | 100.0% | 91.7% |
| shift_2 | 27 | 100.0% | 100.0% |
| shift_3 | 27 | 100.0% | 100.0% |
| underexposed | 27 | 100.0% | 100.0% |

Synthetic brightness 0.7x: defect recall 100.0%, normal flagged 100.0%.

Synthetic brightness 1.3x: defect recall 73.3%, normal flagged 69.4%.

Defect-area strata:
- small_le_0.5pct: n=90, recall=71.1%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=0, recall=—

### can / autoencoder

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 27 | 0.0% | 0.0% |
| regular | 27 | 0.0% | 0.0% |
| shift_1 | 27 | 13.3% | 8.3% |
| shift_2 | 27 | 0.0% | 0.0% |
| shift_3 | 27 | 13.3% | 0.0% |
| underexposed | 27 | 6.7% | 0.0% |

Synthetic brightness 0.7x: defect recall 0.0%, normal flagged 0.0%.

Synthetic brightness 1.3x: defect recall 16.7%, normal flagged 5.6%.

Defect-area strata:
- small_le_0.5pct: n=90, recall=5.6%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=0, recall=—

### fabric / patchcore

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 26 | 13.3% | 27.3% |
| regular | 26 | 13.3% | 9.1% |
| shift_1 | 26 | 13.3% | 9.1% |
| shift_2 | 26 | 33.3% | 45.5% |
| shift_3 | 26 | 33.3% | 36.4% |
| underexposed | 26 | 6.7% | 9.1% |

Synthetic brightness 0.7x: defect recall 40.0%, normal flagged 27.3%.

Synthetic brightness 1.3x: defect recall 86.7%, normal flagged 74.2%.

Defect-area strata:
- small_le_0.5pct: n=84, recall=13.1%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=6, recall=100.0%

### fabric / autoencoder

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 26 | 6.7% | 9.1% |
| regular | 26 | 0.0% | 0.0% |
| shift_1 | 26 | 6.7% | 9.1% |
| shift_2 | 26 | 0.0% | 0.0% |
| shift_3 | 26 | 0.0% | 0.0% |
| underexposed | 26 | 0.0% | 0.0% |

Synthetic brightness 0.7x: defect recall 0.0%, normal flagged 0.0%.

Synthetic brightness 1.3x: defect recall 58.9%, normal flagged 75.8%.

Defect-area strata:
- small_le_0.5pct: n=84, recall=2.4%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=6, recall=0.0%

### walnuts / patchcore

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 25 | 66.7% | 0.0% |
| regular | 25 | 66.7% | 0.0% |
| shift_1 | 25 | 100.0% | 60.0% |
| shift_2 | 25 | 66.7% | 0.0% |
| shift_3 | 25 | 86.7% | 50.0% |
| underexposed | 25 | 66.7% | 0.0% |

Synthetic brightness 0.7x: defect recall 77.8%, normal flagged 15.0%.

Synthetic brightness 1.3x: defect recall 87.8%, normal flagged 45.0%.

Defect-area strata:
- small_le_0.5pct: n=24, recall=25.0%
- medium_0.5_to_2pct: n=36, recall=100.0%
- large_gt_2pct: n=30, recall=86.7%

### walnuts / autoencoder

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 25 | 66.7% | 20.0% |
| regular | 25 | 53.3% | 10.0% |
| shift_1 | 25 | 53.3% | 20.0% |
| shift_2 | 25 | 40.0% | 0.0% |
| shift_3 | 25 | 33.3% | 10.0% |
| underexposed | 25 | 20.0% | 0.0% |

Synthetic brightness 0.7x: defect recall 11.1%, normal flagged 0.0%.

Synthetic brightness 1.3x: defect recall 73.3%, normal flagged 36.7%.

Defect-area strata:
- small_le_0.5pct: n=24, recall=16.7%
- medium_0.5_to_2pct: n=36, recall=47.2%
- large_gt_2pct: n=30, recall=63.3%

### can / patchcore_hd

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 27 | 26.7% | 8.3% |
| regular | 27 | 26.7% | 8.3% |
| shift_1 | 27 | 80.0% | 91.7% |
| shift_2 | 27 | 100.0% | 100.0% |
| shift_3 | 27 | 100.0% | 100.0% |
| underexposed | 27 | 26.7% | 16.7% |

Synthetic brightness 0.7x: defect recall 73.3%, normal flagged 65.3%.

Synthetic brightness 1.3x: defect recall 78.9%, normal flagged 68.1%.

Defect-area strata:
- small_le_0.5pct: n=90, recall=60.0%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=0, recall=—

### fabric / patchcore_hd

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 26 | 20.0% | 27.3% |
| regular | 26 | 13.3% | 27.3% |
| shift_1 | 26 | 13.3% | 27.3% |
| shift_2 | 26 | 13.3% | 27.3% |
| shift_3 | 26 | 13.3% | 27.3% |
| underexposed | 26 | 20.0% | 27.3% |

Synthetic brightness 0.7x: defect recall 20.0%, normal flagged 27.3%.

Synthetic brightness 1.3x: defect recall 58.9%, normal flagged 33.3%.

Defect-area strata:
- small_le_0.5pct: n=84, recall=9.5%
- medium_0.5_to_2pct: n=0, recall=—
- large_gt_2pct: n=6, recall=100.0%

### walnuts / patchcore_hd

| Native illumination | n | Defect recall | Normal flagged |
|---|---:|---:|---:|
| overexposed | 25 | 73.3% | 10.0% |
| regular | 25 | 66.7% | 10.0% |
| shift_1 | 25 | 93.3% | 30.0% |
| shift_2 | 25 | 66.7% | 10.0% |
| shift_3 | 25 | 80.0% | 10.0% |
| underexposed | 25 | 66.7% | 10.0% |

Synthetic brightness 0.7x: defect recall 73.3%, normal flagged 15.0%.

Synthetic brightness 1.3x: defect recall 86.7%, normal flagged 35.0%.

Defect-area strata:
- small_le_0.5pct: n=24, recall=41.7%
- medium_0.5_to_2pct: n=36, recall=88.9%
- large_gt_2pct: n=30, recall=83.3%

## Limits

Category-specific fixed-view inspection, ImageNet-pretrained backbone; no universal defect recognition.
PatchCore bounded sampling and no image-score reweighting are documented in PLAN.md.
Heatmaps are anomaly scores, not calibrated defect probabilities.
Operator feedback is stored as an audit trail; it does not automatically retrain or modify benchmark thresholds.
Dataset CC BY-NC-SA 4.0; code license does not grant commercial use of the data.
