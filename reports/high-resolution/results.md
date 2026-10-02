# Measured results — MVTec AD 2 public test

Generated from real trained models on the full public test split of three categories.
Thresholds were frozen from normal validation data before public-test inference.
This is a local public-split experiment, not an official private leaderboard result.

| Category | Method | Image AUROC | Pixel AUROC (128px) | Pixel AP | Defect recall* | Normal flagged* | Normal auto-reject | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| can | patchcore_hd | 0.522 | 0.737 | 0.000 | 60.0% | 54.2% | 38.9% | 169.0 |
| fabric | patchcore_hd | 0.715 | 0.688 | 0.050 | 15.6% | 27.3% | 21.2% | 193.8 |
| walnuts | patchcore_hd | 0.901 | 0.965 | 0.532 | 74.4% | 13.3% | 5.0% | 186.5 |

*Flagged = review or reject, at validation q95. Automatic rejection uses q99.
Quantiles estimated from 43–48 normals per category do not guarantee population error rates.
Pixel metrics are computed after resizing predictions and masks to 128x128; they are not official full-resolution AUPRO.
Latency includes decode-to-tensor preprocessing and model scoring, excludes disk reading, API transport and overlays; CUDA is synchronized.

## Pre-registered hypotheses

H1 macro AUROC: {"patchcore_hd": 0.7127244668911334}.
H2/H3 are descriptive with group counts below; empty or small strata cannot establish a general claim.

## Illumination and synthetic brightness stress

The 640px PatchCore HD variant is exploratory: the resolution hypothesis was formed after inspecting the initial public-test results. See EXPLORATION.md. The original 320px results remain available in baseline320/.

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
