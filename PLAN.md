# Industrial Visual Inspection — experiment plan

Written before training or examining model test scores, 2026-10-02.

## Product
Inspect a known product category from a fixed camera view, localize unusual regions,
and route borderline scores to a persistent human-review queue. Product categories:
can (reflective packaging), fabric (texture), walnuts (natural variation).

## Data and separation
Use MVTec AD 2 train/good, validation/good, and test_public only. Acquire the public
train/validation/test split from pjramg/MVTecAD2_FO, pin its commit, and reconstruct
the published pixel masks from the FiftyOne metadata. This is a community mirror,
not an official download or benchmark-server submission. Preserve image SHA256s,
source paths, category, split and illumination tags. Never train on test images.

Use all available normal training examples in these three categories. Use only
normal validation scores to choose image and heatmap thresholds. The public test
labels/masks are exclusively for the final benchmark. Private test evaluation is
outside this local benchmark and must not be claimed.

## Methods
1. Convolutional reconstruction autoencoder, trained only on train/good with a
   small bottleneck, 30 epochs, Adam, fixed seed 42. RGB residual heatmap.
2. PatchCore variant: frozen ImageNet WideResNet50-2 layer2+layer3, local 3x3
   average pooling, spatially aligned features; seeded per-image sampling and a
   bounded reservoir followed by projected greedy farthest-first coreset.
   Full-dimensional nearest-neighbor distance, Gaussian-smoothed heatmap.
   Report deviations from the original implementation: bounded candidates,
   2,048 memory patches, maximum-distance image score (no paper reweighting),
   square resize without center-cropping. No claim of exact paper reproduction.

Default image size 320. Defects smaller than the effective feature resolution
may be missed. CPU and GPU inference are both supported; no synthetic detector.

## Hypotheses and metrics
H1: PatchCore exceeds reconstruction AE in macro image AUROC.
H2: illumination changes worsen defect recall or normal false-reject rate.
H3: small-defect recall is worse than large-defect recall.

Report per-category image AUROC/AP, pixel AUROC/AP at 128px evaluation resolution,
defect recall and normal false-reject rates at 95th and 99th normal-validation
score percentiles, measured inference p50/p95, and defect-area strata. Percentiles
on small validation sets do NOT guarantee corresponding population error rates.

Operational thresholds: pass <= validation q95; review in (q95, q99]; reject > q99.
The main defect-recall metric counts both review and reject as flagged. Separately
report automatic rejection. Brightness 0.7x/1.3x is an additional synthetic
stress test, explicitly separate from naturally captured illumination tags.

No thresholds, architecture, or category selection may be changed after seeing
test results without documenting a new exploratory experiment.

## Deliverables and checks
Reproducible CLI acquisition/training/evaluation; trained local artifacts; measured
report + figures + failure examples; FastAPI inspection application, uploads,
fixed-scale heatmaps, examples, review decisions and audit/export; CPU-compatible
serving; tests for calibration, leakage, coreset distances, data validity and
review persistence; browser validation of complete inspection/review flow.
