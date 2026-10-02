# Inspect — Industrial Visual Inspection

[![Checks](https://github.com/Fikri645/industrial-visual-inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/Fikri645/industrial-visual-inspection/actions/workflows/ci.yml)

A category-specific quality inspection station: upload a product image, compare
the original with a fixed-scale anomaly heatmap, and record an operator decision.
Two real models learn from normal products only: a convolutional autoencoder and
a bounded PatchCore variant using pretrained visual features.

The original 320px experiment is retained. An additional 640px PatchCore HD
variant tests the tiny-defect resolution problem; it is explicitly exploratory,
because the public-test error analysis informed this follow-up experiment.

**Products:** reflective cans, fabric surfaces, and walnuts with natural variation.
**Dataset:** 1,836 MVTec AD 2 images across these categories; original train,
validation and labeled public-test splits are preserved.

![Inspection station with a real walnuts public-test sample](reports/figures/station.png)

## What you can do

- Inspect uploaded PNG/JPEG/WebP images or labeled public-test examples.
- Compare PatchCore and reconstruction autoencoder results.
- View anomaly localization without renormalizing every image's heatmap.
- Adjust brightness to explore sensitivity to lighting changes.
- Route borderline and high-score inspections to a persistent SQLite review queue.
- Request operator review of a model pass, including a visibly missed defect.
- Accept/reject products with an operator note and export the complete audit.
- Compare measured quality and latency on the benchmark page.

```text
Normal train images ──► AE training / PatchCore feature memory
Normal validation ───► q95/q99 decision thresholds + heatmap scale
Public test ─────────► frozen model evaluation + illumination/size analysis

Upload or sample ────► category-specific detector ──► score + heatmap
                                                    │
                       pass / review / reject ──────┘
                               │
                      SQLite operator review ──► audit export
```

## Run the station

Python 3.11, PyTorch and torchvision. Trained artifacts are under `artifacts/`;
images are under `data/`. Both are excluded from Git and are not included in a
fresh clone. Complete the reproduction steps below before launching that clone.

```powershell
# From the project directory after acquiring data and training models:
.\run.ps1
# Open http://127.0.0.1:8765

# CPU serving is also supported:
.\run.ps1 -Port 8766 -Device cpu
```

## Reproduce from a fresh checkout

```powershell
git clone https://github.com/Fikri645/industrial-visual-inspection.git
cd industrial-visual-inspection
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data --workers 12
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
# Declared resolution exploration; required for this complete nine-model run:
.\.venv\Scripts\python.exe -m src.explore
.\.venv\Scripts\python.exe -m src.report_assets
.\.venv\Scripts\python.exe -m src.validate_runtime
.\run.ps1
```

On CPU-only machines install PyTorch using its `/whl/cpu` index instead. Training
requires more time on CPU. Check `reports/environment.json` for exact package,
GPU and dataset provenance used in this run; `PLAN.md` documents the experiment
before observing test results. `src.data` acquisition is resumable and verifies
the downloaded images/masks and hashes before writing its final manifest.

## Measured results

See [reports/results.md](reports/results.md), [reports/results.json](reports/results.json)
and the per-image [predictions](reports/predictions.csv). No paper's scores are
presented as this project's results. The benchmark covers the **public test**
split only; it is not an official private-test leaderboard submission.

Original results: [reports/baseline320/results.md](reports/baseline320/results.md).
Resolution follow-up: [EXPLORATION.md](EXPLORATION.md) and
[reports/high-resolution/results.md](reports/high-resolution/results.md).
The main benchmark reports every variant, including failures.

![Measured benchmark](reports/figures/benchmark.png)

![ROC curves](reports/figures/roc.png)

![Selected model failures](reports/figures/failure-cases.png)

Pixel metrics use 128x128 evaluation maps, with bilinear resizing for score maps
and nearest-neighbor resizing for binary masks. Small-defect area strata use
the original masks. Native illumination groups and synthetic brightness shifts
are reported separately. Latency excludes file I/O, HTTP and overlay rendering.

## Decision policy

`score <= validation q95`: **pass**. Between q95 and q99: **review**.
Above q99: **reject candidate**, still queued for operator verification.
Calibration uses normal validation images only; no public-test label chooses
the threshold. With only 43–48 validation examples per category, these percentiles
do not guarantee 5%/1% operational error rates. Model decisions and operator
decisions are stored separately, so corrections never erase the model's history.

Heatmap colors use one scale per trained model/category, derived from normal
validation maps. The displayed elevated-score area is not a ground-truth defect
area or calibrated probability. Feedback does not silently retrain models.

## Tests and API

```powershell
.\.venv\Scripts\python.exe -m pytest -q
uvx ruff check .
```

The configured CI workflow uses CPU PyTorch, no dataset/model downloads, and checks the pipeline contracts,
hash leakage, mask decoding, distance search, policy boundaries, fixed heatmap
scales, review concurrency/persistence and upload → review → export integration.
The API contract tests use a test detector; real-model checks are recorded separately
in `reports/validation.json`.
Browser checks are recorded in `reports/browser-validation.json`.
The GitHub workflow and Docker image have not been executed in this local run.

Interactive API docs: `/docs`. Routes include `/api/inspect`,
`/api/inspect-example`, `/api/reviews`, `/api/export`, and `/api/benchmark`.
The launcher binds localhost. Uploaded images and inspection history stay in
`runtime/`; treat a deployment's review store and uploads as private data and add
authentication before exposing them to multiple users.

## Method and data provenance

This is an independent bounded PatchCore implementation inspired by
[Roth et al.](https://arxiv.org/abs/2106.08265) and the
[reference implementation](https://github.com/amazon-science/patchcore-inspection).
WideResNet50-2 layer2/layer3 embeddings are locally averaged, sampled with seed 42,
then reduced by projected farthest-first coreset selection. Scoring uses exact
nearest-neighbor search in the original feature space. Differences from the
paper: bounded candidates, 2,048 bank patches, square resize, and maximum map score
without the original image-score reweighting. This is not an exact reproduction.
The HD variant uses 640px input, 512 sampled patches per training image, a
90,000-candidate reservoir and 8,192 memory patches; these settings are declared
in EXPLORATION.md before its run.

Publisher: [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2).
Acquisition uses the public-split community mirror
[pjramg/MVTecAD2_FO](https://huggingface.co/datasets/pjramg/MVTecAD2_FO), pinned at
`9a6d209dc83082a4ab0761c4792de957f56b053f`. Original split metadata, illumination
tags, masks and image hashes are retained in `data/manifest.json`.

Dataset and derived data: **CC BY-NC-SA 4.0**, noncommercial research/portfolio use.
Code: MIT. The code license does not override dataset restrictions. Backbone
weights originate from torchvision's ImageNet pretrained model.

Citation: Heckler-Kram et al., *The MVTec AD 2 Dataset: Advanced Scenarios for
Unsupervised Anomaly Detection*, IJCV 134(4), 2026,
DOI [10.1007/s11263-026-02743-0](https://doi.org/10.1007/s11263-026-02743-0).

## Scope

Known category, comparable viewpoint and sensible framing are required. The
station does not identify arbitrary products or classify defect types. Resizing
to 320px can hide tiny defects. Scores on this public dataset do not establish
production readiness. See the measured failure cases and lighting analysis.
