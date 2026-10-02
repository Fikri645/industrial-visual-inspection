"""Frozen public-test evaluation. Calibration is read from trained artifacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.metrics import average_precision_score, roc_auc_score
from .config import ARTIFACTS, CATEGORIES, DATA, ROOT
from .data import rows_for
from .models import Detector, choose_device
from .calibration import decide


def summarize(predictions):
    labels = np.array([p["label"] for p in predictions])
    scores = np.array([p["score"] for p in predictions])
    flagged = np.array([p["decision"] != "pass" for p in predictions])
    rejected = np.array([p["decision"] == "reject" for p in predictions])
    both_classes = len(np.unique(labels)) == 2
    def rate(values, select):
        return float(values[select].mean()) if select.any() else None
    return dict(n=len(labels), normal_count=int((labels == 0).sum()), defect_count=int((labels == 1).sum()),
                image_auroc=float(roc_auc_score(labels, scores)) if both_classes else None,
                image_ap=float(average_precision_score(labels, scores)) if both_classes else None,
                defect_recall=rate(flagged, labels == 1),
                normal_flag_rate=rate(flagged, labels == 0),
                automatic_defect_recall=rate(rejected, labels == 1),
                normal_reject_rate=rate(rejected, labels == 0),
                review_rate=float(np.mean([p["decision"] == "review" for p in predictions])),
                latency_p50_ms=float(np.median([p["latency_ms"] for p in predictions])),
                latency_p95_ms=float(np.quantile([p["latency_ms"] for p in predictions], .95)))


def resize_float(array, size=128):
    return np.asarray(Image.fromarray(array.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR))


def evaluate(category, method, device, brightness=(1., .7, 1.3)):
    detector = Detector.load(ARTIFACTS / category / f"{method}.pt", device)
    rows = rows_for(category, "test_public")
    # Warm up independently of recorded inference latency.
    with Image.open(DATA / rows[0]["path"]) as image:
        for _ in range(3):
            detector.infer(image)
    predictions, pixel_labels, pixel_scores = [], [], []
    for factor in brightness:
        for i, row in enumerate(rows):
            with Image.open(DATA / row["path"]) as image:
                image = image.convert("RGB")
                if factor != 1.:
                    image = ImageEnhance.Brightness(image).enhance(factor)
                result = detector.infer(image)
            pred = {k: row[k] for k in ("path", "category", "label", "illumination", "defect_area")}
            pred.update(method=method, brightness=factor, score=result["score"],
                        latency_ms=result["latency_ms"], decision=decide(result["score"], detector.calibration))
            predictions.append(pred)
            if factor == 1.:
                if row["mask"]:
                    with Image.open(DATA / row["mask"]) as mask:
                        mask = np.asarray(mask.resize((128, 128), Image.Resampling.NEAREST)) > 0
                else:
                    mask = np.zeros((128, 128), dtype=bool)
                pixel_labels.append(mask.flatten())
                pixel_scores.append(resize_float(result["anomaly_map"]).flatten())
            if i % 50 == 0:
                print(f"eval {category}/{method}, brightness {factor}: {i}/{len(rows)}", flush=True)
    original = [p for p in predictions if p["brightness"] == 1.]
    summary = summarize(original)
    y, s = np.concatenate(pixel_labels), np.concatenate(pixel_scores)
    summary.update(category=category, method=method, calibration=detector.calibration,
                   pixel_resolution=128, pixel_auroc=float(roc_auc_score(y, s)),
                   pixel_ap=float(average_precision_score(y, s)),
                   device=str(device), test_split="test_public")
    summary["illumination"] = {tag: summarize([p for p in original if p["illumination"] == tag])
                               for tag in sorted({p["illumination"] for p in original})}
    summary["brightness_stress"] = {str(f): summarize([p for p in predictions if p["brightness"] == f])
                                    for f in brightness if f != 1.}
    summary["defect_size"] = {}
    for name, lo, hi in [("small_le_0.5pct", 0, .005), ("medium_0.5_to_2pct", .005, .02), ("large_gt_2pct", .02, 1.)]:
        subset = [p for p in original if p["label"] == 1 and lo < p["defect_area"] <= hi]
        summary["defect_size"][name] = summarize(subset) if subset else {"n": 0}
    return summary, predictions


def write_report(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "results.json.tmp"
    temporary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    temporary.replace(output / "results.json")
    lines = ["# Measured results — MVTec AD 2 public test", "",
             "Generated from real trained models on the full public test split of three categories.",
             "Thresholds were frozen from normal validation data before public-test inference.",
             "This is a local public-split experiment, not an official private leaderboard result.", "",
             "| Category | Method | Image AUROC | Pixel AUROC (128px) | Pixel AP | Defect recall* | Normal flagged* | Normal auto-reject | p50 ms |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['category']} | {r['method']} | {r['image_auroc']:.3f} | {r['pixel_auroc']:.3f} | {r['pixel_ap']:.6f} | {r['defect_recall']:.1%} | {r['normal_flag_rate']:.1%} | {r['normal_reject_rate']:.1%} | {r['latency_p50_ms']:.1f} |")
    lines += ["", "*Flagged = review or reject, at validation q95. Automatic rejection uses q99.",
              "Quantiles estimated from 43–48 normals per category do not guarantee population error rates.",
              "Pixel metrics are computed after resizing predictions and masks to 128x128; they are not official full-resolution AUPRO.",
              "Latency includes decode-to-tensor preprocessing and model scoring, excludes disk reading, API transport and overlays; CUDA is synchronized.", ""]
    by_method = {}
    for method in sorted({r["method"] for r in results}):
        subset = [r for r in results if r["method"] == method]
        if subset:
            by_method[method] = float(np.mean([r["image_auroc"] for r in subset]))
    lines += ["## Pre-registered hypotheses", "", f"H1 macro AUROC: {json.dumps(by_method)}."]
    if "patchcore" in by_method and "autoencoder" in by_method:
        lines.append("H1 " + ("supported" if by_method["patchcore"] > by_method["autoencoder"] else "not supported") + " on these three categories.")
    lines += ["H2/H3 are descriptive with group counts below; empty or small strata cannot establish a general claim.", "",
              "## Illumination and synthetic brightness stress", ""]
    if "patchcore_hd" in by_method:
        lines += ["The 640px PatchCore HD variant is exploratory: the resolution hypothesis was formed after inspecting the initial public-test results. See EXPLORATION.md. The original 320px results remain available in baseline320/.", ""]
    for r in results:
        lines += [f"### {r['category']} / {r['method']}", "",
                  "| Native illumination | n | Defect recall | Normal flagged |", "|---|---:|---:|---:|"]
        def pct(x):
            return "—" if x is None else f"{x:.1%}"
        for tag, s in r["illumination"].items():
            lines.append(f"| {tag} | {s['n']} | {pct(s['defect_recall'])} | {pct(s['normal_flag_rate'])} |")
        for factor, s in r["brightness_stress"].items():
            lines.append(f"\nSynthetic brightness {factor}x: defect recall {pct(s['defect_recall'])}, normal flagged {pct(s['normal_flag_rate'])}.")
        lines += ["", "Defect-area strata:"]
        for group, s in r["defect_size"].items():
            lines.append(f"- {group}: n={s['n']}, recall={pct(s.get('defect_recall'))}")
        lines.append("")
    lines += ["## Limits", "", "Category-specific fixed-view inspection, ImageNet-pretrained backbone; no universal defect recognition.",
              "PatchCore bounded sampling and no image-score reweighting are documented in PLAN.md.",
              "Heatmaps are anomaly scores, not calibrated defect probabilities.",
              "Operator feedback is stored as an audit trail; it does not automatically retrain or modify benchmark thresholds.",
              "Dataset CC BY-NC-SA 4.0; code license does not grant commercial use of the data."]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--methods", nargs="+", default=["patchcore", "autoencoder"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()
    results, all_predictions = [], []
    for category in args.categories:
        for method in args.methods:
            summary, predictions = evaluate(category, method, choose_device(args.device))
            results.append(summary)
            all_predictions.extend(predictions)
            write_report(results, ROOT / args.output)
            print(json.dumps({k: summary[k] for k in ("category", "method", "image_auroc", "defect_recall", "normal_flag_rate")}), flush=True)
    with (ROOT / args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
