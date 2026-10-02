"""Generate source-backed charts and examples from frozen benchmark outputs."""
import csv
import importlib.metadata
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_curve
import torch

from .config import ROOT, DATA, ARTIFACTS, CATEGORIES
from .data import load_manifest
from .models import Detector, choose_device
from .visuals import heat_overlay


def create_assets():
    reports = ROOT / "reports"
    figures = reports / "figures"
    figures.mkdir(exist_ok=True)
    results = json.loads((reports / "results.json").read_text(encoding="utf-8"))
    with (reports / "predictions.csv").open(encoding="utf-8") as stream:
        predictions = [r for r in csv.DictReader(stream) if float(r["brightness"]) == 1.]
    colors = {"patchcore": "#257a56", "autoencoder": "#cd7742", "patchcore_hd": "#376eb2"}
    methods = ["patchcore", "autoencoder", "patchcore_hd"] if any(r["method"] == "patchcore_hd" for r in results) else ["patchcore", "autoencoder"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "#fafbf8", "axes.facecolor": "#fafbf8"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    metrics = [("image_auroc", "Image discrimination / AUROC"),
               ("defect_recall", "Defects flagged / q95 threshold"),
               ("normal_flag_rate", "Normal products flagged / q95")]
    x = np.arange(len(CATEGORIES))
    for axis, (metric, title) in zip(axes, metrics):
        for j, method in enumerate(methods):
            values = [next(r for r in results if r["category"] == c and r["method"] == method)[metric] for c in CATEGORIES]
            width = .8 / len(methods)
            bars = axis.bar(x + (j-(len(methods)-1)/2)*width, values, width=width*.9, color=colors[method], label=method)
            axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=9, padding=3)
        axis.set(title=title, xticks=x, xticklabels=CATEGORIES, ylim=(0, 1.16))
        axis.set_yticks([0, .25, .5, .75, 1])
        axis.grid(axis="y", alpha=.15)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Inspect / MVTec AD 2 public test — measured performance", fontsize=17)
    fig.savefig(figures / "benchmark.png", dpi=160)
    fig.savefig(figures / "benchmark.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, category in zip(axes, CATEGORIES):
        for method in methods:
            rows = [r for r in predictions if r["category"] == category and r["method"] == method]
            fpr, tpr, _ = roc_curve([int(r["label"]) for r in rows], [float(r["score"]) for r in rows])
            axis.plot(fpr, tpr, label=method, color=colors[method], linewidth=2)
            measured = next(r for r in results if r["category"] == category and r["method"] == method)
            axis.scatter([measured["normal_flag_rate"]], [measured["defect_recall"]], color=colors[method], marker="o", s=40)
        axis.plot([0, 1], [0, 1], "--", color="#aaaaaa", linewidth=1)
        axis.set(title=category, xlabel="Normal false-flag rate", ylabel="Defect recall", xlim=(0, 1), ylim=(0, 1.03))
        axis.grid(alpha=.12)
    axes[0].legend(frameon=False)
    fig.suptitle("Frozen-test ROC curves / dots = normal-validation q95 policy", fontsize=16)
    fig.savefig(figures / "roc.png", dpi=160)
    fig.savefig(figures / "roc.svg")
    plt.close(fig)
    # Honest failure examples, chosen after evaluation for explanation, never tuning.
    manifest = {r["path"]: r for r in load_manifest()["records"]}
    chosen = []
    failure_method = "patchcore_hd" if "patchcore_hd" in methods else "patchcore"
    for category in CATEGORIES:
        rows = [r for r in predictions if r["category"] == category and r["method"] == failure_method]
        missed = sorted([r for r in rows if int(r["label"]) == 1 and r["decision"] == "pass"], key=lambda r: float(r["score"]))
        false_flags = sorted([r for r in rows if int(r["label"]) == 0 and r["decision"] != "pass"], key=lambda r: -float(r["score"]))
        for tag, samples in [("Missed defect", missed), ("Normal falsely flagged", false_flags)]:
            if samples:
                chosen.append((tag, samples[0]))
    cell_width, cell_height = 320, 225
    canvas = Image.new("RGB", (cell_width*3, 45 + len(chosen)*cell_height + 40), "#fafbf8")
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), f"{failure_method.upper()} FAILURE CASES / original | ground-truth mask | anomaly overlay", fill="#15251b")
    evidence = []
    for i, (tag, pred) in enumerate(chosen):
        row = manifest[pred["path"]]
        detector = Detector.load(ARTIFACTS / row["category"] / f"{failure_method}.pt", choose_device())
        with Image.open(DATA / row["path"]) as source:
            original = source.convert("RGB")
            inference = detector.infer(original)
        original, overlay, _ = heat_overlay(original, inference["anomaly_map"], detector.calibration["heatmap_scale"])
        if row["mask"]:
            with Image.open(DATA / row["mask"]) as mask:
                mask = mask.convert("RGB")
        else:
            mask = Image.new("RGB", original.size, "black")
        y = 45 + i*cell_height
        draw.text((15, y), f"{row['category']} / {tag} / {pred['illumination']} / score {float(pred['score']):.3f}", fill="#26372c")
        for j, im in enumerate([original, mask, overlay]):
            im.thumbnail((300, 185))
            canvas.paste(im, (j*cell_width + (cell_width-im.width)//2, y+28+(185-im.height)//2))
        evidence.append(dict(case=tag, **pred))
    draw.text((15, canvas.height-25), "Source: MVTec AD 2 / CC BY-NC-SA 4.0. Selected failures illustrate limits; no test-score tuning.", fill="#4d5e52")
    canvas.save(figures / "failure-cases.png")
    (reports / "failure-cases.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    package_names = ["torch", "torchvision", "numpy", "scipy", "scikit-learn", "Pillow", "fastapi", "uvicorn", "pytest", "httpx", "requests", "matplotlib"]
    environment = dict(packages={n: importlib.metadata.version(n) for n in package_names},
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       torch_cuda=torch.version.cuda, dataset_revision=load_manifest()["revision"],
                       image_count=len(manifest), pixel_evaluation_resolution=128)
    (reports / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    (figures / "DATA_LICENSE.md").write_text("Failure-case images derive from MVTec AD 2, CC BY-NC-SA 4.0.\nPublisher: https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2\nCharts: computed by this project from frozen public-test predictions.\n", encoding="utf-8")
    print("Charts, failure cases and environment provenance written.")


if __name__ == "__main__":
    create_assets()
