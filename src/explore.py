"""Preserve baseline results, fit HD variant, then evaluate and merge."""
import json
import shutil
import time

from .config import CATEGORIES, ROOT
from .train import train
from .evaluate import evaluate, write_report
from .models import choose_device
from .finalize_report import finalize
import csv


def run():
    reports = ROOT / "reports"
    while not (reports / "predictions.csv").exists():
        time.sleep(3)
    baseline = reports / "baseline320"
    baseline.mkdir(exist_ok=True)
    if not (baseline / "results.json").exists():
        rows = json.loads((reports / "results.json").read_text(encoding="utf-8"))
        if len(rows) != 6 or any(r["method"] == "patchcore_hd" for r in rows):
            raise ValueError("Expected completed six-model original benchmark")
        for name in ("results.json", "results.md", "predictions.csv"):
            shutil.copy2(reports / name, baseline / name)
    for category in CATEGORIES:
        train(category, "patchcore_hd", size=640)
    results, all_predictions = [], []
    output = reports / "high-resolution"
    for category in CATEGORIES:
        summary, predictions = evaluate(category, "patchcore_hd", choose_device())
        results.append(summary)
        all_predictions.extend(predictions)
        write_report(results, output)
        print(json.dumps({k: summary[k] for k in ("category", "method", "image_auroc", "defect_recall", "normal_flag_rate")}), flush=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    finalize()


if __name__ == "__main__":
    run()
