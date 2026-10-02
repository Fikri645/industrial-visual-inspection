import csv
import json
from .config import ROOT
from .evaluate import write_report


def finalize():
    reports = ROOT / "reports"
    results, rows = [], []
    for folder in (reports / "baseline320", reports / "high-resolution"):
        results.extend(json.loads((folder / "results.json").read_text(encoding="utf-8")))
        with (folder / "predictions.csv").open(encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    write_report(results, reports)
    with (reports / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Final report:", len(results), "model/category combinations;", len(rows), "predictions")


if __name__ == "__main__":
    finalize()
