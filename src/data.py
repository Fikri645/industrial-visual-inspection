"""Pinned public-split acquisition; no private benchmark data."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import time
import zlib

import numpy as np
from PIL import Image
import requests
from .config import CATEGORIES, DATA, DATASET, REVISION


def decode_mask(sample):
    encoded = sample.get("segmentation", {}).get("mask", {}).get("$binary", {}).get("base64")
    if not encoded:
        return None
    arr = np.load(io.BytesIO(zlib.decompress(base64.b64decode(encoded))), allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError("Expected a two-dimensional binary mask")
    return (arr > 0).astype(np.uint8) * 255


def acquire_one(sample, root, revision):
    category = sample["category_label"]["label"]
    split = sample["folder_type"]
    defect = sample["defect_label"]["label"]
    source = sample["filepath"]
    relative = Path(category) / split / defect / Path(source).name
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{source}"
        for attempt in range(5):
            try:
                response = requests.get(url, timeout=(20, 120))
                response.raise_for_status()
                # Decode before atomically exposing a downloaded image.
                image = Image.open(io.BytesIO(response.content))
                image.verify()
                temporary = target.with_suffix(".part")
                temporary.write_bytes(response.content)
                temporary.replace(target)
                break
            except (requests.RequestException, OSError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with Image.open(target) as image:
        width, height = image.size
        image.verify()
    mask = decode_mask(sample)
    mask_relative = None
    area = 0.0
    if defect != "good":
        if mask is None or mask.shape != (height, width):
            raise ValueError(f"Missing/misaligned anomaly mask: {source}")
        mask_relative = Path(category) / "ground_truth" / Path(source).name
        mask_target = root / mask_relative
        mask_target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(mask_target)
        area = float(np.mean(mask > 0))
    if split in {"train", "validation"} and defect != "good":
        raise ValueError("Training/validation must contain normal images only")
    return dict(path=relative.as_posix(), category=category, split=split,
                label=int(defect != "good"), mask=mask_relative.as_posix() if mask_relative else None,
                illumination=sample.get("shift_type", "unknown"), defect_area=area,
                width=width, height=height, source_path=source,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def acquire(categories=CATEGORIES, workers=12, root=DATA):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/samples.json", timeout=120)
    response.raise_for_status()
    metadata = response.json()
    selected = [s for s in metadata["samples"] if s["category_label"]["label"] in categories
                and s["folder_type"] in {"train", "validation", "test_public"}]
    if not selected:
        raise ValueError("No samples found for categories")
    (root / "source-metadata.json").write_bytes(response.content)
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(acquire_one, s, root, REVISION) for s in selected]
        for i, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if i % 50 == 0 or i == len(selected):
                print(f"downloaded and verified {i}/{len(selected)}", flush=True)
    records.sort(key=lambda r: r["path"])
    manifest = dict(dataset="MVTec AD 2 public splits", mirror=DATASET, revision=REVISION,
                    license="CC-BY-NC-SA-4.0", categories=list(categories), records=records)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    validate_manifest(manifest)
    print("Manifest ready:", len(records), "images", flush=True)


def validate_manifest(manifest):
    seen = {}
    paths = set()
    for row in manifest["records"]:
        if row["path"] in paths:
            raise ValueError("Duplicate image path")
        paths.add(row["path"])
        old = seen.get(row["sha256"])
        if old is not None and old != row["split"]:
            raise ValueError(f"Image hash leakage across {old}/{row['split']}")
        seen[row["sha256"]] = row["split"]
        if row["split"] in {"train", "validation"} and row["label"]:
            raise ValueError("Anomaly in training/validation")
        if row["label"] and not row["mask"]:
            raise ValueError("Anomalous test image missing mask")


def load_manifest(root=DATA):
    manifest = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def rows_for(category, split, root=DATA):
    return [r for r in load_manifest(root)["records"] if r["category"] == category and r["split"] == split]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    acquire(args.categories, args.workers)
