import argparse
import json
import time

from PIL import Image
import torch
from .config import ARTIFACTS, CATEGORIES, DATA, SIZE, SEED
from .data import rows_for, load_manifest
from .models import Detector, choose_device, fit_patchcore, fit_autoencoder
from .calibration import calibrate


def train(category, method, epochs=30, size=SIZE, device_name="auto"):
    device = choose_device(device_name)
    manifest = load_manifest()
    train_rows, val_rows = rows_for(category, "train"), rows_for(category, "validation")
    if not train_rows or not val_rows:
        raise ValueError("Download data before training")
    print(f"{category}/{method}: {len(train_rows)} train, {len(val_rows)} calibration; {device}", flush=True)
    paths = [DATA / r["path"] for r in train_rows]
    started = time.perf_counter()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if method.startswith("patchcore"):
        hd = method == "patchcore_hd"
        bank_size, candidates, patches = (8192, 90000, 512) if hd else (2048, 60000, 128)
        model, bank = fit_patchcore(paths, device, size, bank_size, candidates, patches)
        if not (ARTIFACTS / "backbone.pt").exists():
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ARTIFACTS / "backbone.pt")
        detector = Detector(method, model, device, size, bank)
        checkpoint = dict(bank=bank, bank_size=len(bank), candidate_limit=candidates,
                          patches_per_image=patches, projection_dim=128,
                          backbone="wide_resnet50_2_imagenet1k_v1_layer2_layer3")
    else:
        model, losses = fit_autoencoder(paths, device, epochs, size)
        detector = Detector(method, model, device, size)
        checkpoint = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                          epochs=epochs, train_losses=losses)
    scores, values = [], []
    for row in val_rows:
        with Image.open(DATA / row["path"]) as image:
            result = detector.infer(image)
        scores.append(result["score"])
        values.extend(result["anomaly_map"][::8, ::8].flatten().tolist())
    calibration = calibrate(scores, values)
    checkpoint.update(method=method, category=category, size=size, seed=SEED,
                      train_count=len(train_rows), calibration=calibration,
                      dataset_revision=manifest["revision"], fit_seconds=time.perf_counter()-started,
                      train_paths=[r["path"] for r in train_rows],
                      validation_paths=[r["path"] for r in val_rows])
    folder = ARTIFACTS / category
    folder.mkdir(exist_ok=True)
    torch.save(checkpoint, folder / f"{method}.pt")
    summary = {k: v for k, v in checkpoint.items() if k not in {"bank", "state_dict", "train_paths", "validation_paths"}}
    (folder / f"{method}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--methods", nargs="+", choices=("patchcore", "patchcore_hd", "autoencoder"), default=["patchcore", "autoencoder"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-existing", action="store_true", help="Resume completed, compatible model checkpoints")
    args = parser.parse_args()
    if args.size % 16:
        parser.error("Image size must be divisible by 16")
    for category in args.categories:
        for method in args.methods:
            existing = ARTIFACTS / category / f"{method}.pt"
            if args.skip_existing and existing.exists():
                saved = torch.load(existing, map_location="cpu", weights_only=True)
                if saved["size"] != args.size or (method == "autoencoder" and saved["epochs"] != args.epochs):
                    raise ValueError("Existing checkpoint has a different training configuration")
                print(f"Already trained: {category}/{method}", flush=True)
                continue
            train(category, method, args.epochs, args.size, args.device)
