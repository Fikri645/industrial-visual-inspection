import asyncio
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import threading
from typing import Literal
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.config import ROOT, DATA, ARTIFACTS, CATEGORIES
from src.data import load_manifest
from src.models import Detector, PatchFeatures, choose_device
from src.calibration import decide
from src.review import ReviewStore
from src.visuals import heat_overlay, encode_image
import torch

RUNTIME = Path(os.environ.get("INSPECTION_RUNTIME", ROOT / "runtime"))
RUNTIME.mkdir(parents=True, exist_ok=True)
store = ReviewStore(RUNTIME / "reviews.sqlite3")
lock = threading.Lock()
app = FastAPI(title="Inspect / Industrial Visual Inspection", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


def check_model(category, method):
    if category not in CATEGORIES or method not in {"patchcore", "patchcore_hd", "autoencoder"}:
        raise HTTPException(422, "Choose a supported category and model")
    path = ARTIFACTS / category / f"{method}.pt"
    if not path.exists():
        raise HTTPException(503, "Model is not trained yet. Run python -m src.train.")
    return path


@lru_cache(maxsize=1)
def backbone():
    model = PatchFeatures(pretrained=False)
    model.load_state_dict(torch.load(ARTIFACTS / "backbone.pt", map_location="cpu", weights_only=True))
    return model.to(choose_device(os.environ.get("INSPECTION_DEVICE", "auto")))


@lru_cache(maxsize=9)
def detector_for(category, method):
    return Detector.load(check_model(category, method), choose_device(os.environ.get("INSPECTION_DEVICE", "auto")),
                         backbone=backbone() if method.startswith("patchcore") else None)


def inspect_image(image, category, method, brightness, image_name):
    with lock:
        detector = detector_for(category, method)
        image = ImageOps.exif_transpose(image).convert("RGB")
        if brightness != 1:
            image = ImageEnhance.Brightness(image).enhance(brightness)
        result = detector.infer(image)
        original, overlay, area = heat_overlay(image, result["anomaly_map"], detector.calibration["heatmap_scale"])
        payload = dict(category=category, method=method, score=result["score"],
                       decision=decide(result["score"], detector.calibration),
                       latency_ms=result["latency_ms"], flagged_area=area,
                       calibration=detector.calibration, brightness=brightness)
        inspection_id = uuid.uuid4().hex
        folder = RUNTIME / "images"
        folder.mkdir(exist_ok=True)
        original.save(folder / f"{inspection_id}.jpg", quality=90)
        overlay.save(folder / f"{inspection_id}-overlay.jpg", quality=90)
        store.add(payload, image_name, inspection_id)
    return dict(**payload, id=inspection_id, original=encode_image(original), overlay=encode_image(overlay))


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
def health():
    return dict(status="ok", device=str(choose_device(os.environ.get("INSPECTION_DEVICE", "auto"))),
                models=[f"{c}/{m}" for c in CATEGORIES for m in ("patchcore", "patchcore_hd", "autoencoder")
                        if (ARTIFACTS / c / f"{m}.pt").exists()])


@app.get("/api/examples")
def examples(category: str = "can"):
    if category not in CATEGORIES:
        raise HTTPException(422, "Unsupported category")
    if not (DATA / "manifest.json").exists():
        return []
    rows = [r for r in load_manifest()["records"] if r["category"] == category and r["split"] == "test_public"]
    selected = []
    for label in (0, 1):
        candidates = [r for r in rows if r["label"] == label]
        # Diversity by illumination instead of selecting the easiest model examples.
        for tag in sorted({r["illumination"] for r in candidates}):
            row = next(r for r in candidates if r["illumination"] == tag)
            selected.append(dict(id=row["sha256"], label="Normal" if label == 0 else "Defect",
                                 illumination=tag, category=category))
    return selected


@lru_cache(maxsize=1)
def example_index():
    return {r["sha256"]: r for r in load_manifest()["records"] if r["split"] == "test_public"}


@app.get("/api/example-image/{image_id}")
def example_image(image_id: str):
    row = example_index().get(image_id)
    if row is None:
        raise HTTPException(404, "Example not found")
    return FileResponse(DATA / row["path"])


class ExampleRequest(BaseModel):
    example_id: str
    category: Literal["can", "fabric", "walnuts"]
    method: Literal["patchcore", "patchcore_hd", "autoencoder"] = "patchcore"
    brightness: float = Field(default=1., ge=.5, le=1.5)


@app.post("/api/inspect-example")
async def inspect_example(body: ExampleRequest):
    check_model(body.category, body.method)
    row = example_index().get(body.example_id)
    if row is None or row["category"] != body.category:
        raise HTTPException(422, "Example does not match the selected category")
    with Image.open(DATA / row["path"]) as image:
        image = image.copy()
    return await asyncio.to_thread(inspect_image, image, body.category, body.method, body.brightness, row["path"])


@app.post("/api/inspect")
async def inspect_upload(file: UploadFile = File(...), category: str = Form(...),
                         method: str = Form("patchcore"), brightness: float = Form(1.)):
    check_model(category, method)
    if not .5 <= brightness <= 1.5:
        raise HTTPException(422, "Brightness must be between 0.5 and 1.5")
    content = await file.read(15 * 1024 * 1024 + 1)
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(413, "Use an image smaller than 15 MB")
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > 32_000_000:
                raise HTTPException(413, "Use an image below 32 megapixels")
            image.load()
            image = image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Upload a valid PNG, JPEG or WebP image") from exc
    return await asyncio.to_thread(inspect_image, image, category, method, brightness, Path(file.filename or "upload").name)


@app.get("/api/reviews")
def reviews(pending: bool = True):
    return store.list(pending)


class ReviewRequest(BaseModel):
    action: Literal["accepted", "rejected"]
    note: str = Field(min_length=3, max_length=1000)


@app.post("/api/reviews/{inspection_id}")
def resolve(inspection_id: str, body: ReviewRequest):
    try:
        store.resolve(inspection_id, body.action, body.note)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return dict(status=body.action)


@app.post("/api/reviews/{inspection_id}/request")
def request_review(inspection_id: str):
    try:
        store.request_review(inspection_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return dict(status="pending")


@app.get("/api/review-image/{inspection_id}")
def review_image(inspection_id: str, overlay: bool = True):
    if len(inspection_id) != 32 or any(c not in "0123456789abcdef" for c in inspection_id):
        raise HTTPException(404, "Inspection not found")
    path = RUNTIME / "images" / f"{inspection_id}{'-overlay' if overlay else ''}.jpg"
    if not path.exists():
        raise HTTPException(404, "Inspection not found")
    return FileResponse(path)


@app.get("/api/export")
def export():
    return JSONResponse(store.export(), headers={"Content-Disposition": 'attachment; filename="inspection-audit.json"'})


@app.get("/api/benchmark")
def benchmark():
    path = ROOT / "reports" / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
