import importlib
import io

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("INSPECTION_RUNTIME", str(tmp_path / "runtime"))
    from api import main
    main = importlib.reload(main)
    main.detector_for.cache_clear()
    monkeypatch.setattr(main, "check_model", lambda c, m: None)
    class TestDetector:
        calibration = dict(pass_threshold=1., reject_threshold=2., heatmap_scale=1., validation_count=43)
        def infer(self, image):
            return dict(score=1.5, anomaly_map=np.full((32, 32), 1.5, dtype=np.float32), latency_ms=3.)
    monkeypatch.setattr(main, "detector_for", lambda c, m: TestDetector())
    return TestClient(main.app), main


def test_upload_to_review_to_export(api):
    client, module = api
    buffer = io.BytesIO()
    Image.new("RGB", (80, 40), "white").save(buffer, format="PNG")
    response = client.post("/api/inspect", data=dict(category="can", method="patchcore"),
                           files={"file": ("part.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "review"
    assert body["original"].startswith("data:image/jpeg;base64,")
    uid = body["id"]
    assert client.get("/api/reviews").json()[0]["id"] == uid
    assert client.get("/api/review-image/"+uid).status_code == 200
    assert client.post("/api/reviews/"+uid, json=dict(action="accepted", note="Checked edge reflection")).status_code == 200
    assert client.get("/api/reviews").json() == []
    export = client.get("/api/export").json()
    assert export["inspections"][0]["decision"] == "review"
    assert len(export["events"]) == 2


def test_invalid_image_and_lighting_rejected(api):
    client, _ = api
    response = client.post("/api/inspect", data=dict(category="can"), files={"file": ("bad.png", b"not image", "image/png")})
    assert response.status_code == 422
    response = client.post("/api/inspect", data=dict(category="can", brightness=10), files={"file": ("x", b"x")})
    assert response.status_code == 422


def test_unknown_review_and_invalid_note(api):
    client, _ = api
    assert client.post("/api/reviews/unknown", json=dict(action="accepted", note="checked")).status_code == 404
    assert client.post("/api/reviews/unknown", json=dict(action="accepted", note=" ")).status_code == 422


def test_review_image_path_cannot_escape_runtime(api):
    client, _ = api
    assert client.get("/api/review-image/not-a-valid-id").status_code == 404
