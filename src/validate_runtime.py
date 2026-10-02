"""CPU real-model checks, separate from offline tests and GPU benchmark."""
import io
import json
import os
from fastapi.testclient import TestClient
from PIL import Image
from .config import CATEGORIES, DATA, ROOT
from .data import load_manifest


def validate():
    os.environ["INSPECTION_DEVICE"] = "cpu"
    os.environ["INSPECTION_RUNTIME"] = str(ROOT / "output" / "validation" / "runtime")
    from api.main import app
    results = []
    manifest = load_manifest()
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["device"] == "cpu" and len(health["models"]) == 9
        for category in CATEGORIES:
            for method in ("patchcore", "patchcore_hd", "autoencoder"):
                for label in (0, 1):
                    row = next(r for r in manifest["records"] if r["category"] == category and r["split"] == "test_public" and r["label"] == label)
                    body = dict(example_id=row["sha256"], category=category, method=method, brightness=1.)
                    response = client.post("/api/inspect-example", json=body)
                    assert response.status_code == 200, response.text
                    prediction = response.json()
                    assert prediction["category"] == category and prediction["method"] == method
                    assert prediction["original"].startswith("data:image/jpeg;base64,")
                    assert prediction["overlay"].startswith("data:image/jpeg;base64,")
                    assert prediction["score"] >= 0 and prediction["latency_ms"] > 0
                    pending = client.get("/api/reviews").json()
                    if prediction["decision"] != "pass":
                        assert any(r["id"] == prediction["id"] for r in pending)
                        response = client.post("/api/reviews/"+prediction["id"], json=dict(action="accepted" if label == 0 else "rejected", note="Automated QA sample with known public-test label"))
                        assert response.status_code == 200
                    elif label == 1:
                        assert client.post("/api/reviews/"+prediction["id"]+"/request").status_code == 200
                        assert client.post("/api/reviews/"+prediction["id"], json=dict(action="rejected", note="Automated QA: request and correct a model false pass")).status_code == 200
                    results.append(dict(category=category, method=method, label=label,
                                        decision=prediction["decision"], score=prediction["score"],
                                        cold_or_warm_cpu_ms=prediction["latency_ms"]))
        buffer = io.BytesIO()
        row = next(r for r in manifest["records"] if r["category"] == "can" and r["split"] == "test_public")
        with Image.open(DATA / row["path"]) as image:
            image.resize((640, 320)).save(buffer, format="JPEG")
        upload = client.post("/api/inspect", data=dict(category="can", method="patchcore"),
                             files={"file": ("qa-upload.jpg", buffer.getvalue(), "image/jpeg")})
        assert upload.status_code == 200
        assert client.post("/api/inspect", data=dict(category="other"), files={"file": ("x.png", b"bad")}).status_code == 422
        assert client.post("/api/inspect", data=dict(category="can"), files={"file": ("x.png", b"bad")}).status_code == 422
        mismatch = client.post("/api/inspect-example", json=dict(example_id=row["sha256"], category="fabric", method="patchcore"))
        assert mismatch.status_code == 422
        audit = client.get("/api/export").json()
        assert len(audit["inspections"]) >= 19 and len(audit["events"]) >= 19
    output = dict(status="passed", real_cpu_model_cases=18, real_upload=True,
                  invalid_upload_rejected=True, unknown_category_rejected=True,
                  category_example_mismatch_rejected=True, persistent_audit_export=True,
                  model_pass_operator_override=True,
                  inspection_results=results,
                  note="QA uses its own SQLite store; no mock detector. These are functionality checks, not accuracy estimates.")
    (ROOT / "reports" / "validation.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    validate()
