import base64
import io
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import pytest
import torch

from src.calibration import calibrate, decide
from src.data import decode_mask, validate_manifest
from src.evaluate import summarize
from src.models import Autoencoder, greedy_coreset, image_tensor, nearest_distances
from src.review import ReviewStore
from src.visuals import heat_overlay


def test_calibration_is_validation_only_and_boundary_policy():
    scores = np.arange(100.)
    calibration = calibrate(scores, np.linspace(0, 1, 1000))
    assert calibration["validation_count"] == 100
    assert decide(calibration["pass_threshold"], calibration) == "pass"
    assert decide(calibration["reject_threshold"], calibration) == "review"
    assert decide(100., calibration) == "reject"


@pytest.mark.parametrize("scores", [[1]*9, [float("nan")]*10, [float("inf")]*10])
def test_invalid_calibration_fails(scores):
    with pytest.raises(ValueError):
        calibrate(scores, [1, 2])


def test_nonfinite_score_is_not_a_pass():
    with pytest.raises(ValueError):
        decide(float("nan"), {"pass_threshold": 1, "reject_threshold": 2})


def test_fiftyone_mask_decode_preserves_binary_localization():
    mask = np.zeros((12, 15), dtype=np.uint8)
    mask[3:7, 4:8] = 255
    buffer = io.BytesIO()
    np.save(buffer, mask)
    encoded = base64.b64encode(zlib.compress(buffer.getvalue())).decode()
    sample = {"segmentation": {"mask": {"$binary": {"base64": encoded}}}}
    np.testing.assert_array_equal(decode_mask(sample), mask)


def record(split, label=0, digest="abc", path=None):
    return dict(path=path or split+"/1.png", split=split, label=label, sha256=digest,
                mask="mask.png" if label else None)


def test_manifest_rejects_hash_leakage():
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest({"records": [record("train"), record("test_public")]})


def test_manifest_rejects_training_defects():
    with pytest.raises(ValueError, match="Anomaly"):
        validate_manifest({"records": [record("train", 1)]})


def test_manifest_rejects_missing_mask():
    row = record("test_public", 1)
    row["mask"] = None
    with pytest.raises(ValueError, match="mask"):
        validate_manifest({"records": [row]})


def test_chunked_distances_match_direct_pairwise():
    torch.manual_seed(4)
    query, bank = torch.randn(19, 8, dtype=torch.float64), torch.randn(11, 8, dtype=torch.float64)
    actual = nearest_distances(query, bank, chunk_size=3)
    expected = torch.cdist(query, bank).min(1).values
    torch.testing.assert_close(actual, expected)


def test_coreset_returns_original_embeddings_and_is_seeded():
    source = torch.arange(240, dtype=torch.float32).reshape(30, 8)
    first = greedy_coreset(source, count=5, projection_dim=3)
    second = greedy_coreset(source, count=5, projection_dim=3)
    torch.testing.assert_close(first, second)
    assert first.shape == (5, 8)
    assert len(first.unique(dim=0)) == 5
    assert all(any(torch.equal(row, source_row) for source_row in source) for row in first)


def test_autoencoder_preserves_full_frame_dimensions():
    model = Autoencoder().eval()
    with torch.inference_mode():
        result = model(torch.rand(1, 3, 64, 64))
    assert result.shape == (1, 3, 64, 64)
    assert float(result.min()) >= 0 and float(result.max()) <= 1
    assert image_tensor(Image.new("RGB", (150, 25)), 64).shape == (3, 64, 64)


def test_overlay_has_fixed_scale_not_per_image_normalization():
    image = Image.new("RGB", (64, 32), (100, 100, 100))
    _, low, low_area = heat_overlay(image, np.full((16, 16), .2, dtype=np.float32), 1.)
    _, high, high_area = heat_overlay(image, np.full((16, 16), 1.5, dtype=np.float32), 1.)
    assert low.size == high.size == image.size
    assert not np.array_equal(np.asarray(low), np.asarray(high))
    assert low_area == 0 and high_area == 1


def test_public_metrics_separate_review_and_automatic_reject():
    predictions = [dict(label=0, score=.2, decision="pass", latency_ms=1),
                   dict(label=0, score=1.2, decision="review", latency_ms=2),
                   dict(label=1, score=1.5, decision="review", latency_ms=3),
                   dict(label=1, score=2.5, decision="reject", latency_ms=4)]
    summary = summarize(predictions)
    assert summary["image_auroc"] == 1.
    assert summary["defect_recall"] == 1.
    assert summary["automatic_defect_recall"] == .5
    assert summary["normal_flag_rate"] == .5
    assert summary["normal_reject_rate"] == 0


def test_review_persists_with_immutable_model_decision(tmp_path):
    db = tmp_path / "reviews.sqlite3"
    store = ReviewStore(db)
    uid = store.add(dict(category="can", method="patchcore", score=4., decision="reject"), "x.png")
    store.resolve(uid, "accepted", "Surface reflection, no visible defect")
    reloaded = ReviewStore(db)
    assert reloaded.list()[0]["decision"] == "reject"
    assert reloaded.list()[0]["status"] == "accepted"
    assert reloaded.list()[0]["operator_note"] == "Surface reflection, no visible defect"
    assert reloaded.list(pending_only=True) == []
    assert [e["action"] for e in reloaded.export()["events"]] == ["inspected", "accepted"]
    with pytest.raises(ValueError):
        reloaded.resolve(uid, "rejected", "Changed mind")


def test_concurrent_review_has_single_resolution(tmp_path):
    store = ReviewStore(tmp_path / "reviews.sqlite3")
    uid = store.add(dict(category="can", method="patchcore", score=2., decision="review"), "x.png")
    def resolve(action):
        try:
            store.resolve(uid, action, "Operator checked")
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(resolve, ["accepted", "rejected"]))
    assert sum(results) == 1
    assert len(store.export()["events"]) == 2


def test_false_pass_can_be_reviewed_without_erasing_model_prediction(tmp_path):
    store = ReviewStore(tmp_path / "reviews.sqlite3")
    uid = store.add(dict(category="can", method="patchcore", score=.5, decision="pass"), "missed-defect.png")
    store.request_review(uid)
    store.request_review(uid)  # Idempotent: do not duplicate audit events.
    assert store.list(pending_only=True)[0]["decision"] == "pass"
    store.resolve(uid, "rejected", "Visible scratch missed by the model")
    assert store.list()[0]["status"] == "rejected"
    assert store.list()[0]["decision"] == "pass"
    assert [e["action"] for e in store.export()["events"]] == ["inspected", "review_requested", "rejected"]
