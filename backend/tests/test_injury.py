"""Tests for POST /api/classify-injury (validation + real inference)."""

import io

from PIL import Image


def _png(rgb=(150, 60, 60), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------- happy path --------


def test_classify_valid_png(client, tiny_model_dir):
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("wound.png", _png(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["injury_type"] in ("abrasion", "laceration")
    assert 0.0 <= body["confidence"] <= 1.0


def test_classify_valid_jpeg(client, tiny_model_dir):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 120, 40)).save(buf, format="JPEG")
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("wound.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert resp.status_code == 200
    assert set(resp.json()) == {"injury_type", "confidence", "top_predictions"}


def test_classify_returns_ranked_top_predictions(client, tiny_model_dir):
    """The ranked list must mirror the top-level result and stay sorted."""
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("wound.png", _png(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    top = body["top_predictions"]

    assert 1 <= len(top) <= 3                # tiny fixture model has only 2 classes
    assert {e["injury_type"] for e in top} <= {"abrasion", "laceration"}
    assert all(0.0 <= e["confidence"] <= 1.0 for e in top)

    # descending order
    confs = [e["confidence"] for e in top]
    assert confs == sorted(confs, reverse=True)

    # the top-level fields are exactly the first ranked entry
    assert body["injury_type"] == top[0]["injury_type"]
    assert body["confidence"] == top[0]["confidence"]


def test_classify_grayscale_image_converted(client, tiny_model_dir):
    """Grayscale (mode 'L') PNGs must be accepted and converted to RGB."""
    buf = io.BytesIO()
    Image.new("L", (64, 64), 128).save(buf, format="PNG")
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("gray.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200


# --------------------------------------------------------- validation --------


def test_classify_missing_file(client):
    resp = client.post("/api/classify-injury")
    assert resp.status_code == 422  # FastAPI: required field absent


def test_classify_invalid_file_type(client):
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
    )
    assert resp.status_code == 415
    assert "Unsupported file type" in resp.json()["detail"]


def test_classify_corrupt_image_bytes(client):
    # Correct MIME type, but garbage content.
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("fake.png", b"\x89PNG\r\n\x1a\nGARBAGE", "image/png")},
    )
    assert resp.status_code == 400
    assert "corrupt" in resp.json()["detail"].lower() or "invalid" in resp.json()["detail"].lower()


def test_classify_empty_file(client):
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp.status_code == 400


def test_classify_oversized_file_rejected(client, monkeypatch):
    """A file above the configured limit must be rejected with 413."""
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0, raising=False)
    # max_upload_bytes is a property computed from MAX_UPLOAD_MB -> 0 bytes.

    resp = client.post(
        "/api/classify-injury",
        files={"file": ("big.png", _png(), "image/png")},
    )
    assert resp.status_code == 413


def test_classify_oversized_dimensions_rejected(client, tiny_model_dir, monkeypatch):
    """Images above the pixel guard must be rejected before decoding."""
    import app.utils.image_utils as image_utils

    # 1000x1000 = 1 MP; set the guard below that so the image trips it.
    monkeypatch.setattr(image_utils, "MAX_PIXELS", 500_000)

    buf = io.BytesIO()
    Image.new("RGB", (1000, 1000), (10, 10, 10)).save(buf, format="PNG")
    resp = client.post(
        "/api/classify-injury",
        files={"file": ("big.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 413
