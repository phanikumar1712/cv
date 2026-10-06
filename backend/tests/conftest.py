"""
Shared pytest fixtures.

Strategy:
  * Environment variables are set BEFORE the app is imported so Settings sees
    them (FIREBASE_ENABLED=false -> mock notification mode for tests).
  * A tiny real Keras model (2 classes) is built and saved into a temp dir so
    /api/classify-injury is exercised end-to-end with actual inference,
    without needing the full MobileNetV2 artifacts.
"""

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

# Must happen before importing the app: force mock notification mode.
for key, value in {"FIREBASE_ENABLED": "false"}.items():
    os.environ[key] = value

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402


def _make_png(rgb, size=(64, 64)) -> bytes:
    """Build a real PNG in memory (valid image for upload tests)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """
    Build a minimal keras model (2 classes) + class_names.json in a temp dir
    and point Settings at it. Runs once per test session.
    """
    import tensorflow as tf

    tmp = tmp_path_factory.mktemp("artifacts")
    classes = ["abrasion", "laceration"]

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)  # mirror the real head
    outputs = tf.keras.layers.Dense(len(classes), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.save(tmp / "best_model.keras")

    (tmp / "class_names.json").write_text(json.dumps({"classes": classes}))

    # Point the (cached) settings object at the temp artifacts.
    settings = get_settings()
    settings.MODEL_PATH = tmp / "best_model.keras"
    settings.CLASS_NAMES_PATH = tmp / "class_names.json"

    from app.services import model_service

    model_service.load_model()
    return tmp


@pytest.fixture(scope="session")
def client(tiny_model_dir):
    """TestClient with the model loaded (session-scoped: TF load is expensive)."""
    from app.main import app

    with TestClient(app) as c:  # context manager triggers the lifespan (loads model)
        yield c


@pytest.fixture()
def png_bytes() -> bytes:
    return _make_png((180, 60, 60))


@pytest.fixture()
def jpeg_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 120, 40)).save(buf, format="JPEG")
    return buf.getvalue()
