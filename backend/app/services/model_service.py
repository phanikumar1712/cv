"""
Model service: loads the trained .keras model + class names once at startup
and exposes a thread-safe predict helper for the API layer.

The saved model graph already contains rescaling + augmentation layers, so
serving-time preprocessing is: RGB -> resize -> batch of 1 (values 0-255).
"""

import json
import logging
import threading

import numpy as np
import tensorflow as tf
from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger("model_service")

IMG_SIZE = (224, 224)  # MobileNetV2 native input size
TOP_K = 3              # how many ranked predictions the API returns

_lock = threading.Lock()
_model: tf.keras.Model | None = None
_class_names: list[str] | None = None


def load_model() -> None:
    """Load model artifacts. Called once at app startup (and by tests)."""
    global _model, _class_names

    settings = get_settings()
    if not settings.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {settings.MODEL_PATH}. "
            "Train it first: python ml/train.py"
        )
    if not settings.CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {settings.CLASS_NAMES_PATH}"
        )

    with open(settings.CLASS_NAMES_PATH, encoding="utf-8") as f:
        _class_names = json.load(f)["classes"]

    with _lock:
        _model = tf.keras.models.load_model(settings.MODEL_PATH)

    expected = len(_class_names)
    actual = int(_model.output_shape[-1])
    if actual != expected:
        raise RuntimeError(
            f"Model outputs {actual} classes but class_names.json lists {expected}. "
            "Artifacts are inconsistent — retrain the model."
        )
    logger.info("Model loaded: %d classes %s", expected, _class_names)


def is_loaded() -> bool:
    return _model is not None


def preprocess(img: Image.Image) -> np.ndarray:
    """RGB PIL image -> float32 batch of shape (1, 224, 224, 3), values 0-255.

    (The [-1, 1] rescaling lives inside the saved model graph — identical to
    training-time preprocessing, so there is no train/serve skew.)
    """
    img = img.convert("RGB").resize(IMG_SIZE)
    return np.asarray(img, dtype=np.float32)[np.newaxis, ...]


def predict_proba(batch: np.ndarray) -> np.ndarray:
    """
    Softmax probabilities for a batch, with horizontal-flip test-time augmentation.

    TTA averages the prediction of the image and of its mirror and was measured on
    the held-out test split (437 images, same split+seed as ml/evaluate.py):
    accuracy 0.7185 -> 0.7300, macro F1 0.7025 -> 0.7063 (15 predictions fixed,
    10 broken, net +5; McNemar exact p = 0.42). That is a small, NOT statistically
    significant gain for ~2x the inference cost — it is kept because it never
    regressed, but it is not what limits accuracy. The deployed model scores
    0.7185, well below the 0.8352 recorded in models/metrics.json.

    Keep in sync with ml/evaluate.py, which uses the same TTA rule so that the
    published metrics describe the actual serving path.
    """
    probs = _model.predict(batch, verbose=0)
    flipped = _model.predict(np.flip(batch, axis=2), verbose=0)  # NHWC: width axis
    return (probs + flipped) / 2.0


def predict(img: Image.Image) -> dict:
    """
    Classify one image. Returns the top-1 label plus the ranked top-K.

    {"injury_type": str, "confidence": float, "top_predictions": [...]}

    NOTE: this is image classification only — the result is an AI-assisted
    hint, not a medical diagnosis, and confidence is NOT medical severity.
    """
    if _model is None or _class_names is None:
        raise RuntimeError("Model is not loaded.")  # translated to HTTP 503 upstream

    batch = preprocess(img)
    probs = predict_proba(batch)[0]
    idx = int(np.argmax(probs))

    ranked = np.argsort(probs)[::-1][:TOP_K]
    top_predictions = [
        {"injury_type": _class_names[i], "confidence": round(float(probs[i]), 4)}
        for i in ranked
    ]

    return {
        "injury_type": _class_names[idx],
        "confidence": round(float(probs[idx]), 4),
        "top_predictions": top_predictions,
    }
