"""
FastAPI application entrypoint.

Run from backend/:
    uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model once at startup; keep serving light on failure."""
    settings = get_settings()
    logger.info("Starting API | Firebase enabled: %s", settings.FIREBASE_ENABLED)

    from app.services import model_service

    try:
        model_service.load_model()
        logger.info("ML model ready.")
    except FileNotFoundError as exc:
        # Prototype-friendly: API still starts (health + prebrief work) so the
        # team can develop the notification/dashboard flow before training.
        logger.warning("%s — /api/classify-injury will return 503 until trained.", exc)
    except Exception:  # noqa: BLE001 - corrupted artifacts etc.
        logger.exception("Model failed to load — /api/classify-injury will return 503.")

    yield
    logger.info("API shutting down.")


settings = get_settings()

app = FastAPI(
    title="Injury Detection + Hospital Pre-Briefing API",
    description=(
        "AI-assisted injury image classification (MobileNetV2) plus hospital "
        "pre-briefing notifications.\n\n"
        "**Prototype only.** AI classification is not a medical diagnosis and "
        "model confidence is not medical severity — severity is entered and "
        "confirmed by the human responder."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: locked down to the configured frontend origin(s) via env var.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

app.include_router(router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Never leak stack traces to clients; log them server-side instead."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )
