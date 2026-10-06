"""
API routes: health, injury classification and pre-briefing.

Kept thin — validation lives in schemas/utils, business logic in services.
"""

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.config import Settings, get_settings
from app.schemas.injury import ClassificationResult
from app.schemas.prebrief import PreBriefRequest, PreBriefResponse
from app.services import model_service, notification_service
from app.utils.image_utils import validate_image

logger = logging.getLogger("api")

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------ health ----


@router.get("/health", tags=["health"])
def health() -> dict:
    """Liveness probe. Confirms the API is up (does not require the model)."""
    return {"status": "ok"}


# ------------------------------------------------------------- classify -------


@router.post(
    "/classify-injury",
    response_model=ClassificationResult,
    tags=["injury"],
    responses={
        400: {"description": "Empty or corrupt image"},
        413: {"description": "File or image dimensions too large"},
        415: {"description": "Unsupported media type"},
        503: {"description": "Model not loaded"},
    },
)
async def classify_injury(
    file: UploadFile = File(..., description="Injury/wound image (JPEG, PNG, WEBP or BMP)"),
    settings: Settings = Depends(get_settings),
) -> ClassificationResult:
    """
    Classify an uploaded injury image with the MobileNetV2 model.

    Returns an AI-assisted classification hint — **not** a medical diagnosis.
    `confidence` is model confidence, NOT medical severity.
    """
    if not model_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Check server startup logs.",
        )

    file_bytes = await file.read()
    # Validate (size, MIME type, decodability) and normalize to RGB.
    img = validate_image(file_bytes, file.content_type, settings.max_upload_bytes)

    try:
        result = model_service.predict(img)
    except Exception:  # noqa: BLE001 - never leak internal model errors
        logger.exception("Inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not analyze the image. Please try another image.",
        )
    return ClassificationResult(**result)



# ------------------------------------------------------------- prebrief -------


@router.post(
    "/prebrief",
    response_model=PreBriefResponse,
    tags=["prebrief"],
    responses={422: {"description": "Invalid patient/case data"}},
)
def create_prebrief(
    case: PreBriefRequest,
    settings: Settings = Depends(get_settings),
) -> PreBriefResponse:
    """
    Create a hospital pre-briefing and notify the hospital.

    `severity` is chosen/confirmed by the human responder — the model never
    infers severity, and model confidence is never presented as severity.
    """
    outcome = notification_service.send_prebrief_notification(case)

    if outcome["sent"]:
        return PreBriefResponse(
            notification_sent=True,
            mock=False,
            message_id=outcome["message_id"],
            case_id=outcome["case"]["case_id"],
        )
    if outcome["mock"]:
        logger.info(
            "Pre-brief %s accepted (mock notification mode)", outcome["case"]["case_id"]
        )
        return PreBriefResponse(
            notification_sent=False,
            mock=True,
            message_id=None,
            case_id=outcome["case"]["case_id"],
        )

    # Real mode attempted but FCM failed: case acknowledged, delivery failed.
    return PreBriefResponse(
        status="partial",
        message="Pre-briefing recorded but notification delivery failed",
        notification_sent=False,
        mock=False,
        case_id=outcome["case"]["case_id"],
    )


# ------------------------------------------------- mock cases (dashboard) -----


@router.get("/mock-cases", tags=["prebrief"])
def get_mock_cases() -> dict:
    """
    Incoming cases received while Firebase is disabled (mock mode).

    The hospital dashboard polls this in local development; with Firebase
    enabled the dashboard receives FCM pushes instead.
    """
    cases = notification_service.get_mock_cases()
    return {"cases": cases}


@router.delete("/mock-cases", tags=["prebrief"])
def clear_mock_cases() -> dict:
    """Clear the mock case list (demo/test helper)."""
    notification_service.clear_mock_cases()
    return {"status": "cleared"}
