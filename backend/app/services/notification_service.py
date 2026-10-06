"""
Notification service: sends hospital pre-briefing alerts via Firebase Cloud
Messaging (topic messaging).

Modes (driven by FIREBASE_ENABLED env var):
  * false (default) -> MOCK mode: nothing leaves the machine; the payload is
    logged and kept in an in-memory store so the hospital dashboard demo works
    end-to-end with zero Firebase setup.
  * true  -> real FCM topic message via the Admin SDK. Credentials come from
    FIREBASE_CREDENTIALS_PATH (a service-account JSON that is git-ignored).

This module is the single integration point for notifications — a separate
team member's dispatch implementation can replace `send_prebrief_notification`
without touching the API layer.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import get_settings
from app.schemas.prebrief import PreBriefRequest

logger = logging.getLogger("notification_service")

# Small in-memory store for the mock/local mode so the hospital dashboard can
# poll for incoming cases. Not persistent — fine for a college prototype demo.
_MOCK_CASES: list[dict[str, Any]] = []

_firebase_app: Any | None = None


def _init_firebase() -> None:
    """Initialize the Firebase Admin SDK exactly once, from env-configured creds."""
    global _firebase_app
    if _firebase_app is not None:
        return

    import firebase_admin
    from firebase_admin import credentials

    settings = get_settings()
    cred_path = settings.FIREBASE_CREDENTIALS_PATH
    if not cred_path:
        raise RuntimeError(
            "FIREBASE_ENABLED=true but FIREBASE_CREDENTIALS_PATH is not set. "
            "Point it at your service-account JSON (never commit that file)."
        )

    cred = credentials.Certificate(cred_path)
    options = (
        {"projectId": settings.FIREBASE_PROJECT_ID} if settings.FIREBASE_PROJECT_ID else None
    )
    _firebase_app = firebase_admin.initialize_app(cred, options)
    logger.info("Firebase Admin SDK initialized (project=%s)", settings.FIREBASE_PROJECT_ID)


def build_notification_payload(case: PreBriefRequest) -> tuple[dict, dict]:
    """
    Build (notification, data_payload) for FCM.

    Notification (shown on device): 'Incoming Patient' title + summary body.
    Data payload (for the dashboard app to render the full case).

    Optional case fields may be None (classification-only pre-brief): absent
    values are omitted from the summary body and sent as empty strings in the
    data payload, which FCM requires to be string-valued. Nothing is ever
    inferred or substituted for a missing triage field.
    """
    parts = [case.injury_type]
    if case.severity:
        parts.append(f"Severity: {case.severity}")
    if case.eta_minutes is not None:
        parts.append(f"ETA: {case.eta_minutes} min")

    notification = {
        "title": "Incoming Patient",
        "body": " | ".join(parts),
    }
    data = {
        "patient_id": case.patient_id or "",
        "injury_type": case.injury_type,
        "severity": case.severity or "",
        "eta_minutes": "" if case.eta_minutes is None else str(case.eta_minutes),
    }
    return notification, data


def _case_dict(case: PreBriefRequest, case_id: str) -> dict:
    """Serializable snapshot of a case for the mock store / client display."""
    return {
        "case_id": case_id,
        "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient_id": case.patient_id,
        "patient_name": case.patient_name,
        "age": case.age,
        "blood_group": case.blood_group,
        "injury_type": case.injury_type,
        "confidence": case.confidence,
        "severity": case.severity,
        "condition": case.condition,
        "location": case.location,
        "eta_minutes": case.eta_minutes,
        "responder_id": case.responder_id,
    }


def send_prebrief_notification(case: PreBriefRequest) -> dict:
    """
    Deliver a hospital pre-briefing. Never raises for notification failures —
    the API records `notification_sent=false` and continues (patient care info
    is still acknowledged).

    Returns {"sent": bool, "mock": bool, "message_id": str | None, "case": dict}
    """
    settings = get_settings()
    case_id = uuid.uuid4().hex[:12].upper()
    notification, data = build_notification_payload(case)
    case_snapshot = _case_dict(case, case_id)

    if not settings.FIREBASE_ENABLED:
        # ---- MOCK MODE -----------------------------------------------------
        logger.info(
            "MOCK notification (Firebase disabled): %s -> %s",
            notification["title"],
            json.dumps(data),
        )
        _MOCK_CASES.append(case_snapshot)
        return {"sent": False, "mock": True, "message_id": None, "case": case_snapshot}

    # ---- REAL FCM MODE -----------------------------------------------------
    try:
        _init_firebase()
        from firebase_admin import messaging

        message = messaging.Message(
            notification=messaging.Notification(
                title=notification["title"], body=notification["body"]
            ),
            data=data,
            topic=settings.HOSPITAL_FCM_TOPIC,
        )
        message_id = messaging.send(message)
        logger.info("FCM notification sent: message_id=%s topic=%s",
                    message_id, settings.HOSPITAL_FCM_TOPIC)
        return {"sent": True, "mock": False, "message_id": message_id, "case": case_snapshot}
    except Exception as exc:  # noqa: BLE001 - never crash the API on FCM errors
        # Log the failure but do NOT expose provider internals to the client.
        logger.error("FCM send failed: %s", type(exc).__name__)
        return {"sent": False, "mock": False, "message_id": None, "case": case_snapshot}


# ----------------------------------------------------------- mock-mode API ----


def get_mock_cases() -> list[dict[str, Any]]:
    """Cases received while in mock mode, newest first (hospital dashboard polls this)."""
    return list(reversed(_MOCK_CASES))


def clear_mock_cases() -> None:
    """Test/demo helper."""
    _MOCK_CASES.clear()
