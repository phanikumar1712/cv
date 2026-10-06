"""Pydantic schemas for the hospital pre-briefing endpoint."""

from typing import Literal

from pydantic import BaseModel, Field

# Triage fields. The MODEL never sets these — when they are supplied at all they
# come from a human responder. Kept as closed sets so the hospital dashboard can
# render them consistently. Optional because the responder flow can dispatch a
# classification-only pre-brief; a missing value means "not provided" and is
# never back-filled or inferred from model confidence.
Severity = Literal["low", "medium", "high"]
Condition = Literal["conscious", "unconscious", "unknown"]


class PreBriefRequest(BaseModel):
    """
    Emergency case information pushed to the hospital.

    Only `injury_type` and `confidence` are required — they come from the
    classification step. Every other field is optional and defaults to None,
    which the dashboard renders as "Not provided".
    """

    # Optional patient details.
    patient_id: str | None = Field(default=None, min_length=1, max_length=32, examples=["P1001"])
    patient_name: str | None = Field(
        default=None, min_length=1, max_length=120, examples=["Demo Patient"]
    )
    age: int | None = Field(default=None, ge=0, le=120, examples=[27])
    blood_group: str | None = Field(
        default=None, pattern=r"^(A|B|AB|O)[+-]$", examples=["O+"]
    )

    # From the classification step (AI-assisted hint, not a diagnosis).
    injury_type: str = Field(..., min_length=1, max_length=80, examples=["laceration"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.89])

    # Responder-confirmed triage fields, when available.
    severity: Severity | None = Field(default=None, examples=["high"])
    condition: Condition | None = Field(default=None, examples=["conscious"])

    location: str | None = Field(default=None, min_length=1, max_length=200, examples=["Visakhapatnam"])
    eta_minutes: int | None = Field(default=None, ge=1, le=600, examples=[18])
    responder_id: str | None = Field(default=None, min_length=1, max_length=32, examples=["R12"])


class PreBriefResponse(BaseModel):
    """Acknowledgement returned after creating a pre-briefing."""

    status: str = "success"
    message: str = "Hospital pre-briefing created"
    notification_sent: bool = False
    mock: bool = False  # true when Firebase is disabled (local mock mode)
    message_id: str | None = None
    case_id: str | None = None