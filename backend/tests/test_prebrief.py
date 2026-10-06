"""Tests for POST /api/prebrief and the mock notification flow."""

import pytest

VALID_CASE = {
    "patient_id": "P1001",
    "patient_name": "Demo Patient",
    "age": 27,
    "blood_group": "O+",
    "injury_type": "laceration",
    "confidence": 0.89,
    "severity": "high",
    "condition": "conscious",
    "location": "Visakhapatnam",
    "eta_minutes": 18,
    "responder_id": "R12",
}


@pytest.fixture(autouse=True)
def clean_mock_store():
    from app.services import notification_service

    notification_service.clear_mock_cases()
    yield
    notification_service.clear_mock_cases()


# ------------------------------------------------------------ happy path -----


def test_prebrief_mock_mode(client):
    """With FIREBASE_ENABLED=false the case is accepted and stored (mock)."""
    resp = client.post("/api/prebrief", json=VALID_CASE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["message"] == "Hospital pre-briefing created"
    assert body["mock"] is True
    assert body["notification_sent"] is False
    assert body["case_id"]


def test_prebrief_case_appears_in_mock_store(client):
    resp = client.post("/api/prebrief", json=VALID_CASE)
    assert resp.status_code == 200
    cases = client.get("/api/mock-cases").json()["cases"]
    assert len(cases) == 1
    stored = cases[0]
    assert stored["patient_id"] == "P1001"
    assert stored["injury_type"] == "laceration"
    assert stored["severity"] == "high"       # responder-entered, echoed as-is
    assert stored["confidence"] == 0.89       # kept separate from severity
    assert stored["case_id"] == resp.json()["case_id"]


def test_notification_payload_content():
    """Title/body/data payload must match the agreed hospital alert format."""
    from app.schemas.prebrief import PreBriefRequest
    from app.services.notification_service import build_notification_payload

    case = PreBriefRequest(**VALID_CASE)
    notification, data = build_notification_payload(case)
    assert notification["title"] == "Incoming Patient"
    assert notification["body"] == "laceration | Severity: high | ETA: 18 min"
    assert data == {
        "patient_id": "P1001",
        "injury_type": "laceration",
        "severity": "high",
        "eta_minutes": "18",
    }


# ------------------------------------------------------------ validation -----


def test_prebrief_invalid_blood_group(client):
    bad = {**VALID_CASE, "blood_group": "XYZ"}
    resp = client.post("/api/prebrief", json=bad)
    assert resp.status_code == 422


def test_prebrief_invalid_severity_rejected(client):
    """severity must be one of low/medium/high — the model never invents it."""
    bad = {**VALID_CASE, "severity": "critical-from-model"}
    resp = client.post("/api/prebrief", json=bad)
    assert resp.status_code == 422


def test_prebrief_invalid_age(client):
    bad = {**VALID_CASE, "age": 400}
    resp = client.post("/api/prebrief", json=bad)
    assert resp.status_code == 422


def test_prebrief_missing_required_field(client):
    """injury_type and confidence come from the classifier — both stay required."""
    for field in ("injury_type", "confidence"):
        bad = {k: v for k, v in VALID_CASE.items() if k != field}
        resp = client.post("/api/prebrief", json=bad)
        assert resp.status_code == 422, f"missing {field} should be rejected"


def test_prebrief_confidence_out_of_range(client):
    bad = {**VALID_CASE, "confidence": 1.5}
    resp = client.post("/api/prebrief", json=bad)
    assert resp.status_code == 422


# ------------------------------------------------- classification-only case ---


def test_prebrief_classification_only_accepted(client):
    """Responder can dispatch with just the classifier output; the rest default to None."""
    resp = client.post(
        "/api/prebrief", json={"injury_type": "Cut", "confidence": 0.73}
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    stored = client.get("/api/mock-cases").json()["cases"][0]
    assert stored["injury_type"] == "Cut"
    assert stored["confidence"] == 0.73
    # Nothing is invented for the fields the responder never supplied.
    for field in (
        "patient_id",
        "patient_name",
        "age",
        "blood_group",
        "severity",
        "condition",
        "location",
        "eta_minutes",
        "responder_id",
    ):
        assert stored[field] is None, f"{field} must stay unset, not be inferred"


def test_classification_only_notification_payload():
    """Missing triage fields are omitted from the body, never rendered as 'None'."""
    from app.schemas.prebrief import PreBriefRequest
    from app.services.notification_service import build_notification_payload

    notification, data = build_notification_payload(
        PreBriefRequest(injury_type="Cut", confidence=0.73)
    )
    assert notification["body"] == "Cut"
    assert "None" not in notification["body"]
    assert data == {
        "patient_id": "",
        "injury_type": "Cut",
        "severity": "",
        "eta_minutes": "",
    }


def test_partial_case_notification_payload_keeps_present_fields():
    """A case with some triage data keeps exactly those segments in the body."""
    from app.schemas.prebrief import PreBriefRequest
    from app.services.notification_service import build_notification_payload

    notification, data = build_notification_payload(
        PreBriefRequest(injury_type="Burns", confidence=0.5, severity="high")
    )
    assert notification["body"] == "Burns | Severity: high"
    assert data["severity"] == "high"
    assert data["eta_minutes"] == ""
