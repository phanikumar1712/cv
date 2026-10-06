"""Pydantic schemas for the injury classification endpoint."""

from pydantic import BaseModel, Field


class ClassPrediction(BaseModel):
    """One ranked entry of the classifier's top-K output."""

    injury_type: str = Field(..., examples=["laceration"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.89])


class ClassificationResult(BaseModel):
    """
    Model output for one uploaded image.

    `top_predictions` is the ranked list (top-1 first) so the UI can show the
    runner-up classes instead of presenting a single label as certain. Only the
    first entry duplicates the top-level `injury_type` / `confidence`.

    IMPORTANT (medical-safety language): this is an image-classification result,
    NOT a medical diagnosis. `confidence` is the softmax confidence of the
    classifier — it is NOT medical severity. Severity is entered/confirmed by a
    human responder in the pre-briefing step.
    """

    injury_type: str = Field(..., examples=["laceration"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.89])
    top_predictions: list[ClassPrediction] = Field(
        default_factory=list,
        description="Ranked classifier output, most likely first.",
        examples=[[{"injury_type": "laceration", "confidence": 0.89}]],
    )