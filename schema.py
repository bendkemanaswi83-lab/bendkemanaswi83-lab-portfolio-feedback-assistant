"""Output contract (Pydantic).

Two models:
- ModelOutput: what we ask the language model to return.
- FeedbackResult: what our pipeline returns to the caller. It always has a
  `status`, so failures are explicit and never silent.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "incomplete", "invalid", "rejected"]
Confidence = Literal["low", "medium", "high"]


class CriterionScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    criterion: str = Field(min_length=1)
    score: int = Field(ge=1, le=5)
    evidence: str = Field(min_length=1, description="Verbatim quote from the input, or 'not enough information'")
    reason: str = Field(min_length=1)


class ModelOutput(BaseModel):
    """The JSON the language model must return."""

    model_config = ConfigDict(extra="ignore")

    scores: List[CriterionScore]
    overall_summary: str = Field(min_length=1)
    confidence: Confidence
    uncertainty_notes: List[str] = Field(default_factory=list)


class RunMeta(BaseModel):
    prompt_version: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    rubric_version: Optional[str] = None


class FeedbackResult(BaseModel):
    """The final contract returned by the pipeline."""

    status: Status
    scores: List[CriterionScore] = Field(default_factory=list)
    overall_summary: str = ""
    confidence: Confidence = "low"
    uncertainty_notes: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    meta: RunMeta = Field(default_factory=RunMeta)
