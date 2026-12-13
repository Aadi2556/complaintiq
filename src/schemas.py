"""Validated data structures used by the complaint triage pipeline."""

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Category(StrEnum):
    CARDS = "Cards"
    LOANS = "Loans"
    FRAUD_SECURITY = "Fraud & Security"
    DIGITAL_BANKING = "Digital Banking"
    BRANCH_SERVICE = "Branch Service"
    ACCOUNTS_PAYMENTS = "Accounts & Payments"
    GENERAL_ENQUIRY = "General Enquiry"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class TriageResult(BaseModel):
    """The structured fields expected from the model after triage."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: Category
    urgency: Urgency
    sentiment: Sentiment
    summary: str = Field(min_length=1, max_length=500)
    confidence: float = Field(ge=0, le=1)

    @field_validator("summary")
    @classmethod
    def summary_has_at_most_two_sentences(cls, value: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", value)
        if len(sentences) > 2:
            raise ValueError("Summary must be no more than two sentences.")
        return value
