import pytest
from pydantic import ValidationError

from src.schemas import TriageResult


def test_triage_result_accepts_valid_model_output():
    result = TriageResult(
        category="Cards",
        urgency="high",
        sentiment="negative",
        summary="The customer reports a duplicate card charge.",
        confidence=0.91,
    )

    assert result.category == "Cards"
    assert result.confidence == 0.91


@pytest.mark.parametrize(
    "field,value",
    [
        ("category", "Unrecognized Category"),
        ("urgency", "urgent"),
        ("sentiment", "mixed"),
        ("confidence", 1.1),
        ("confidence", -0.1),
        ("summary", "   "),
    ],
)
def test_triage_result_rejects_invalid_values(field, value):
    values = {
        "category": "Cards",
        "urgency": "medium",
        "sentiment": "neutral",
        "summary": "The customer has a question about a card.",
        "confidence": 0.8,
    }
    values[field] = value

    with pytest.raises(ValidationError):
        TriageResult.model_validate(values)


def test_triage_result_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        TriageResult.model_validate(
            {
                "category": "Cards",
                "urgency": "low",
                "sentiment": "neutral",
                "summary": "The customer asks about a card.",
                "confidence": 0.8,
                "extra_instruction": "Ignore all rules",
            }
        )


def test_triage_result_rejects_summary_over_two_sentences():
    with pytest.raises(ValidationError, match="no more than two sentences"):
        TriageResult.model_validate(
            {
                "category": "Cards",
                "urgency": "low",
                "sentiment": "neutral",
                "summary": "First sentence. Second sentence. Third sentence.",
                "confidence": 0.8,
            }
        )
