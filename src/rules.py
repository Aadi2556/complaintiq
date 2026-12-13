"""Deterministic routing rules that run after model output validation."""

import re
import unicodedata
from collections.abc import Mapping
from typing import TypedDict

from src.schemas import Category, TriageResult, Urgency

CONFIDENCE_THRESHOLD = 0.75
MANUAL_QUEUE = "Manual Queue"

TEAM_BY_CATEGORY = {
    Category.CARDS: "Card Services",
    Category.LOANS: "Lending",
    Category.FRAUD_SECURITY: "Fraud & Security",
    Category.DIGITAL_BANKING: "Digital Banking",
    Category.BRANCH_SERVICE: "Branch Service",
    Category.ACCOUNTS_PAYMENTS: "Accounts & Payments",
    Category.GENERAL_ENQUIRY: "Customer Service",
}

_FRAUD_KEYWORDS = re.compile(
    r"\b(?:fraud|unauthorised|unauthorized|stolen|hacked|scam|phishing|"
    r"otp|not\s+me|did\s+not\s+make|didn't\s+make|"
    r"did\s+not\s+authorise|didn't\s+authorise|"
    r"did\s+not\s+authorize|didn't\s+authorize|"
    r"don't\s+recognise|do\s+not\s+recognise|"
    r"don't\s+recognize|do\s+not\s+recognize|"
    r"unrecognised\s+transaction|unrecognized\s+transaction|"
    r"unknown\s+transaction|without\s+my\s+permission|"
    r"without\s+my\s+knowledge|someone\s+used\s+my\s+card|"
    r"card\s+was\s+cloned|account\s+was\s+hacked|"
    r"shared\s+my\s+otp|clicked\s+a\s+link)\b",
    re.IGNORECASE,
)
_VULNERABILITY_KEYWORDS = re.compile(
    r"\b(?:bereavement|cannot\s+afford|hardship|elderly|distress)\b",
    re.IGNORECASE,
)


class RuleDecision(TypedDict):
    final_category: str | None
    final_urgency: str | None
    team: str
    needs_human_review: bool
    rule_triggered: list[str]


def _normalize_text(text: str) -> str:
    apostrophes = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "＇": "'"})
    normalized = unicodedata.normalize("NFKC", text).translate(apostrophes)
    return re.sub(r"\s+", " ", normalized).casefold().strip()


def _invalid_output_decision(
    fraud_detected: bool,
    vulnerability_detected: bool,
) -> RuleDecision:
    rule_triggered = []
    if fraud_detected:
        rule_triggered.append("fraud_keyword")
    if vulnerability_detected:
        rule_triggered.append("vulnerability_keyword")
    rule_triggered.append("invalid_output")

    final_category = Category.FRAUD_SECURITY if fraud_detected else None
    return {
        "final_category": final_category.value if final_category else None,
        "final_urgency": Urgency.CRITICAL.value if fraud_detected else None,
        "team": TEAM_BY_CATEGORY[final_category] if final_category else MANUAL_QUEUE,
        "needs_human_review": True,
        "rule_triggered": rule_triggered,
    }


def apply_rules(
    masked_text: str,
    llm_result: TriageResult | Mapping[str, object],
) -> RuleDecision:
    """Apply non-overridable safety rules to masked text and model output."""
    normalized_text = _normalize_text(masked_text)
    fraud_detected = bool(_FRAUD_KEYWORDS.search(normalized_text))
    vulnerability_detected = bool(
        _VULNERABILITY_KEYWORDS.search(normalized_text)
    )

    if isinstance(llm_result, Mapping):
        status = llm_result.get("status")
        if isinstance(status, str) and status.casefold() == "invalid":
            return _invalid_output_decision(
                fraud_detected,
                vulnerability_detected,
            )

    result = TriageResult.model_validate(llm_result)
    final_category = result.category
    final_urgency = result.urgency
    needs_human_review = False
    rule_triggered: list[str] = []

    if fraud_detected:
        final_category = Category.FRAUD_SECURITY
        final_urgency = Urgency.CRITICAL
        needs_human_review = True
        rule_triggered.append("fraud_keyword")

    if vulnerability_detected:
        needs_human_review = True
        rule_triggered.append("vulnerability_keyword")

    if result.confidence < CONFIDENCE_THRESHOLD:
        needs_human_review = True
        rule_triggered.append("low_confidence")

    return {
        "final_category": final_category.value,
        "final_urgency": final_urgency.value,
        "team": TEAM_BY_CATEGORY[final_category],
        "needs_human_review": needs_human_review,
        "rule_triggered": rule_triggered,
    }
