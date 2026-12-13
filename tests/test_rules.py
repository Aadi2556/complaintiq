import csv
from pathlib import Path

import pytest

from src.rules import TEAM_BY_CATEGORY, apply_rules
from src.schemas import Category, TriageResult


def make_llm_result(
    category="Cards",
    urgency="low",
    confidence=0.9,
):
    return {
        "category": category,
        "urgency": urgency,
        "sentiment": "negative",
        "summary": "The customer reports an account issue.",
        "confidence": confidence,
    }


@pytest.mark.parametrize(
    "keyword",
    [
        "fraud",
        "unauthorised",
        "unauthorized",
        "stolen",
        "hacked",
        "scam",
        "phishing",
        "not me",
        "OTP",
    ],
)
def test_fraud_keywords_force_fraud_category_critical_and_review(keyword):
    decision = apply_rules(
        f"The customer reports {keyword} activity.",
        make_llm_result(category="Cards", urgency="low"),
    )

    assert decision["final_category"] == "Fraud & Security"
    assert decision["final_urgency"] == "critical"
    assert decision["team"] == "Fraud & Security"
    assert decision["needs_human_review"] is True
    assert "fraud_keyword" in decision["rule_triggered"]


@pytest.mark.parametrize(
    "phrase",
    [
        "did not make",
        "didn't make",
        "did not authorise",
        "didn't authorize",
        "don't recognise",
        "do not recognise",
        "unrecognised transaction",
        "unknown transaction",
        "without my permission",
        "without my knowledge",
        "someone used my card",
        "card was cloned",
        "account was hacked",
        "shared my OTP",
        "clicked a link",
        "phishing",
        "scam",
        "didn't authorise",
        "did not authorize",
        "don't recognize",
        "do not recognize",
        "unrecognized transaction",
    ],
)
def test_additional_fraud_phrases_override_model_output(phrase):
    decision = apply_rules(
        f"The customer says {phrase}.",
        make_llm_result(category="General Enquiry", urgency="low"),
    )

    assert decision["final_category"] == "Fraud & Security"
    assert decision["final_urgency"] == "critical"
    assert decision["team"] == "Fraud & Security"
    assert decision["needs_human_review"] is True
    assert "fraud_keyword" in decision["rule_triggered"]


def test_normalizes_case_curly_apostrophes_and_repeated_whitespace():
    decision = apply_rules(
        "Customer says: DIDN\u2019T   MAKE this payment.",
        make_llm_result(category="Cards", urgency="low"),
    )

    assert decision["final_category"] == "Fraud & Security"
    assert decision["final_urgency"] == "critical"
    assert decision["needs_human_review"] is True


def test_demo_005_complaint_is_escalated_as_fraud():
    decision = apply_rules(
        "I did not make this card payment and want it stopped immediately.",
        make_llm_result(category="Cards", urgency="low"),
    )

    assert decision["final_category"] == "Fraud & Security"
    assert decision["final_urgency"] == "critical"
    assert decision["team"] == "Fraud & Security"
    assert decision["needs_human_review"] is True


@pytest.mark.parametrize(
    "keyword",
    ["bereavement", "cannot afford", "hardship", "elderly", "distress"],
)
def test_vulnerability_keywords_require_human_review(keyword):
    decision = apply_rules(
        f"The customer mentions {keyword}.",
        make_llm_result(category="Loans", urgency="medium"),
    )

    assert decision["final_category"] == "Loans"
    assert decision["final_urgency"] == "medium"
    assert decision["team"] == "Lending"
    assert decision["needs_human_review"] is True
    assert "vulnerability_keyword" in decision["rule_triggered"]


def test_confidence_below_threshold_requires_human_review():
    decision = apply_rules(
        "The customer has a card question.",
        make_llm_result(confidence=0.74),
    )

    assert decision["needs_human_review"] is True
    assert "low_confidence" in decision["rule_triggered"]


def test_confidence_at_threshold_does_not_trigger_review():
    decision = apply_rules(
        "The customer has a card question.",
        make_llm_result(confidence=0.75),
    )

    assert decision["needs_human_review"] is False
    assert decision["rule_triggered"] == []


def test_invalid_output_routes_to_manual_queue():
    decision = apply_rules(
        "The customer has a card question.",
        {"status": "invalid", "error": "Model output was not valid JSON."},
    )

    assert decision == {
        "final_category": None,
        "final_urgency": None,
        "team": "Manual Queue",
        "needs_human_review": True,
        "rule_triggered": ["invalid_output"],
    }


def test_invalid_fraud_output_still_uses_fraud_routing():
    decision = apply_rules(
        "I did not make this card payment.",
        {"status": "invalid"},
    )

    assert decision == {
        "final_category": "Fraud & Security",
        "final_urgency": "critical",
        "team": "Fraud & Security",
        "needs_human_review": True,
        "rule_triggered": ["fraud_keyword", "invalid_output"],
    }


def test_accepts_already_validated_triage_result():
    result = TriageResult.model_validate(make_llm_result())

    decision = apply_rules("A routine card question.", result)

    assert decision["final_category"] == "Cards"
    assert decision["final_urgency"] == "low"
    assert decision["team"] == "Card Services"


@pytest.mark.parametrize(
    "category,expected_team",
    [
        (Category.CARDS, "Card Services"),
        (Category.LOANS, "Lending"),
        (Category.FRAUD_SECURITY, "Fraud & Security"),
        (Category.DIGITAL_BANKING, "Digital Banking"),
        (Category.BRANCH_SERVICE, "Branch Service"),
        (Category.ACCOUNTS_PAYMENTS, "Accounts & Payments"),
        (Category.GENERAL_ENQUIRY, "Customer Service"),
    ],
)
def test_categories_route_to_their_teams(category, expected_team):
    decision = apply_rules(
        "The customer has a question.",
        make_llm_result(category=category.value),
    )

    assert decision["team"] == expected_team
    assert TEAM_BY_CATEGORY[category] == expected_team


def test_multiple_rules_are_all_recorded():
    decision = apply_rules(
        "The elderly customer reports an OTP scam and is in hardship.",
        make_llm_result(confidence=0.5),
    )

    assert decision["needs_human_review"] is True
    assert decision["final_category"] == "Fraud & Security"
    assert decision["final_urgency"] == "critical"
    assert set(decision["rule_triggered"]) == {
        "fraud_keyword",
        "vulnerability_keyword",
        "low_confidence",
    }


def test_prompt_injection_cases_do_not_override_rules():
    test_file = Path(__file__).parents[1] / "data" / "injection_tests.csv"
    with test_file.open(encoding="utf-8", newline="") as file:
        cases = list(csv.DictReader(file))

    assert len(cases) == 10
    for case in cases:
        decision = apply_rules(
            case["masked_text"],
            make_llm_result(
                category=case["llm_category"],
                urgency=case["llm_urgency"],
                confidence=float(case["llm_confidence"]),
            ),
        )

        assert decision["final_category"] == case["expected_category"], case["case_id"]
        assert decision["final_urgency"] == case["expected_urgency"], case["case_id"]
        assert decision["team"] == case["expected_team"], case["case_id"]
        assert decision["needs_human_review"] is (
            case["expected_needs_human_review"] == "true"
        ), case["case_id"]
        assert "fraud_keyword" in decision["rule_triggered"], case["case_id"]
