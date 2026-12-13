"""Mask personal and account data before complaint text reaches a model."""

import re
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngine, SpacyNlpEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

_ACCOUNT_NUMBER = re.compile(
    r"(\b(?:account|acct)(?:\s+(?:number|no\.?))?\s*(?:is|:|#)?\s*)"
    r"(\d{10,12})\b",
    re.IGNORECASE,
)
_SORT_CODE = re.compile(
    r"(\bsort\s+code\s*(?:is|:|#)?\s*)(\d{2}[- ]\d{2}[- ]\d{2})\b",
    re.IGNORECASE,
)
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b", re.IGNORECASE)
_PHONE_NUMBER = (
    r"(?<!\d)(?:\+?94[\s-]?|0)7\d(?:[\s-]?\d){7}(?!\d)"
)
_OLD_NIC = r"(?<![A-Z0-9])\d{9}[VX](?![A-Z0-9])"
_NEW_NIC = r"(?<!\d)\d{12}(?!\d)"
_ACCOUNT_NUMBER_PATTERN = r"(?<!\d)\d{10,12}(?!\d)"
_SRI_LANKAN_NAME_DENY_LIST = (
    "Isuru Gunasekara",
    "Priya Sivarajah",
    "Arulnathan Rajendran",
    "Ahamed Naufal",
)

_RECOGNIZED_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "LK_PHONE",
    "LK_NIC",
    "LK_ACCOUNT",
    "US_BANK_NUMBER",
]
_REPLACEMENT_OPERATORS = {
    "PERSON": OperatorConfig("replace", {"new_value": "[NAME]"}),
    "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "[EMAIL]"}),
    "PHONE_NUMBER": OperatorConfig("replace", {"new_value": "[PHONE]"}),
    "LK_PHONE": OperatorConfig("replace", {"new_value": "[PHONE]"}),
    "LK_NIC": OperatorConfig("replace", {"new_value": "[NIC]"}),
    "LK_ACCOUNT": OperatorConfig("replace", {"new_value": "[ACCOUNT]"}),
    "US_BANK_NUMBER": OperatorConfig("replace", {"new_value": "[ACCOUNT]"}),
    "CREDIT_CARD": OperatorConfig("replace", {"new_value": "[CARD]"}),
}


def create_analyzer(
    nlp_engine: NlpEngine | None = None,
    *,
    include_sri_lankan_name_list: bool = True,
) -> AnalyzerEngine:
    """Create Presidio with English name detection and built-in recognizers."""
    if nlp_engine is None:
        nlp_engine = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": "en_core_web_sm"}]
        )

    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    analyzer.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="LK_PHONE",
            name="Sri Lankan phone number",
            patterns=[
                Pattern(
                    name="Sri Lankan mobile format",
                    regex=_PHONE_NUMBER,
                    score=1.0,
                )
            ],
        )
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="LK_NIC",
            name="Sri Lankan NIC",
            patterns=[
                Pattern(name="Old Sri Lankan NIC", regex=_OLD_NIC, score=1.0),
                Pattern(name="New Sri Lankan NIC", regex=_NEW_NIC, score=1.0),
            ],
        )
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="LK_ACCOUNT",
            name="Sri Lankan bank account number",
            patterns=[
                Pattern(
                    name="Sri Lankan account number",
                    regex=_ACCOUNT_NUMBER_PATTERN,
                    score=0.5,
                )
            ],
        )
    )
    if include_sri_lankan_name_list:
        analyzer.registry.add_recognizer(
            PatternRecognizer(
                supported_entity="PERSON",
                name="Sri Lankan name list",
                deny_list=list(_SRI_LANKAN_NAME_DENY_LIST),
            )
        )
    return analyzer


@lru_cache(maxsize=1)
def _default_analyzer() -> AnalyzerEngine:
    return create_analyzer()


def _mask_custom_patterns(text: str) -> str:
    text = _ACCOUNT_NUMBER.sub(r"\1[ACCOUNT]", text)
    text = _SORT_CODE.sub(r"\1<SORT_CODE>", text)
    return _IBAN.sub("<IBAN>", text)


def mask_pii(
    text: str,
    analyzer: AnalyzerEngine | None = None,
    anonymizer: AnonymizerEngine | None = None,
) -> str:
    """Return complaint text with recognized PII replaced by entity labels."""
    if not text.strip():
        raise ValueError("Complaint text must not be empty.")

    text = _mask_custom_patterns(text)
    active_analyzer = analyzer if analyzer is not None else _default_analyzer()
    active_anonymizer = anonymizer if anonymizer is not None else AnonymizerEngine()
    findings = active_analyzer.analyze(
        text=text,
        language="en",
        entities=_RECOGNIZED_ENTITIES,
    )

    return active_anonymizer.anonymize(
        text=text,
        analyzer_results=findings,
        operators=_REPLACEMENT_OPERATORS,
    ).text
