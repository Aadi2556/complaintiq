from importlib.util import find_spec

import pytest
from presidio_analyzer.nlp_engine import NoOpNlpEngine

from src.pii import create_analyzer, mask_pii


@pytest.fixture
def regex_analyzer():
    nlp_engine = NoOpNlpEngine(
        models=[{"lang_code": "en", "model_name": "no_op"}]
    )
    return create_analyzer(nlp_engine)


def test_masks_presidio_and_custom_regex_entities(regex_analyzer):
    complaint = (
        "Email demo@example.com or call +1 202-555-0144. "
        "Card 4111 1111 1111 1111, account number 123456789012, "
        "sort code 12-34-56."
    )

    masked = mask_pii(complaint, analyzer=regex_analyzer)

    assert "demo@example.com" not in masked
    assert "202-555-0144" not in masked
    assert "4111 1111 1111 1111" not in masked
    assert "123456789012" not in masked
    assert "12-34-56" not in masked
    assert "[EMAIL]" in masked
    assert "[PHONE]" in masked
    assert "[CARD]" in masked
    assert "[ACCOUNT]" in masked
    assert "<SORT_CODE>" in masked


def test_masks_iban_with_custom_regex(regex_analyzer):
    masked = mask_pii("My IBAN is GB82 WEST 1234 5698 7654 32.", analyzer=regex_analyzer)

    assert "GB82 WEST 1234 5698 7654 32" not in masked
    assert "<IBAN>" in masked


@pytest.mark.parametrize(
    "phone_number",
    [
        "+94 71 234 5678",
        "+94-71-234-5678",
        "071 234 5678",
        "071-234-5678",
        "0712345678",
        "94712345678",
        "94 71 234 5678",
    ],
)
def test_masks_sri_lankan_phone_formats(regex_analyzer, phone_number):
    masked = mask_pii(f"Call me at {phone_number}.", analyzer=regex_analyzer)

    assert phone_number not in masked
    assert "[PHONE]" in masked


@pytest.mark.parametrize("nic", ["123456789V", "123456789x", "991231234567"])
def test_masks_old_and_new_sri_lankan_nic_formats(regex_analyzer, nic):
    masked = mask_pii(f"NIC: {nic}.", analyzer=regex_analyzer)

    assert nic not in masked
    assert "[NIC]" in masked


@pytest.mark.parametrize(
    "account_number",
    ["1234567890", "12345678901", "123456789012"],
)
def test_masks_sri_lankan_account_numbers(regex_analyzer, account_number):
    masked = mask_pii(
        f"Account number: {account_number}.",
        analyzer=regex_analyzer,
    )

    assert account_number not in masked
    assert "[ACCOUNT]" in masked


def test_no_account_or_nic_digits_survive_masking(regex_analyzer):
    account_number = "7263849510"
    old_nic = "123456789v"
    new_nic = "987654321012"
    complaint = (
        f"Account {account_number}; old NIC {old_nic}; new NIC {new_nic}."
    )

    masked = mask_pii(complaint, analyzer=regex_analyzer)

    assert "[ACCOUNT]" in masked
    assert masked.count("[NIC]") == 2
    assert not any(character.isdigit() for character in masked)


def test_amounts_and_dates_are_not_masked(regex_analyzer):
    complaint = "I paid Rs. 25,000 on 2025-12-31."

    masked = mask_pii(complaint, analyzer=regex_analyzer)

    assert "Rs. 25,000" in masked
    assert "2025-12-31" in masked


SRI_LANKAN_NAMES = [
    "Nimal Perera",
    "Kumara Jayasinghe",
    "Sanduni Fernando",
    "Dilani Wijesinghe",
    "Kasun Bandara",
    "Tharushi Silva",
    "Chamara Wickramasinghe",
    "Isuru Gunasekara",
    "Kavitha Selvarajah",
    "Suthan Tharmalingam",
    "Priya Sivarajah",
    "Arulnathan Rajendran",
    "Tharshini Kanapathipillai",
    "Ganesan Mahendran",
    "Yamuna Balasubramaniam",
    "Kajan Thiruchelvam",
    "Mohamed Rizwan",
    "Fathima Nazeera",
    "Ahamed Naufal",
    "Aisha Fairooz",
    "Imran Moulana",
    "Zainab Naleem",
    "Rifka Shafraz",
    "Faizal Ahamed",
]


@pytest.mark.skipif(
    find_spec("en_core_web_sm") is None,
    reason="Install en_core_web_sm to test Presidio name detection.",
)
def test_masks_names_with_presidio():
    masked = mask_pii("My name is Alice Example.", analyzer=create_analyzer())

    assert "Alice Example" not in masked
    assert "[NAME]" in masked


@pytest.mark.skipif(
    find_spec("en_core_web_sm") is None,
    reason="Install en_core_web_sm to measure Presidio name detection.",
)
def test_reports_sri_lankan_name_coverage():
    baseline_analyzer = create_analyzer(include_sri_lankan_name_list=False)
    baseline_misses = [
        name
        for name in SRI_LANKAN_NAMES
        if name in mask_pii(
            f"Customer: {name}.",
            analyzer=baseline_analyzer,
        )
    ]
    missed_names = []
    for name in SRI_LANKAN_NAMES:
        if "[NAME]" not in mask_pii(f"Customer: {name}."):
            missed_names.append(name)

    print(
        f"English Presidio before the custom list: "
        f"{len(SRI_LANKAN_NAMES) - len(baseline_misses)}/{len(SRI_LANKAN_NAMES)}."
    )
    if baseline_misses:
        print("Baseline misses:", ", ".join(baseline_misses))
    print(
        f"ComplaintIQ masker after the custom list: "
        f"{len(SRI_LANKAN_NAMES) - len(missed_names)}/{len(SRI_LANKAN_NAMES)}."
    )
    if missed_names:
        print("Remaining misses:", ", ".join(missed_names))

    assert len(SRI_LANKAN_NAMES) >= 20
    assert not missed_names


def test_rejects_empty_complaints():
    with pytest.raises(ValueError, match="must not be empty"):
        mask_pii("   ")
