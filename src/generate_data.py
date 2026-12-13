"""Generate a reproducible, unlabelled synthetic complaint dataset."""

import csv
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic_complaints_unlabelled.csv"
DATASET_SIZE = 250

SCENARIOS = {
    "Cards": (
        "My replacement debit card has not arrived after two weeks.",
        "My debit card was declined at a shop even though I believe I have enough funds.",
        "I was charged twice for one card purchase.",
        "The contactless feature on my debit card has stopped working.",
        "I cannot activate the new card using the instructions provided.",
        "A cash machine kept my debit card during a withdrawal.",
    ),
    "Loans": (
        "My loan repayment was taken before the agreed date.",
        "I do not understand the interest shown on my loan statement.",
        "I have not received an update about my loan application.",
        "The balance on my loan account does not match my records.",
        "I would like to change the date of my monthly loan repayment.",
        "I am having difficulty keeping up with my loan repayments.",
    ),
    "Fraud & Security": (
        "I noticed a card payment that I did not make.",
        "There is a transfer on my account that I do not recognise.",
        "Someone called pretending to be from the bank and asked for my details.",
        "I clicked a suspicious message link and entered my banking password.",
        "My card is missing and I am worried it may have been used.",
        "I received a security code for a transaction I did not start.",
    ),
    "Digital Banking": (
        "The mobile banking app closes whenever I try to view transactions.",
        "I cannot sign in to online banking after resetting my password.",
        "The balance displayed in the banking app does not refresh.",
        "I cannot download a statement from the online banking website.",
        "The app gives an error when I try to update my contact preferences.",
        "I am unable to add a payee using online banking.",
    ),
    "Branch Service": (
        "I waited a long time at the branch but could not speak to an adviser.",
        "The branch appointment I booked was cancelled without notice.",
        "I was given different answers by two staff members at the branch.",
        "The queue at the branch moved very slowly during my visit.",
        "I could not find clear information about the branch opening hours.",
        "The service I received during my branch visit was not helpful.",
    ),
    "Accounts & Payments": (
        "My scheduled bill payment has not reached the company I paid.",
        "A transfer I made is still pending in my account.",
        "I do not understand a fee shown on my monthly account statement.",
        "A direct debit was taken from my account twice this month.",
        "My salary payment has not appeared in my account as expected.",
        "I need help understanding a transaction on my account statement.",
    ),
    "General Enquiry": (
        "I would like to know when telephone support is available.",
        "Please explain what documents are needed to open an account.",
        "I would like to know how to update my communication preferences.",
        "Could you explain the different account options available?",
        "I need information about how to request a bank reference letter.",
        "Where can I find information about the bank's customer services?",
    ),
}

FOLLOW_UPS = {
    "Cards": (
        "I have already checked the information available to me.",
        "Please review this and explain what I should do next.",
        "I would appreciate a clear update from the card team.",
        "This has made it difficult to complete my usual banking.",
        "I tried again later, but the issue has not changed.",
        "Could someone look into this and get back to me?",
    ),
    "Loans": (
        "I would appreciate a clear explanation of the next steps.",
        "Please review the details and let me know what options I have.",
        "I have tried to find the answer in my account information.",
        "Could someone check this and provide an update?",
        "I need help understanding how this affects my repayments.",
        "Please let me know how this can be resolved.",
    ),
    "Fraud & Security": (
        "Please secure the account and tell me what action to take.",
        "I would like this checked as soon as possible.",
        "I am concerned about the safety of my account.",
        "Please let me know whether any further steps are needed.",
        "I have not been able to confirm whether the activity is genuine.",
        "Could someone review this urgently and contact me?",
    ),
    "Digital Banking": (
        "I have restarted the app, but the problem is still happening.",
        "Please check whether there is an issue with the digital service.",
        "I would appreciate help getting this feature to work.",
        "I have tried again later and received the same result.",
        "Could someone explain how I can complete this online?",
        "Please let me know if there is another way to do this.",
    ),
    "Branch Service": (
        "I would appreciate help arranging a better time to visit.",
        "Please review what happened during my visit.",
        "I was hoping to get a clear answer while I was there.",
        "Could someone explain how this service is meant to work?",
        "I would like an update before making another trip.",
        "Please let me know how the branch can assist me.",
    ),
    "Accounts & Payments": (
        "Please check the account and explain what happened.",
        "I would appreciate an update on the status of this payment.",
        "Could someone review the transaction details?",
        "I have checked my records but still need an explanation.",
        "Please let me know when this should be resolved.",
        "I would like to understand what action I need to take.",
    ),
    "General Enquiry": (
        "I would appreciate a simple explanation.",
        "Please point me to the right information.",
        "Could someone let me know where to find the details?",
        "I have looked online but could not find a clear answer.",
        "Please let me know what I should do next.",
        "Thank you for helping me understand this.",
    ),
}

CASE_COUNTS = {
    "Cards": 36,
    "Loans": 36,
    "Fraud & Security": 36,
    "Digital Banking": 36,
    "Branch Service": 36,
    "Accounts & Payments": 35,
    "General Enquiry": 35,
}


def build_complaints() -> list[dict[str, str]]:
    """Build 250 varied complaints without category labels or real PII."""
    grouped_complaints: dict[str, list[str]] = {}
    for category, scenarios in SCENARIOS.items():
        follow_ups = FOLLOW_UPS[category]
        grouped_complaints[category] = [
            f"{scenario} {follow_up}"
            for scenario, follow_up in list(product(scenarios, follow_ups))[
                : CASE_COUNTS[category]
            ]
        ]

    complaints = []
    for index in range(max(CASE_COUNTS.values())):
        for category in SCENARIOS:
            category_complaints = grouped_complaints[category]
            if index < len(category_complaints):
                complaints.append(
                    {
                        "complaint_id": f"syn-{len(complaints) + 1:03d}",
                        "complaint_text": category_complaints[index],
                    }
                )

    if len(complaints) != DATASET_SIZE:
        raise RuntimeError(
            f"Expected {DATASET_SIZE} complaints, generated {len(complaints)}."
        )
    return complaints


def generate_complaints(
    output_path: Path = OUTPUT_PATH,
) -> Path:
    """Write the dataset without overwriting an existing file."""
    complaints = build_complaints()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["complaint_id", "complaint_text"],
        )
        writer.writeheader()
        writer.writerows(complaints)

    return output_path


def main() -> None:
    try:
        output_path = generate_complaints()
    except FileExistsError:
        raise SystemExit(
            f"Refusing to overwrite {OUTPUT_PATH}. "
            "Move or rename the existing file before regenerating."
        ) from None

    print(f"Generated {DATASET_SIZE} unlabelled synthetic complaints at {output_path}.")


if __name__ == "__main__":
    main()
