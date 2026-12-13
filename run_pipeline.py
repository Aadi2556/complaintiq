"""Run the complaint triage pipeline against a selected synthetic data split."""

import argparse
import csv
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import httpx2
from google.genai import errors

from src.analyse import AnalysisTrace, analyse
from src.audit import DATABASE_PATH, log_case
from src.pii import mask_pii
from src.rules import apply_rules
from src.schemas import TriageResult

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    "dev": PROJECT_ROOT / "data" / "complaints.csv",
    "test": PROJECT_ROOT / "data" / "labelled_sample.csv",
}
REQUIRED_COLUMNS = {"complaint_id", "complaint_text"}


class PipelineSummary(TypedDict):
    auto_routed: int
    human_review: int
    invalid: int
    average_seconds_per_case: float


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _load_complaints(split: str, limit: int | None) -> list[dict[str, str]]:
    data_path = DATA_FILES[split]
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Missing {split} data file: {data_path}. "
            "Use synthetic complaints with complaint_id and complaint_text columns."
        )

    with data_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{data_path.name} is missing required columns: {missing}.")
        rows = list(reader)

    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No complaints found in {data_path}.")
    return rows


def _analysis_data(
    result: TriageResult | Mapping[str, object],
) -> dict[str, object]:
    if isinstance(result, TriageResult):
        return result.model_dump(mode="json")
    return dict(result)


def _api_failure_code(error: Exception) -> str:
    if isinstance(error, errors.APIError):
        return str(error.code or "api_error")
    if isinstance(error, (httpx2.TimeoutException, TimeoutError)):
        return "timeout"
    return "network_error"


def run_pipeline(
    split: str,
    *,
    limit: int | None = None,
    confirm_final: bool = False,
) -> PipelineSummary:
    """Run each complaint through masking, analysis, rules, and timing."""
    if split not in DATA_FILES:
        raise ValueError("split must be either 'dev' or 'test'.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer.")
    if split == "test":
        if not confirm_final:
            raise ValueError(
                "The test split requires the explicit --confirm-final flag."
            )
        print(
            "WARNING: The test set is meant to be run once. "
            "Do not use these results to tune the pipeline."
        )

    complaints = _load_complaints(split, limit)
    auto_routed = 0
    human_review = 0
    invalid = 0
    total_seconds = 0.0

    for complaint in complaints:
        complaint_id = complaint["complaint_id"]
        original_text = complaint["complaint_text"]
        started_at = time.perf_counter()
        masked_text = mask_pii(original_text)
        trace = AnalysisTrace()
        try:
            analysis = analyse(masked_text, trace=trace)
        except (errors.APIError, httpx2.HTTPError, TimeoutError) as error:
            error_code = _api_failure_code(error)
            trace.attempts = max(trace.attempts, 1)
            print(
                f"API request failed for {complaint_id} ({error_code}); "
                "sending for review.",
                file=sys.stderr,
            )
            analysis = {"status": "invalid", "error": error_code}

        decision = apply_rules(masked_text, analysis)
        elapsed_seconds = time.perf_counter() - started_at
        total_seconds += elapsed_seconds
        analysis_data = _analysis_data(analysis)
        is_invalid = analysis_data.get("status") == "invalid"

        if is_invalid:
            invalid += 1
        if decision["needs_human_review"]:
            human_review += 1
        elif not is_invalid:
            auto_routed += 1

        log_case(
            case_id=complaint_id,
            original_text=original_text,
            masked_text=masked_text,
            model_name=trace.model_name,
            prompt_version=trace.prompt_version,
            raw_llm_output=trace.raw_llm_output,
            final_category=decision["final_category"],
            final_urgency=decision["final_urgency"],
            team=decision["team"],
            rules_triggered=decision["rule_triggered"],
            needs_human_review=decision["needs_human_review"],
            attempts=trace.attempts,
            latency_seconds=trace.latency_seconds,
            database_path=DATABASE_PATH,
        )

        print(
            json.dumps(
                {
                    "complaint_id": complaint_id,
                    "analysis": analysis_data,
                    "decision": decision,
                    "seconds": round(elapsed_seconds, 3),
                },
                ensure_ascii=False,
            )
        )

    summary: PipelineSummary = {
        "auto_routed": auto_routed,
        "human_review": human_review,
        "invalid": invalid,
        "average_seconds_per_case": total_seconds / len(complaints),
    }
    print(
        "Summary: "
        f"auto-routed={summary['auto_routed']}, "
        f"human-review={summary['human_review']}, "
        f"invalid={summary['invalid']}, "
        "average-seconds-per-case="
        f"{summary['average_seconds_per_case']:.3f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the synthetic complaint triage pipeline."
    )
    parser.add_argument(
        "--split",
        choices=tuple(DATA_FILES),
        default="dev",
        help="Data split to run (default: dev).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        metavar="N",
        help="Process at most N complaints.",
    )
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Confirm a one-time run of the locked test split.",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            args.split,
            limit=args.limit,
            confirm_final=args.confirm_final,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
