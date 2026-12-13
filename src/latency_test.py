"""Compare response latency for explicitly selected Gemini model names."""

import argparse
import statistics
import time
from collections.abc import Sequence
from typing import TypedDict

import httpx2
from google.genai import errors, types

from src.analyse import GeminiClient, _create_client, _wait_for_request_slot

CALLS_PER_MODEL = 5
SHORT_COMPLAINT_PROMPT = (
    "Classify this synthetic bank complaint briefly: "
    "I was charged twice for one card purchase."
)


class ModelMetrics(TypedDict):
    median_seconds: float | None
    slowest_call_seconds: float | None
    errors: int
    attempts: int


def _normalise_models(values: Sequence[str]) -> list[str]:
    model_names = [
        model.strip()
        for value in values
        for model in value.split(",")
        if model.strip()
    ]
    if not model_names:
        raise ValueError("Provide at least one model name with --models.")
    if len(set(model_names)) != len(model_names):
        raise ValueError("List each model name only once.")
    return model_names


def run_latency_test(
    models: Sequence[str],
    *,
    client: GeminiClient | None = None,
) -> dict[str, ModelMetrics]:
    """Make five spaced requests per model and return successful-call timings."""
    model_names = _normalise_models(models)
    active_client = client if client is not None else _create_client()
    results: dict[str, ModelMetrics] = {}

    for model_name in model_names:
        successful_latencies = []
        error_count = 0
        attempts = 0

        for _ in range(CALLS_PER_MODEL):
            _wait_for_request_slot()
            attempts += 1
            started_at = time.perf_counter()
            try:
                active_client.models.generate_content(
                    model=model_name,
                    contents=SHORT_COMPLAINT_PROMPT,
                    config=types.GenerateContentConfig(temperature=0),
                )
            except (errors.APIError, httpx2.HTTPError, TimeoutError):
                error_count += 1
            else:
                successful_latencies.append(time.perf_counter() - started_at)

        results[model_name] = {
            "median_seconds": (
                statistics.median(successful_latencies)
                if successful_latencies
                else None
            ),
            "slowest_call_seconds": (
                max(successful_latencies) if successful_latencies else None
            ),
            "errors": error_count,
            "attempts": attempts,
        }

    return results


def _print_results(results: dict[str, ModelMetrics]) -> None:
    print("Model | Median seconds | Slowest seconds | Errors | Attempts")
    for model_name, metrics in results.items():
        median = metrics["median_seconds"]
        slowest = metrics["slowest_call_seconds"]
        median_text = f"{median:.3f}" if median is not None else "n/a"
        slowest_text = f"{slowest:.3f}" if slowest is not None else "n/a"
        print(
            f"{model_name} | {median_text} | {slowest_text} | "
            f"{metrics['errors']} | {metrics['attempts']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure latency for selected Gemini models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        metavar="MODEL",
        help="Model names separated by spaces or commas.",
    )
    args = parser.parse_args()

    try:
        results = run_latency_test(args.models)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    _print_results(results)


if __name__ == "__main__":
    main()
