import sys

import httpx2
import pytest
from google.genai import errors, types

import src.latency_test as latency_module


class FakeResponse:
    text = "A synthetic model response."


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse()


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def test_sends_same_prompt_five_times_per_model_and_prints_metrics(
    monkeypatch,
    capsys,
):
    waits = []
    monkeypatch.setattr(latency_module, "_wait_for_request_slot", lambda: waits.append(True))
    client = FakeClient([FakeResponse()] * 10)

    results = latency_module.run_latency_test(
        ["model-a", "model-b"],
        client=client,
    )
    latency_module._print_results(results)

    assert len(client.models.calls) == 10
    assert len(waits) == 10
    assert [call[0] for call in client.models.calls] == [
        "model-a",
    ] * 5 + ["model-b"] * 5
    assert len({call[1] for call in client.models.calls}) == 1
    assert all(call[2].temperature == 0 for call in client.models.calls)
    for metrics in results.values():
        assert metrics["attempts"] == 5
        assert metrics["errors"] == 0
        assert metrics["median_seconds"] is not None
        assert metrics["slowest_call_seconds"] is not None
    output = capsys.readouterr().out
    assert "Model | Median seconds | Slowest seconds | Errors | Attempts" in output
    assert "model-a" in output
    assert "model-b" in output


def test_counts_request_errors_and_keeps_running(monkeypatch):
    monkeypatch.setattr(latency_module, "_wait_for_request_slot", lambda: None)
    responses = [
        errors.ServerError(
            503,
            {"message": "Unavailable.", "status": "UNAVAILABLE"},
        ),
        httpx2.ReadTimeout("Request timed out."),
        FakeResponse(),
        FakeResponse(),
        FakeResponse(),
    ]
    client = FakeClient(responses)

    results = latency_module.run_latency_test(["model-a"], client=client)

    metrics = results["model-a"]
    assert metrics["attempts"] == 5
    assert metrics["errors"] == 2
    assert metrics["median_seconds"] is not None
    assert metrics["slowest_call_seconds"] is not None


def test_reports_no_latency_when_every_call_fails(monkeypatch, capsys):
    monkeypatch.setattr(latency_module, "_wait_for_request_slot", lambda: None)
    failure = errors.ServerError(
        503,
        {"message": "Unavailable.", "status": "UNAVAILABLE"},
    )
    client = FakeClient([failure] * 5)

    results = latency_module.run_latency_test(["model-a"], client=client)
    latency_module._print_results(results)

    assert results["model-a"] == {
        "median_seconds": None,
        "slowest_call_seconds": None,
        "errors": 5,
        "attempts": 5,
    }
    assert "model-a | n/a | n/a | 5 | 5" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("model_values", "expected"),
    [
        (["model-a", "model-b"], ["model-a", "model-b"]),
        (["model-a,model-b"], ["model-a", "model-b"]),
    ],
)
def test_normalises_model_lists(model_values, expected):
    assert latency_module._normalise_models(model_values) == expected


def test_rejects_empty_or_repeated_model_names():
    with pytest.raises(ValueError, match="at least one model"):
        latency_module._normalise_models([" , "])
    with pytest.raises(ValueError, match="only once"):
        latency_module._normalise_models(["model-a", "model-a"])


def test_cli_accepts_models_option(monkeypatch):
    received = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["latency_test", "--models", "model-a", "model-b"],
    )
    monkeypatch.setattr(
        latency_module,
        "run_latency_test",
        lambda models: received.append(models) or {},
    )

    latency_module.main()

    assert received == [["model-a", "model-b"]]
