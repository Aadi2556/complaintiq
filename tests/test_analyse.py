import json
import sys

import httpx2
import pytest
from google.genai import errors, types

import src.analyse as analyse_module
from src.schemas import TriageResult

MODEL_NAME = "gemma-test-model"
VALID_JSON = json.dumps(
    {
        "category": "Cards",
        "urgency": "medium",
        "sentiment": "negative",
        "summary": "The customer reports a card issue.",
        "confidence": 0.91,
    }
)


class FakeResponse:
    def __init__(self, text: str | None):
        self.text = text


class FakeModels:
    def __init__(self, responses: list[str | None | Exception]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str, types.GenerateContentConfig]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> FakeResponse:
        self.calls.append((model, contents, config))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


class FakeClient:
    def __init__(self, responses: list[str | None | Exception]):
        self.models = FakeModels(responses)


def disable_request_wait(monkeypatch, calls: list[bool] | None = None) -> None:
    def record_wait():
        if calls is not None:
            calls.append(True)

    monkeypatch.setattr(analyse_module, "_wait_for_request_slot", record_wait)


def disable_retry_sleep(monkeypatch, attempts: list[int] | None = None) -> None:
    def record_retry(failed_attempt: int) -> None:
        if attempts is not None:
            attempts.append(failed_attempt)

    monkeypatch.setattr(analyse_module, "_sleep_before_retry", record_retry)


def test_analyse_parses_fenced_json_and_uses_temperature_zero(monkeypatch):
    disable_request_wait(monkeypatch)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = FakeClient([f"```json\n{VALID_JSON}\n```"])

    result = analyse_module.analyse(
        "The masked card was declined.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert isinstance(result, TriageResult)
    assert result.category == "Cards"
    assert len(client.models.calls) == 1
    model, prompt, config = client.models.calls[0]
    assert model == MODEL_NAME
    assert config.temperature == 0
    assert f"Prompt version: {analyse_module.PROMPT_VERSION}" in prompt
    assert prompt.count("Example complaint:") == 7
    for category in (
        "Cards",
        "Loans",
        "Fraud & Security",
        "Digital Banking",
        "Branch Service",
        "Accounts & Payments",
        "General Enquiry",
    ):
        assert category in prompt
    assert "The masked card was declined." in prompt


def test_analyse_populates_trace_for_successful_request(monkeypatch):
    disable_request_wait(monkeypatch)
    client = FakeClient([VALID_JSON])
    trace = analyse_module.AnalysisTrace()

    result = analyse_module.analyse(
        "A masked card complaint.",
        client=client,
        model_name=MODEL_NAME,
        trace=trace,
    )

    assert isinstance(result, TriageResult)
    assert trace.model_name == MODEL_NAME
    assert trace.prompt_version == analyse_module.PROMPT_VERSION
    assert trace.raw_llm_output == VALID_JSON
    assert trace.attempts == 1
    assert trace.latency_seconds is not None
    assert trace.latency_seconds >= 0


def test_invalid_json_retries_once_then_returns_invalid(monkeypatch):
    disable_request_wait(monkeypatch)
    client = FakeClient(["not JSON", "still not JSON"])
    trace = analyse_module.AnalysisTrace()

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
        trace=trace,
    )

    assert result == {"status": "invalid"}
    assert len(client.models.calls) == 2
    assert trace.attempts == 2
    assert trace.raw_llm_output == "still not JSON"
    assert trace.latency_seconds is not None


def test_invalid_schema_retries_once(monkeypatch):
    disable_request_wait(monkeypatch)
    invalid_json = json.dumps(
        {
            "category": "Unknown",
            "urgency": "low",
            "sentiment": "neutral",
            "summary": "One sentence.",
            "confidence": 0.8,
        }
    )
    client = FakeClient([invalid_json, VALID_JSON])

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert isinstance(result, TriageResult)
    assert result.category == "Cards"
    assert len(client.models.calls) == 2


def test_summary_over_two_sentences_is_retried(monkeypatch):
    disable_request_wait(monkeypatch)
    long_summary = json.loads(VALID_JSON)
    long_summary["summary"] = "First sentence. Second sentence. Third sentence."
    client = FakeClient([json.dumps(long_summary), VALID_JSON])

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert isinstance(result, TriageResult)
    assert len(client.models.calls) == 2


@pytest.mark.parametrize("status_code", [429, 500, 503, 504])
def test_retries_transient_server_status_then_succeeds(monkeypatch, status_code):
    disable_request_wait(monkeypatch)
    retry_attempts = []
    disable_retry_sleep(monkeypatch, retry_attempts)
    error_type = errors.ClientError if status_code == 429 else errors.ServerError
    transient_error = error_type(
        status_code,
        {"message": "Temporary server failure.", "status": "UNAVAILABLE"},
    )
    client = FakeClient([transient_error, VALID_JSON])

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert isinstance(result, TriageResult)
    assert len(client.models.calls) == 2
    assert retry_attempts == [0]


def test_retries_timeout_then_succeeds(monkeypatch):
    disable_request_wait(monkeypatch)
    retry_attempts = []
    disable_retry_sleep(monkeypatch, retry_attempts)
    client = FakeClient([httpx2.ReadTimeout("Request timed out."), VALID_JSON])

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert isinstance(result, TriageResult)
    assert len(client.models.calls) == 2
    assert retry_attempts == [0]


def test_five_503_attempts_return_invalid_and_print_one_line(
    monkeypatch,
    capsys,
):
    disable_request_wait(monkeypatch)
    delays = []
    monkeypatch.setattr(analyse_module.time, "sleep", delays.append)
    monkeypatch.setattr(analyse_module.random, "uniform", lambda _low, _high: 0.25)
    server_error = errors.ServerError(
        503,
        {"message": "Temporarily unavailable.", "status": "UNAVAILABLE"},
    )
    client = FakeClient([server_error] * 5)
    trace = analyse_module.AnalysisTrace()

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
        trace=trace,
    )

    assert result == {"status": "invalid", "error": "503"}
    assert len(client.models.calls) == 5
    assert trace.attempts == 5
    assert trace.latency_seconds is None
    assert delays == [5.25, 10.25, 20.25, 40.25]
    assert capsys.readouterr().out == (
        "Gemini request failed after 5 attempts (503).\n"
    )


def test_five_timeouts_return_invalid_with_timeout_error(monkeypatch, capsys):
    disable_request_wait(monkeypatch)
    disable_retry_sleep(monkeypatch)
    client = FakeClient([httpx2.ReadTimeout("Request timed out.")] * 5)

    result = analyse_module.analyse(
        "A masked complaint.",
        client=client,
        model_name=MODEL_NAME,
    )

    assert result == {"status": "invalid", "error": "timeout"}
    assert len(client.models.calls) == 5
    assert capsys.readouterr().out == (
        "Gemini request failed after 5 attempts (timeout).\n"
    )


def test_spaces_request_starts_by_seven_seconds(monkeypatch):
    clock = [100.0]
    sleeps = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(analyse_module, "_NEXT_REQUEST_AT", None)
    monkeypatch.setattr(analyse_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(analyse_module.time, "sleep", fake_sleep)

    analyse_module._wait_for_request_slot()
    analyse_module._wait_for_request_slot()
    analyse_module._wait_for_request_slot()

    assert sleeps == [7.0, 7.0]


def test_reads_api_key_and_model_from_dotenv_without_printing(
    monkeypatch,
    tmp_path,
    capsys,
):
    fake_key = "test-only-not-a-real-key"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GEMINI_API_KEY={fake_key}\nMODEL_NAME={MODEL_NAME}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(analyse_module, "ENV_FILE", env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    fake_client = FakeClient([])
    seen_keys: list[str] = []

    def fake_client_factory(
        *,
        api_key: str,
        http_options: types.HttpOptions,
    ) -> FakeClient:
        seen_keys.append(api_key)
        assert http_options.timeout == 60_000
        return fake_client

    monkeypatch.setattr(analyse_module.genai, "Client", fake_client_factory)

    created_client = analyse_module._create_client()
    model_name = analyse_module._read_model_name()

    assert created_client is fake_client
    assert model_name == MODEL_NAME
    assert seen_keys == [fake_key]
    assert fake_key not in capsys.readouterr().out


def test_sample_runs_mask_analyse_and_rules(monkeypatch, capsys):
    disable_request_wait(monkeypatch)
    monkeypatch.setattr(
        analyse_module,
        "mask_text",
        lambda text: f"[MASKED] {text}",
    )
    client = FakeClient([VALID_JSON])

    analyse_module.run_sample(1, client=client, model_name=MODEL_NAME)

    output = capsys.readouterr().out
    assert "[MASKED]" in output
    assert '"decision"' in output
    assert len(client.models.calls) == 1
    assert "[MASKED]" in client.models.calls[0][1]


def test_cli_accepts_sample_count(monkeypatch):
    received: list[int] = []
    monkeypatch.setattr(sys, "argv", ["analyse", "--sample", "5"])
    monkeypatch.setattr(analyse_module, "run_sample", received.append)

    analyse_module.main()

    assert received == [5]
