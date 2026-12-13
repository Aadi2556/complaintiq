import csv
import json
import sqlite3
import sys

import httpx2
import pytest

import run_pipeline as pipeline
from src.schemas import TriageResult


def _write_complaints(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["complaint_id", "complaint_text", "category"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _triage_result(category="Cards", urgency="low", confidence=0.95):
    return TriageResult(
        category=category,
        urgency=urgency,
        sentiment="negative",
        summary="The customer reports a synthetic complaint.",
        confidence=confidence,
    )


def _fill_trace(trace):
    trace.model_name = "test-model"
    trace.prompt_version = "v1"
    trace.raw_llm_output = '{"category":"Cards","urgency":"low"}'
    trace.attempts = 1
    trace.latency_seconds = 0.01


def test_pipeline_masks_routes_limits_and_reports_timing(
    monkeypatch,
    tmp_path,
    capsys,
):
    data_file = tmp_path / "complaints.csv"
    _write_complaints(
        data_file,
        [
            {
                "complaint_id": "case-1",
                "complaint_text": "My card was declined.",
                "category": "Cards",
            },
            {
                "complaint_id": "case-2",
                "complaint_text": "My loan payment is late.",
                "category": "Loans",
            },
        ],
    )
    monkeypatch.setitem(pipeline.DATA_FILES, "dev", data_file)
    monkeypatch.setattr(
        pipeline,
        "DATABASE_PATH",
        tmp_path / "complaintiq.db",
    )
    masked_inputs = []
    model_inputs = []

    def fake_mask(text):
        masked_inputs.append(text)
        return "[MASKED] " + text

    def fake_analyse(text, *, trace):
        model_inputs.append(text)
        _fill_trace(trace)
        return _triage_result()

    monkeypatch.setattr(pipeline, "mask_pii", fake_mask)
    monkeypatch.setattr(pipeline, "analyse", fake_analyse)

    summary = pipeline.run_pipeline("dev", limit=1)

    output = capsys.readouterr().out.splitlines()
    case_output = json.loads(output[0])
    assert masked_inputs == ["My card was declined."]
    assert model_inputs == ["[MASKED] My card was declined."]
    assert case_output["complaint_id"] == "case-1"
    assert case_output["seconds"] >= 0
    assert summary["auto_routed"] == 1
    assert summary["human_review"] == 0
    assert summary["invalid"] == 0
    assert summary["average_seconds_per_case"] >= 0
    assert "average-seconds-per-case=" in output[-1]


def test_api_network_failure_becomes_invalid_and_pipeline_continues(
    monkeypatch,
    tmp_path,
    capsys,
):
    data_file = tmp_path / "complaints.csv"
    _write_complaints(
        data_file,
        [
            {
                "complaint_id": "case-fail",
                "complaint_text": "A card payment was declined.",
                "category": "Cards",
            },
            {
                "complaint_id": "case-ok",
                "complaint_text": "A card payment was declined.",
                "category": "Cards",
            },
        ],
    )
    monkeypatch.setitem(pipeline.DATA_FILES, "dev", data_file)
    monkeypatch.setattr(
        pipeline,
        "DATABASE_PATH",
        tmp_path / "complaintiq.db",
    )
    monkeypatch.setattr(pipeline, "mask_pii", lambda text: text)
    results = iter(
        [
            httpx2.ConnectError("Connection unavailable."),
            _triage_result(),
        ]
    )

    def fake_analyse(text, *, trace):
        assert text == "A card payment was declined."
        _fill_trace(trace)
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(pipeline, "analyse", fake_analyse)

    summary = pipeline.run_pipeline("dev")

    captured = capsys.readouterr()
    cases = [json.loads(line) for line in captured.out.splitlines()[:-1]]
    assert len(cases) == 2
    assert cases[0]["analysis"] == {
        "status": "invalid",
        "error": "network_error",
    }
    assert cases[0]["decision"]["needs_human_review"] is True
    assert summary["invalid"] == 1
    assert summary["human_review"] == 1
    assert summary["auto_routed"] == 1
    assert "API request failed for case-fail (network_error)" in captured.err

    with sqlite3.connect(tmp_path / "complaintiq.db") as connection:
        rows = connection.execute(
            "SELECT case_id, final_category, final_urgency, team, "
            "needs_human_review, attempts "
            "FROM cases ORDER BY case_id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0] == ("case-fail", None, None, "Manual Queue", 1, 1)
    assert rows[1] == ("case-ok", "Cards", "low", "Card Services", 0, 1)


def test_test_split_requires_confirmation_before_reading_data(tmp_path, monkeypatch):
    monkeypatch.setitem(
        pipeline.DATA_FILES,
        "test",
        tmp_path / "labelled_sample.csv",
    )

    with pytest.raises(ValueError, match="requires the explicit --confirm-final"):
        pipeline.run_pipeline("test")


def test_confirmed_test_split_prints_one_time_warning(
    monkeypatch,
    tmp_path,
    capsys,
):
    data_file = tmp_path / "labelled_sample.csv"
    _write_complaints(
        data_file,
        [
            {
                "complaint_id": "test-1",
                "complaint_text": "A card payment was declined.",
                "category": "Cards",
            }
        ],
    )
    monkeypatch.setitem(pipeline.DATA_FILES, "test", data_file)
    monkeypatch.setattr(
        pipeline,
        "DATABASE_PATH",
        tmp_path / "complaintiq.db",
    )
    monkeypatch.setattr(pipeline, "mask_pii", lambda text: text)

    def fake_analyse(text, *, trace):
        assert text == "A card payment was declined."
        _fill_trace(trace)
        return _triage_result()

    monkeypatch.setattr(pipeline, "analyse", fake_analyse)

    pipeline.run_pipeline("test", confirm_final=True)

    assert "WARNING: The test set is meant to be run once." in capsys.readouterr().out


def test_pipeline_requires_complaint_columns(monkeypatch, tmp_path):
    data_file = tmp_path / "complaints.csv"
    data_file.write_text("id,text\ncase-1,Hello\n", encoding="utf-8")
    monkeypatch.setitem(pipeline.DATA_FILES, "dev", data_file)

    with pytest.raises(ValueError, match="missing required columns"):
        pipeline.run_pipeline("dev")


def test_cli_accepts_split_limit_and_confirmation(monkeypatch):
    received = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline", "--split", "test", "--limit", "3", "--confirm-final"],
    )
    monkeypatch.setattr(
        pipeline,
        "run_pipeline",
        lambda split, **kwargs: received.append((split, kwargs)),
    )

    pipeline.main()

    assert received == [
        ("test", {"limit": 3, "confirm_final": True}),
    ]
