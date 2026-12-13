import csv
import hashlib
import json
import sqlite3

import pytest

import run_pipeline as pipeline
from src.audit import log_case, record_review
from src.schemas import TriageResult


def _log_case(database_path, original_text="My card was declined."):
    log_case(
        case_id="case-001",
        original_text=original_text,
        masked_text="My [CARD] was declined.",
        model_name="test-model",
        prompt_version="v1",
        raw_llm_output='{"category":"Cards"}',
        final_category="Cards",
        final_urgency="low",
        team="Card Services",
        rules_triggered=[],
        needs_human_review=False,
        attempts=1,
        latency_seconds=0.25,
        database_path=database_path,
    )


def test_log_case_stores_hash_and_processing_fields_only(tmp_path):
    database_path = tmp_path / "complaintiq.db"
    original_text = "Customer Nimal Perera called from 0712345678."
    _log_case(database_path, original_text)

    with sqlite3.connect(database_path) as connection:
        case = connection.execute(
            "SELECT original_text_sha256, masked_text, model_name, "
            "prompt_version, raw_llm_output, final_category, final_urgency, "
            "team, rules_triggered, needs_human_review, attempts, latency_seconds "
            "FROM cases WHERE case_id = ?",
            ("case-001",),
        ).fetchone()
        audit_event = connection.execute(
            "SELECT event_type, original_text_sha256, attempts "
            "FROM audit_log WHERE case_id = ?",
            ("case-001",),
        ).fetchone()
        stored_values = repr(case) + repr(audit_event)
        case_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(cases)")
        }

    assert case[0] == hashlib.sha256(original_text.encode("utf-8")).hexdigest()
    assert case[1] == "My [CARD] was declined."
    assert case[2:8] == (
        "test-model",
        "v1",
        '{"category":"Cards"}',
        "Cards",
        "low",
        "Card Services",
    )
    assert case[8:] == ("[]", 0, 1, 0.25)
    assert audit_event == ("processed", case[0], 1)
    assert "original_text" not in case_columns
    assert "Nimal Perera" not in stored_values
    assert "0712345678" not in stored_values


def test_audit_log_rejects_updates_and_deletes(tmp_path):
    database_path = tmp_path / "complaintiq.db"
    _log_case(database_path)

    with sqlite3.connect(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE audit_log SET team = 'Changed' WHERE case_id = ?",
                ("case-001",),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "DELETE FROM audit_log WHERE case_id = ?",
                ("case-001",),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                """
                INSERT OR REPLACE INTO audit_log (
                    audit_id, timestamp, event_type, case_id
                )
                VALUES (1, 'replaced', 'processed', 'case-001')
                """
            )


def test_record_review_updates_case_and_appends_review_event(tmp_path):
    database_path = tmp_path / "complaintiq.db"
    _log_case(database_path)

    record_review(
        case_id="case-001",
        reviewer_decision="corrected",
        reviewer_correction="Digital Banking",
        database_path=database_path,
    )

    with sqlite3.connect(database_path) as connection:
        review = connection.execute(
            "SELECT reviewer_decision, reviewer_correction "
            "FROM cases WHERE case_id = ?",
            ("case-001",),
        ).fetchone()
        events = connection.execute(
            "SELECT event_type, reviewer_decision, reviewer_correction "
            "FROM audit_log WHERE case_id = ? ORDER BY audit_id",
            ("case-001",),
        ).fetchall()

    assert review == ("corrected", "Digital Banking")
    assert events == [
        ("processed", None, None),
        ("reviewed", "corrected", "Digital Banking"),
    ]


def test_record_review_requires_an_existing_case(tmp_path):
    with pytest.raises(LookupError, match="has not been logged"):
        record_review(
            case_id="missing",
            reviewer_decision="approved",
            database_path=tmp_path / "complaintiq.db",
        )


def test_pipeline_database_never_contains_raw_pii(
    monkeypatch,
    tmp_path,
):
    raw_text = (
        "Customer Nimal Perera called from 0712345678 about account "
        "123456789012. I did not make this card payment."
    )
    data_path = tmp_path / "complaints.csv"
    with data_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["complaint_id", "complaint_text"],
        )
        writer.writeheader()
        writer.writerow({"complaint_id": "pii-case", "complaint_text": raw_text})

    database_path = tmp_path / "complaintiq.db"
    monkeypatch.setitem(pipeline.DATA_FILES, "dev", data_path)
    monkeypatch.setattr(pipeline, "DATABASE_PATH", database_path)
    monkeypatch.setattr(
        pipeline,
        "mask_pii",
        lambda _text: (
            "Customer [NAME] called from [PHONE] about account [ACCOUNT]. "
            "I did not make this card payment."
        ),
    )

    def fake_analyse(_masked_text, *, trace):
        trace.model_name = "test-model"
        trace.prompt_version = "v1"
        trace.raw_llm_output = json.dumps(
            {
                "category": "Cards",
                "urgency": "low",
                "sentiment": "negative",
                "summary": "The customer disputes a card payment.",
                "confidence": 0.95,
            }
        )
        trace.attempts = 1
        trace.latency_seconds = 0.02
        return TriageResult(
            category="Cards",
            urgency="low",
            sentiment="negative",
            summary="The customer disputes a card payment.",
            confidence=0.95,
        )

    monkeypatch.setattr(pipeline, "analyse", fake_analyse)

    pipeline.run_pipeline("dev", limit=1)

    with sqlite3.connect(database_path) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        ]
        stored_values = []
        for table in tables:
            stored_values.extend(
                repr(row)
                for row in connection.execute(f'SELECT * FROM "{table}"')
            )
        logged_case = connection.execute(
            "SELECT masked_text, final_category, final_urgency, team, "
            "rules_triggered, needs_human_review, attempts, latency_seconds "
            "FROM cases WHERE case_id = ?",
            ("pii-case",),
        ).fetchone()

    all_stored_text = "\n".join(stored_values)
    for raw_value in ("Nimal Perera", "0712345678", "123456789012", raw_text):
        assert raw_value not in all_stored_text
    assert logged_case == (
        "Customer [NAME] called from [PHONE] about account [ACCOUNT]. "
        "I did not make this card payment.",
        "Fraud & Security",
        "critical",
        "Fraud & Security",
        '["fraud_keyword"]',
        1,
        1,
        0.02,
    )
