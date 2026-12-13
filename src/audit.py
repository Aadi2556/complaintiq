"""SQLite audit logging for complaint decisions and human reviews."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "complaintiq.db"

_CASES_COLUMNS = """
    case_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    original_text_sha256 TEXT NOT NULL,
    masked_text TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    raw_llm_output TEXT,
    final_category TEXT,
    final_urgency TEXT,
    team TEXT NOT NULL,
    rules_triggered TEXT NOT NULL,
    needs_human_review INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    latency_seconds REAL,
    reviewer_decision TEXT,
    reviewer_correction TEXT
"""

_AUDIT_LOG_COLUMNS = """
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    case_id TEXT NOT NULL,
    original_text_sha256 TEXT,
    masked_text TEXT,
    model_name TEXT,
    prompt_version TEXT,
    raw_llm_output TEXT,
    final_category TEXT,
    final_urgency TEXT,
    team TEXT,
    rules_triggered TEXT,
    needs_human_review INTEGER,
    attempts INTEGER,
    latency_seconds REAL,
    reviewer_decision TEXT,
    reviewer_correction TEXT,
    FOREIGN KEY (case_id) REFERENCES cases(case_id)
"""


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def _connect(database_path: str | Path) -> Generator[sqlite3.Connection, None, None]:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA recursive_triggers = ON")
    try:
        connection.execute(f"CREATE TABLE IF NOT EXISTS cases ({_CASES_COLUMNS})")
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS audit_log ({_AUDIT_LOG_COLUMNS})"
        )
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS audit_log_no_update
            BEFORE UPDATE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit_log is append-only');
            END
            """
        )
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
            BEFORE DELETE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit_log is append-only');
            END
            """
        )
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS audit_log_no_replace
            BEFORE INSERT ON audit_log
            WHEN NEW.audit_id IS NOT NULL
                AND EXISTS (
                    SELECT 1 FROM audit_log WHERE audit_id = NEW.audit_id
                )
            BEGIN
                SELECT RAISE(ABORT, 'audit_log is append-only');
            END
            """
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    """Create the database tables and append-only guards if needed."""
    with _connect(database_path):
        pass


def log_case(
    *,
    case_id: str,
    original_text: str,
    masked_text: str,
    model_name: str,
    prompt_version: str,
    raw_llm_output: str | None,
    final_category: str | None,
    final_urgency: str | None,
    team: str,
    rules_triggered: Sequence[str],
    needs_human_review: bool,
    attempts: int,
    latency_seconds: float | None,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    """Store decision details and a one-way hash, never the original text."""
    if not case_id.strip():
        raise ValueError("case_id must not be empty.")
    if attempts < 0:
        raise ValueError("attempts must not be negative.")
    if latency_seconds is not None and latency_seconds < 0:
        raise ValueError("latency_seconds must not be negative.")

    timestamp = _timestamp()
    text_hash = hashlib.sha256(original_text.encode("utf-8")).hexdigest()
    serialized_rules = json.dumps(list(rules_triggered), ensure_ascii=False)
    needs_review_value = int(needs_human_review)
    values = (
        case_id,
        timestamp,
        text_hash,
        masked_text,
        model_name,
        prompt_version,
        raw_llm_output,
        final_category,
        final_urgency,
        team,
        serialized_rules,
        needs_review_value,
        attempts,
        latency_seconds,
    )

    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO cases (
                case_id, timestamp, original_text_sha256, masked_text,
                model_name, prompt_version, raw_llm_output, final_category,
                final_urgency, team, rules_triggered, needs_human_review,
                attempts, latency_seconds, reviewer_decision, reviewer_correction
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            ON CONFLICT(case_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                original_text_sha256 = excluded.original_text_sha256,
                masked_text = excluded.masked_text,
                model_name = excluded.model_name,
                prompt_version = excluded.prompt_version,
                raw_llm_output = excluded.raw_llm_output,
                final_category = excluded.final_category,
                final_urgency = excluded.final_urgency,
                team = excluded.team,
                rules_triggered = excluded.rules_triggered,
                needs_human_review = excluded.needs_human_review,
                attempts = excluded.attempts,
                latency_seconds = excluded.latency_seconds,
                reviewer_decision = NULL,
                reviewer_correction = NULL
            """,
            values,
        )
        connection.execute(
            """
            INSERT INTO audit_log (
                timestamp, event_type, case_id, original_text_sha256,
                masked_text, model_name, prompt_version, raw_llm_output,
                final_category, final_urgency, team, rules_triggered,
                needs_human_review, attempts, latency_seconds
            )
            VALUES (?, 'processed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                case_id,
                text_hash,
                masked_text,
                model_name,
                prompt_version,
                raw_llm_output,
                final_category,
                final_urgency,
                team,
                serialized_rules,
                needs_review_value,
                attempts,
                latency_seconds,
            ),
        )


def record_review(
    *,
    case_id: str,
    reviewer_decision: str,
    reviewer_correction: str | None = None,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    """Update the case's review status and append a review audit event."""
    if not reviewer_decision.strip():
        raise ValueError("reviewer_decision must not be empty.")

    timestamp = _timestamp()
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE cases
            SET reviewer_decision = ?, reviewer_correction = ?
            WHERE case_id = ?
            """,
            (reviewer_decision, reviewer_correction, case_id),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"Case {case_id!r} has not been logged.")

        connection.execute(
            """
            INSERT INTO audit_log (
                timestamp, event_type, case_id, reviewer_decision,
                reviewer_correction
            )
            VALUES (?, 'reviewed', ?, ?, ?)
            """,
            (timestamp, case_id, reviewer_decision, reviewer_correction),
        )
