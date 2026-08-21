"""SQLite Action and Failure Logger for Lychee Assistant.

Records every command, parsed intent, confidence score, parser tier, execution outcome,
and failure modes. Generates structured datasets for training the ML classifier
and provides a live failure to-do list for continuous assistant improvement.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lychee.config import DB_PATH, SQLITE_JOURNAL_MODE
from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)


class ActionLogger:
    """Thread-safe SQLite logger for assistant command analytics and ML training datasets."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA journal_mode = {SQLITE_JOURNAL_MODE};")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self) -> None:
        """Initialize database schema with action and failure tables."""
        with self._lock, self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS action_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT,
                    parameters_json TEXT,
                    confidence REAL NOT NULL,
                    parser_type TEXT NOT NULL,
                    execution_success INTEGER NOT NULL,
                    duration_ms REAL DEFAULT 0.0,
                    error_message TEXT,
                    is_failure INTEGER NOT NULL DEFAULT 0,
                    failure_reason TEXT
                );

                CREATE TABLE IF NOT EXISTS failure_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    failure_reason TEXT NOT NULL,
                    details TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_action_timestamp ON action_logs(timestamp);
                CREATE INDEX IF NOT EXISTS idx_action_success ON action_logs(execution_success);
                CREATE INDEX IF NOT EXISTS idx_action_parser ON action_logs(parser_type);
                CREATE INDEX IF NOT EXISTS idx_failure_reason ON failure_logs(failure_reason);
            """)

    def log_action(
        self,
        session_id: str,
        raw_text: str,
        intent: Intent,
        execution_result: dict[str, Any],
        parser_type: str = "rule_exact",
    ) -> int:
        """Log an executed action with full fidelity metadata.

        Args:
            session_id: Active session UUID.
            raw_text: Raw user utterance or typed text.
            intent: Parsed Intent object.
            execution_result: Result dict returned by UIAExecutor.
            parser_type: Tier that parsed the intent ('rule_exact', 'rule_fuzzy', 'ml_classifier', 'llm_planner').

        Returns:
            Inserted log row ID.
        """
        now = datetime.now(timezone.utc).isoformat()
        success = 1 if execution_result.get("success", False) else 0
        duration_ms = float(execution_result.get("duration_ms", 0.0))
        error_msg = execution_result.get("message", "") if not success else ""
        is_failure = 0 if success else 1
        failure_reason = "execution_error" if not success else ""

        with self._lock, self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO action_logs (
                    session_id, timestamp, raw_text, action, target,
                    parameters_json, confidence, parser_type,
                    execution_success, duration_ms, error_message,
                    is_failure, failure_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now,
                    raw_text,
                    intent.action.value,
                    intent.target,
                    json.dumps(intent.parameters),
                    float(intent.confidence),
                    parser_type,
                    success,
                    duration_ms,
                    error_msg,
                    is_failure,
                    failure_reason,
                ),
            )
            return cursor.lastrowid or 0

    def log_failure(
        self,
        session_id: str,
        raw_text: str,
        failure_reason: str,
        details: str = "",
    ) -> int:
        """Log an unparsed, ambiguous, or rejected command.

        Args:
            session_id: Active session UUID.
            raw_text: User input that could not be confidently processed.
            failure_reason: 'no_match', 'low_confidence', 'ambiguous', 'app_not_found', 'error'.
            details: Extra diagnostic information.

        Returns:
            Inserted failure row ID.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO failure_logs (
                    session_id, timestamp, raw_text, failure_reason, details
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, now, raw_text, failure_reason, details),
            )
            return cursor.lastrowid or 0

    def get_training_dataset(self) -> list[tuple[str, str]]:
        """Extract verified (raw_text, action) pairs for ML model training.

        Returns:
            List of (user_utterance, action_label) tuples from successful actions.
        """
        with self._lock, self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT raw_text, action
                FROM action_logs
                WHERE execution_success = 1 AND action != 'unknown'
                ORDER BY id ASC
                """
            ).fetchall()
            return [(r["raw_text"], r["action"]) for r in rows]

    def get_failure_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent failure entries to identify grammar and capability gaps."""
        with self._lock, self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, timestamp, raw_text, failure_reason, details
                FROM failure_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """Compute aggregate system metrics (accuracy, parser breakdown, failure count)."""
        with self._lock, self._get_connection() as conn:
            total_actions = conn.execute("SELECT COUNT(*) FROM action_logs").fetchone()[0]
            successful_actions = conn.execute(
                "SELECT COUNT(*) FROM action_logs WHERE execution_success = 1"
            ).fetchone()[0]
            total_failures = conn.execute("SELECT COUNT(*) FROM failure_logs").fetchone()[0]

            parser_breakdown = dict(
                conn.execute(
                    """
                    SELECT parser_type, COUNT(*)
                    FROM action_logs
                    GROUP BY parser_type
                    """
                ).fetchall()
            )

            success_rate = (successful_actions / total_actions * 100.0) if total_actions > 0 else 0.0

            return {
                "total_actions": total_actions,
                "successful_actions": successful_actions,
                "success_rate_pct": round(success_rate, 2),
                "total_failures": total_failures,
                "parser_breakdown": parser_breakdown,
            }
