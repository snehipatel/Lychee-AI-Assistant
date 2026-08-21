"""Unit tests for ActionLogger — SQLite logging, failure tracking, and ML dataset extraction."""

import tempfile
from pathlib import Path

# pyrefly: ignore [missing-import]
import pytest

from lychee.logger.action_logger import ActionLogger
from lychee.parser.intent import Action, Intent


@pytest.fixture
def temp_logger(tmp_path: Path) -> ActionLogger:
    db_file = tmp_path / "test_lychee.db"
    return ActionLogger(db_path=db_file)


class TestActionLogger:
    """Test suite for ActionLogger."""

    def test_log_action_success(self, temp_logger: ActionLogger):
        intent = Intent(action=Action.OPEN_APP, target="chrome", confidence=1.0)
        res = {"success": True, "duration_ms": 120.5, "message": "Opened chrome"}
        row_id = temp_logger.log_action(
            session_id="test-session-1",
            raw_text="open chrome",
            intent=intent,
            execution_result=res,
            parser_type="rule_exact",
        )
        assert row_id > 0

        stats = temp_logger.get_stats()
        assert stats["total_actions"] == 1
        assert stats["successful_actions"] == 1
        assert stats["success_rate_pct"] == 100.0

    def test_log_action_failure(self, temp_logger: ActionLogger):
        intent = Intent(action=Action.OPEN_APP, target="invalid_app", confidence=0.8)
        res = {"success": False, "duration_ms": 15.0, "message": "App not found"}
        row_id = temp_logger.log_action(
            session_id="test-session-1",
            raw_text="open invalid_app",
            intent=intent,
            execution_result=res,
            parser_type="rule_fuzzy",
        )
        assert row_id > 0

        stats = temp_logger.get_stats()
        assert stats["total_actions"] == 1
        assert stats["successful_actions"] == 0
        assert stats["success_rate_pct"] == 0.0

    def test_log_failure_entry(self, temp_logger: ActionLogger):
        fail_id = temp_logger.log_failure(
            session_id="test-session-2",
            raw_text="do some unknown task",
            failure_reason="no_match",
            details="Parser could not match query",
        )
        assert fail_id > 0

        failures = temp_logger.get_failure_logs()
        assert len(failures) == 1
        assert failures[0]["raw_text"] == "do some unknown task"
        assert failures[0]["failure_reason"] == "no_match"

    def test_get_training_dataset(self, temp_logger: ActionLogger):
        # 1. Successful action
        intent1 = Intent(action=Action.OPEN_APP, target="notepad", confidence=1.0)
        temp_logger.log_action("s1", "fire up notepad", intent1, {"success": True}, "rule_exact")

        # 2. Failed action (should be excluded from training set)
        intent2 = Intent(action=Action.CLOSE_APP, target="notepad", confidence=0.9)
        temp_logger.log_action("s1", "kill notepad", intent2, {"success": False}, "rule_exact")

        dataset = temp_logger.get_training_dataset()
        assert len(dataset) == 1
        assert dataset[0] == ("fire up notepad", "open_app")
