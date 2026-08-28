"""Tests for StateVerifier — per-action verification logic, retry handling, and skip logging."""

from unittest.mock import MagicMock, patch
from pathlib import Path
import pytest

from lychee.core.context import SessionContext
from lychee.core.pipeline import Pipeline
from lychee.logger.action_logger import ActionLogger
from lychee.parser.intent import Action, Intent
from lychee.verifier.state_verifier import StateVerifier


@pytest.fixture
def verifier() -> StateVerifier:
    return StateVerifier(settle_time=0.0, verify_text_contains=True)


@pytest.fixture
def temp_logger(tmp_path: Path) -> ActionLogger:
    db_file = tmp_path / "test_verifier_lychee.db"
    return ActionLogger(db_path=db_file)


# ─── Per-Action Unit Tests ───────────────────────────────────────────────────


class TestStateVerifierOpenApp:
    """Test verification of OPEN_APP actions."""

    def test_open_app_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.OPEN_APP, target="notepad")
        pre_state = {"window_exists": False, "window_title": "", "window_count": 0}
        post_state = {"window_exists": True, "window_title": "Untitled - Notepad", "window_count": 1}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True
        assert "verified open" in reason

    def test_open_app_failure_window_not_found(self, verifier: StateVerifier):
        intent = Intent(action=Action.OPEN_APP, target="notepad")
        pre_state = {"window_exists": False, "window_title": "", "window_count": 0}
        post_state = {"window_exists": False, "window_title": "", "window_count": 0}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is False
        assert "was not found" in reason

    def test_open_app_no_target(self, verifier: StateVerifier):
        intent = Intent(action=Action.OPEN_APP, target="")
        pre_state = {"window_exists": False}
        post_state = {"window_exists": True}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is False
        assert "No target application" in reason


class TestStateVerifierCloseApp:
    """Test verification of CLOSE_APP actions."""

    def test_close_named_app_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.CLOSE_APP, target="notepad")
        pre_state = {"window_exists": True, "window_count": 1, "window_title": "Untitled - Notepad"}
        post_state = {"window_exists": False, "window_count": 0, "window_title": ""}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True
        assert "verified closed" in reason

    def test_close_named_app_failure(self, verifier: StateVerifier):
        intent = Intent(action=Action.CLOSE_APP, target="notepad")
        pre_state = {"window_exists": True, "window_count": 1, "window_title": "Untitled - Notepad"}
        post_state = {"window_exists": True, "window_count": 1, "window_title": "Untitled - Notepad"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is False
        assert "is still open" in reason

    def test_close_generic_active_window_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.CLOSE_APP, target="")
        pre_state = {"window_exists": True, "process_id": 1001, "window_title": "Notepad"}
        post_state = {"window_exists": True, "process_id": 2002, "window_title": "Visual Studio Code"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True
        assert "Active window closed" in reason


class TestStateVerifierTypeText:
    """Test verification of TYPE_TEXT actions."""

    def test_type_text_contains_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.TYPE_TEXT, parameters={"text": "hello world"})
        pre_state = {"focused_text": ""}
        post_state = {"focused_text": "hello world and more"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True
        assert "verified in element" in reason

    def test_type_text_case_insensitive_contains(self, verifier: StateVerifier):
        intent = Intent(action=Action.TYPE_TEXT, parameters={"text": "Python Notes"})
        pre_state = {"focused_text": ""}
        post_state = {"focused_text": "notes on python notes:\n"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True

    def test_type_text_failure(self, verifier: StateVerifier):
        intent = Intent(action=Action.TYPE_TEXT, parameters={"text": "hello world"})
        pre_state = {"focused_text": "old text"}
        post_state = {"focused_text": "old text"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is False
        assert "not found in target element" in reason

    def test_type_empty_or_whitespace_text(self, verifier: StateVerifier):
        intent = Intent(action=Action.TYPE_TEXT, parameters={"text": "\n"})
        success, reason = verifier.verify_action(intent, {}, {})
        assert success is True


class TestStateVerifierNavigate:
    """Test verification of NAVIGATE actions."""

    def test_navigate_domain_in_title_success(self, verifier: StateVerifier):
        intent = Intent(
            action=Action.NAVIGATE,
            target="https://www.youtube.com/results?search_query=java",
            parameters={"url": "https://www.youtube.com/results?search_query=java"},
        )
        pre_state = {"window_title": "New Tab - Google Chrome", "url": ""}
        post_state = {"window_title": "java - YouTube - Google Chrome", "url": "https://www.youtube.com"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True
        assert "Navigation verified" in reason

    def test_navigate_domain_in_url_success(self, verifier: StateVerifier):
        intent = Intent(
            action=Action.NAVIGATE,
            target="https://github.com/trending",
            parameters={"url": "https://github.com/trending"},
        )
        pre_state = {"window_title": "Google Chrome", "url": ""}
        post_state = {"window_title": "Trending repositories", "url": "github.com/trending"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is True

    def test_navigate_failure(self, verifier: StateVerifier):
        intent = Intent(
            action=Action.NAVIGATE,
            target="https://www.reddit.com",
            parameters={"url": "https://www.reddit.com"},
        )
        pre_state = {"window_title": "Google", "url": "google.com"}
        post_state = {"window_title": "Google", "url": "google.com"}

        success, reason = verifier.verify_action(intent, pre_state, post_state)
        assert success is False
        assert "does not reflect navigation target" in reason


class TestStateVerifierWindowVisualState:
    """Test MINIMIZE and MAXIMIZE verification."""

    def test_minimize_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.MINIMIZE, target="chrome")
        post_state = {"window_exists": True, "window_state": "minimized"}

        success, reason = verifier.verify_action(intent, {}, post_state)
        assert success is True
        assert "verified minimized" in reason

    def test_minimize_failure(self, verifier: StateVerifier):
        intent = Intent(action=Action.MINIMIZE, target="chrome")
        post_state = {"window_exists": True, "window_state": "normal"}

        success, reason = verifier.verify_action(intent, {}, post_state)
        assert success is False
        assert "is not in minimized state" in reason

    def test_maximize_success(self, verifier: StateVerifier):
        intent = Intent(action=Action.MAXIMIZE, target="chrome")
        post_state = {"window_exists": True, "window_state": "maximized"}

        success, reason = verifier.verify_action(intent, {}, post_state)
        assert success is True
        assert "verified maximized" in reason

    def test_maximize_failure(self, verifier: StateVerifier):
        intent = Intent(action=Action.MAXIMIZE, target="chrome")
        post_state = {"window_exists": True, "window_state": "normal"}

        success, reason = verifier.verify_action(intent, {}, post_state)
        assert success is False
        assert "is not in maximized state" in reason


class TestStateVerifierNonVerifiableActions:
    """Test that actions without deterministic post-conditions log verification skip."""

    def test_non_verifiable_actions_skip_logging(self, verifier: StateVerifier):
        for action in (
            Action.SCROLL,
            Action.MEDIA_CONTROL,
            Action.SAVE,
            Action.NEW_TAB,
            Action.CLOSE_TAB,
            Action.SELECT_RESULT,
        ):
            intent = Intent(action=action)
            success, reason = verifier.verify_action(intent, {}, {})
            assert success is True
            assert "Verification skipped" in reason
            assert action.value in reason


# ─── Pipeline Verification & Retry Integration Tests ─────────────────────────


class TestPipelineVerificationIntegration:
    """Test Pipeline integration with StateVerifier, retries, and failure handling."""

    def test_pipeline_action_verified_success(self, temp_logger: ActionLogger):
        mock_executor = MagicMock()
        mock_executor.execute.return_value = {"success": True, "message": "Opened notepad", "duration_ms": 10.0}

        mock_verifier = MagicMock()
        mock_verifier.capture_state.return_value = {"window_exists": True, "window_title": "Notepad"}
        mock_verifier.verify_action.return_value = (True, "App 'notepad' window verified open")

        mock_tts = MagicMock()

        pipeline = Pipeline(
            executor=mock_executor,
            verifier=mock_verifier,
            action_logger=temp_logger,
            tts=mock_tts,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("open notepad")

        assert len(results) == 1
        assert results[0]["success"] is True
        assert mock_executor.execute.call_count == 1
        assert mock_verifier.verify_action.call_count == 1

        stats = temp_logger.get_stats()
        assert stats["successful_actions"] == 1
        assert stats["total_failures"] == 0

    def test_pipeline_retry_on_verification_failure_then_succeed(self, temp_logger: ActionLogger):
        """If verification fails on first attempt, pipeline retries action once and succeeds."""
        mock_executor = MagicMock()
        mock_executor.execute.return_value = {"success": True, "message": "Opened notepad", "duration_ms": 10.0}

        mock_verifier = MagicMock()
        mock_verifier.capture_state.return_value = {"window_exists": True, "window_title": "Notepad"}
        # First verification attempt fails, second attempt (retry) succeeds!
        mock_verifier.verify_action.side_effect = [
            (False, "Window for app 'notepad' was not found after launch"),
            (True, "App 'notepad' window verified open"),
        ]

        mock_tts = MagicMock()

        pipeline = Pipeline(
            executor=mock_executor,
            verifier=mock_verifier,
            action_logger=temp_logger,
            tts=mock_tts,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("open notepad")

        assert len(results) == 1
        assert results[0]["success"] is True
        # Executed twice due to retry
        assert mock_executor.execute.call_count == 2
        assert mock_verifier.verify_action.call_count == 2

        stats = temp_logger.get_stats()
        assert stats["successful_actions"] == 1
        assert stats["total_failures"] == 0

    def test_pipeline_permanent_verification_failure(self, temp_logger: ActionLogger):
        """If verification fails on both attempts, mark as failed, log failure, and speak error."""
        mock_executor = MagicMock()
        mock_executor.execute.return_value = {"success": True, "message": "Opened notepad", "duration_ms": 10.0}

        mock_verifier = MagicMock()
        mock_verifier.capture_state.return_value = {"window_exists": False, "window_title": ""}
        # Both verification attempts fail
        mock_verifier.verify_action.return_value = (
            False,
            "Window for app 'notepad' was not found after launch",
        )

        mock_tts = MagicMock()

        pipeline = Pipeline(
            executor=mock_executor,
            verifier=mock_verifier,
            action_logger=temp_logger,
            tts=mock_tts,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("open notepad")

        assert len(results) == 1
        assert results[0]["success"] is False
        assert "Verification failed" in results[0]["message"]

        # Assert failure was logged to ActionLogger failure table
        failures = temp_logger.get_failure_logs()
        assert len(failures) == 1
        assert failures[0]["failure_reason"] == "verification_failed"

        # Assert TTS spoke the failure message
        mock_tts.speak.assert_called_once()
        assert "Sorry, that didn't work. Verification failed" in mock_tts.speak.call_args[0][0]

    def test_pipeline_non_verifiable_action_logged(self, temp_logger: ActionLogger):
        """Non-verifiable action passes without retry and logs skip message."""
        mock_executor = MagicMock()
        mock_executor.execute.return_value = {"success": True, "message": "Scrolled page down", "duration_ms": 10.0}

        pipeline = Pipeline(
            executor=mock_executor,
            action_logger=temp_logger,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("scroll down")

        assert len(results) == 1
        assert results[0]["success"] is True
        assert mock_executor.execute.call_count == 1

