"""Tests for ActionSandbox — content-based safety enforcement."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from lychee.core.pipeline import Pipeline
from lychee.logger.action_logger import ActionLogger
from lychee.parser.intent import Action, Intent
from lychee.security.sandbox import ActionSandbox


@pytest.fixture
def sandbox() -> ActionSandbox:
    return ActionSandbox()


@pytest.fixture
def temp_logger(tmp_path: Path) -> ActionLogger:
    db_file = tmp_path / "test_sandbox_lychee.db"
    return ActionLogger(db_path=db_file)


# ─── Unit Tests for ActionSandbox ─────────────────────────────────────────────


class TestActionSandboxTypeText:
    """Test TYPE_TEXT content inspection."""

    def test_type_text_destructive_format_blocked(self, sandbox: ActionSandbox):
        intent = Intent(action=Action.TYPE_TEXT, parameters={"text": "format c: /y"})
        is_safe, reason = sandbox.is_safe(intent)
        assert is_safe is False
        assert "destructive command pattern" in reason

    def test_type_text_destructive_patterns_blocked(self, sandbox: ActionSandbox):
        destructive_examples = [
            "diskpart",
            "del /f config.sys",
            "del /s /q *.*",
            "del /q /s *.*",
            "rd /s /q C:\\Windows",
            "rd /q /s temp",
            "rm -rf /",
            "powershell -enc aQB3AHIA",
            "powershell -encodedcommand abc123==",
            "reg delete HKLM\\Software\\Test",
            "bcdedit /deletevalue test",
            "vssadmin delete shadows /all",
        ]
        for cmd in destructive_examples:
            intent = Intent(action=Action.TYPE_TEXT, parameters={"text": cmd})
            is_safe, reason = sandbox.is_safe(intent)
            assert is_safe is False, f"Expected {cmd!r} to be blocked"
            assert "destructive command pattern" in reason

    def test_type_text_normal_prose_allowed(self, sandbox: ActionSandbox):
        normal_examples = [
            "hello world",
            "type hello world",
            "Meeting notes: discussed product roadmap and quarterly results",
            "Please deliver the package on Friday",
            "Python decorators tutorial notes",
            "1234567890",
        ]
        for text in normal_examples:
            intent = Intent(action=Action.TYPE_TEXT, parameters={"text": text})
            is_safe, reason = sandbox.is_safe(intent)
            assert is_safe is True, f"Expected {text!r} to be allowed"
            assert reason == ""


class TestActionSandboxNavigate:
    """Test NAVIGATE target URL inspection."""

    def test_navigate_javascript_scheme_blocked(self, sandbox: ActionSandbox):
        intent = Intent(action=Action.NAVIGATE, parameters={"url": "javascript:alert(1)"})
        is_safe, reason = sandbox.is_safe(intent)
        assert is_safe is False
        assert "javascript:" in reason

    def test_navigate_file_scheme_blocked(self, sandbox: ActionSandbox):
        intent = Intent(action=Action.NAVIGATE, parameters={"url": "file:///C:/Windows/System32"})
        is_safe, reason = sandbox.is_safe(intent)
        assert is_safe is False
        assert "file://" in reason

    def test_navigate_bare_ip_address_blocked(self, sandbox: ActionSandbox):
        ip_examples = [
            "http://192.168.1.1",
            "http://192.168.1.1/admin",
            "https://10.0.0.1:8080/login",
            "192.168.1.1",
            "127.0.0.1",
            "http://1.2.3.4",
        ]
        for ip_url in ip_examples:
            intent = Intent(action=Action.NAVIGATE, parameters={"url": ip_url})
            is_safe, reason = sandbox.is_safe(intent)
            assert is_safe is False, f"Expected {ip_url!r} to be blocked"
            assert "bare IP address" in reason

    def test_navigate_normal_domains_allowed(self, sandbox: ActionSandbox):
        safe_urls = [
            "google.com",
            "https://www.google.com/search?q=weather",
            "https://www.youtube.com",
            "github.com/trending",
            "reddit.com",
            "wikipedia.org",
        ]
        for url in safe_urls:
            intent = Intent(action=Action.NAVIGATE, parameters={"url": url})
            is_safe, reason = sandbox.is_safe(intent)
            assert is_safe is True, f"Expected {url!r} to be allowed"
            assert reason == ""


class TestActionSandboxAppIdentityRegression:
    """Critical regression test: ensure apps are NOT blocked by name."""

    def test_open_powershell_allowed(self, sandbox: ActionSandbox):
        intent = Intent(action=Action.OPEN_APP, target="powershell")
        is_safe, reason = sandbox.is_safe(intent)
        assert is_safe is True
        assert reason == ""

    def test_open_cmd_allowed(self, sandbox: ActionSandbox):
        intent = Intent(action=Action.OPEN_APP, target="cmd")
        is_safe, reason = sandbox.is_safe(intent)
        assert is_safe is True
        assert reason == ""

    def test_open_other_apps_allowed(self, sandbox: ActionSandbox):
        for app in ("chrome", "notepad", "calculator", "terminal", "task manager", "control panel"):
            intent = Intent(action=Action.OPEN_APP, target=app)
            is_safe, reason = sandbox.is_safe(intent)
            assert is_safe is True
            assert reason == ""

    def test_other_action_types_allowed(self, sandbox: ActionSandbox):
        assert sandbox.is_safe(Intent(action=Action.CLICK, target="Button"))[0] is True
        assert sandbox.is_safe(Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}))[0] is True
        assert sandbox.is_safe(Intent(action=Action.SCROLL, parameters={"direction": "down"}))[0] is True
        assert sandbox.is_safe(Intent(action=Action.MINIMIZE, target="notepad"))[0] is True
        assert sandbox.is_safe(Intent(action=Action.MAXIMIZE, target="notepad"))[0] is True
        assert sandbox.is_safe(Intent(action=Action.SAVE))[0] is True
        assert sandbox.is_safe(Intent(action=Action.NEW_TAB))[0] is True
        assert sandbox.is_safe(Intent(action=Action.CLOSE_TAB))[0] is True


# ─── Pipeline Integration Tests ───────────────────────────────────────────────


class TestPipelineSandboxIntegration:
    """Test Pipeline behavior when sandbox blocks an intent."""

    def test_pipeline_blocks_destructive_type_text(self, temp_logger: ActionLogger):
        mock_executor = MagicMock()
        mock_tts = MagicMock()

        pipeline = Pipeline(
            executor=mock_executor,
            action_logger=temp_logger,
            tts=mock_tts,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("type format c: /y")

        assert len(results) == 1
        assert results[0]["success"] is False
        assert "Security Sandbox" in results[0]["message"]

        # Executor must NOT have been called!
        assert mock_executor.execute.call_count == 0

        # ActionLogger must have recorded a failure with reason 'security_blocked'
        failures = temp_logger.get_failure_logs()
        assert len(failures) == 1
        assert failures[0]["failure_reason"] == "security_blocked"

        # TTSEngine must have spoken the refusal message
        mock_tts.speak.assert_called_once()
        assert "looks like it could be harmful" in mock_tts.speak.call_args[0][0]

    def test_pipeline_allows_safe_type_text(self, temp_logger: ActionLogger):
        mock_executor = MagicMock()
        mock_executor.execute.return_value = {"success": True, "message": "Typed text", "duration_ms": 10.0}

        mock_verifier = MagicMock()
        mock_verifier.capture_state.return_value = {"window_exists": True, "focused_text": "hello world"}
        mock_verifier.verify_action.return_value = (True, "Typed text verified")

        mock_tts = MagicMock()

        pipeline = Pipeline(
            executor=mock_executor,
            verifier=mock_verifier,
            action_logger=temp_logger,
            tts=mock_tts,
        )

        with patch("time.sleep"):
            results = pipeline.execute_command("type hello world")

        assert len(results) == 1
        assert results[0]["success"] is True
        assert mock_executor.execute.call_count == 1
