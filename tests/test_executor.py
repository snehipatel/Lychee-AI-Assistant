"""Tests for UIA executor — app registry and executor logic."""

import pytest

from lychee.executor.app_registry import (
    AppInfo,
    UnknownAppError,
    list_apps,
    resolve,
)
from lychee.parser.intent import Action, Intent
from lychee.executor.uia_executor import UIAExecutor, ExecutionError
from lychee.input.voice_input import VoiceInput


# ─── App Registry Tests ──────────────────────────────────────────────────────


class TestAppRegistry:
    """Test the app name -> executable resolution and phonetic/fuzzy matching."""

    def test_resolve_chrome(self):
        info = resolve("chrome")
        assert info.exe.endswith("chrome.exe")
        assert info.window_title_contains == "Chrome"

    def test_resolve_chrome_case_insensitive(self):
        info = resolve("Chrome")
        assert info.exe.endswith("chrome.exe")

    def test_resolve_chrome_alias(self):
        info = resolve("google chrome")
        assert info.exe.endswith("chrome.exe")

    def test_resolve_notepad(self):
        info = resolve("notepad")
        assert info.exe.endswith("notepad.exe")
        assert info.window_title_contains == "Notepad"

    def test_resolve_notepad_alias(self):
        info = resolve("text editor")
        assert info.exe.endswith("notepad.exe")

    def test_resolve_notepad_phonetic_notebag(self):
        """Test phonetic misrecognition alias: 'notebag' -> notepad."""
        info = resolve("notebag")
        assert info.exe.endswith("notepad.exe")

    def test_resolve_notepad_phonetic_not_bad(self):
        """Test phonetic misrecognition alias: 'not bad' -> notepad."""
        info = resolve("not bad")
        assert info.exe.endswith("notepad.exe")

    def test_resolve_chrome_phonetic_crome(self):
        """Test phonetic misrecognition alias: 'crome' -> chrome."""
        info = resolve("crome")
        assert info.exe.endswith("chrome.exe")

    def test_resolve_calculator(self):
        info = resolve("calculator")
        assert info.window_title_contains == "Calculator"

    def test_resolve_fuzzy_matching(self):
        """Test difflib fuzzy matching for minor typos."""
        info = resolve("notpad")  # typo for notepad
        assert info.exe.endswith("notepad.exe")

    def test_resolve_unknown_raises(self):
        with pytest.raises(UnknownAppError, match="Unknown app"):
            resolve("completely_unknown_app_xyz123")

    def test_resolve_strips_whitespace(self):
        info = resolve("  chrome  ")
        assert info.exe.endswith("chrome.exe")

    def test_list_apps_returns_sorted(self):
        apps = list_apps()
        assert apps == sorted(apps)
        assert "chrome" in apps
        assert "notepad" in apps
        assert "calculator" in apps

    def test_list_apps_not_empty(self):
        assert len(list_apps()) > 5


# ─── Voice Input Normalization Tests ─────────────────────────────────────────


class TestVoiceInputNormalization:
    """Test voice input normalizer and hallucination filter."""

    def test_normalize_notebag(self):
        assert VoiceInput._normalize_computer_terms("open notebag") == "open notepad"

    def test_normalize_not_bad(self):
        assert VoiceInput._normalize_computer_terms("open not bad") == "open notepad"

    def test_normalize_crome(self):
        assert VoiceInput._normalize_computer_terms("open crome") == "open chrome"

    def test_normalize_dot_com(self):
        assert VoiceInput._normalize_computer_terms("go to youtube dot com") == "go to youtube.com"

    def test_filter_hallucination_loop(self):
        # Repetition loops should be filtered out
        assert VoiceInput._is_valid_command("not bad not bad not bad not bad") is False

    def test_filter_noise_tokens(self):
        assert VoiceInput._is_valid_command("uh") is False
        assert VoiceInput._is_valid_command("a") is False

    def test_accept_valid_command(self):
        assert VoiceInput._is_valid_command("open notepad") is True
        assert VoiceInput._is_valid_command("go to youtube.com") is True


# ─── Executor Unit Tests ─────────────────────────────────────────────────────


class TestUIAExecutor:
    """Test executor logic (non-UI parts)."""

    def test_unknown_action_returns_failure(self):
        executor = UIAExecutor()
        intent = Intent(action=Action.UNKNOWN, target="anything")
        result = executor.execute(intent)
        assert result["success"] is False
        assert "No handler" in result["message"]

    def test_open_app_no_target_returns_failure(self):
        executor = UIAExecutor()
        intent = Intent(action=Action.OPEN_APP, target="")
        result = executor.execute(intent)
        assert result["success"] is False
        assert "No app name" in result["message"]

    def test_open_app_unknown_app_returns_failure(self):
        executor = UIAExecutor()
        intent = Intent(action=Action.OPEN_APP, target="nonexistent_xyz")
        result = executor.execute(intent)
        assert result["success"] is False
        assert "Unknown app" in result["message"]

    def test_type_text_no_text_returns_failure(self):
        executor = UIAExecutor()
        intent = Intent(
            action=Action.TYPE_TEXT,
            target="",
            parameters={},
        )
        result = executor.execute(intent)
        assert result["success"] is False
        assert "No text" in result["message"]

    def test_navigate_no_url_returns_failure(self):
        executor = UIAExecutor()
        intent = Intent(
            action=Action.NAVIGATE,
            target="",
            parameters={},
        )
        result = executor.execute(intent)
        assert result["success"] is False

    def test_result_dict_has_expected_keys(self):
        executor = UIAExecutor()
        intent = Intent(action=Action.UNKNOWN, target="x")
        result = executor.execute(intent)
        assert "success" in result
        assert "action" in result
        assert "target" in result
        assert "message" in result
        assert "duration_ms" in result

    def test_result_duration_is_positive(self):
        executor = UIAExecutor()
        intent = Intent(action=Action.UNKNOWN, target="x")
        result = executor.execute(intent)
        assert result["duration_ms"] >= 0


# ─── Intent Tests ─────────────────────────────────────────────────────────────


class TestIntent:
    """Test the Intent dataclass."""

    def test_intent_str_basic(self):
        intent = Intent(action=Action.OPEN_APP, target="chrome")
        s = str(intent)
        assert "open_app" in s
        assert "chrome" in s

    def test_intent_str_with_params(self):
        intent = Intent(
            action=Action.TYPE_TEXT,
            target="",
            parameters={"text": "hello"},
        )
        s = str(intent)
        assert "type_text" in s
        assert "hello" in s

    def test_intent_default_confidence(self):
        intent = Intent(action=Action.OPEN_APP, target="chrome")
        assert intent.confidence == 1.0

    def test_intent_default_parameters(self):
        intent = Intent(action=Action.OPEN_APP, target="chrome")
        assert intent.parameters == {}
