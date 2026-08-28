"""Tests for RuleParser — compound splitting, canonical verb dictionaries, fuzzy matching, and confidence scoring."""

# pyrefly: ignore [missing-import]
import pytest

from lychee.parser.intent import Action, Intent
from lychee.parser.rule_parser import RuleParser


@pytest.fixture
def parser() -> RuleParser:
    return RuleParser()


class TestRuleParser:
    """Test suite for RuleParser."""

    def test_open_app_standard(self, parser):
        intents = parser.parse("open notepad")
        assert len(intents) == 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"
        assert intents[0].confidence == 1.0

    def test_open_app_synonyms(self, parser):
        for cmd in ("launch chrome", "start calculator", "run paint", "open up edge"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.OPEN_APP
            assert intents[0].confidence == 1.0

    def test_canonical_verb_synonyms(self, parser):
        # Semantic verbs mapping to OPEN_APP without needing LLM
        for cmd, expected_target in (
            ("pull up chrome", "chrome"),
            ("fire up notepad", "notepad"),
            ("bring up vscode", "vscode"),
            ("pop open calculator", "calculator"),
        ):
            intents = parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.OPEN_APP, f"Failed for {cmd}"
            assert intents[0].target == expected_target, f"Failed for {cmd}"
            assert intents[0].confidence >= 0.90, f"Failed for {cmd}"

    def test_fuzzy_app_and_verb_matching(self, parser):
        # Misspelling in verb or app name with string similarity score
        intents = parser.parse("pull up chorme")
        assert len(intents) == 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert 0.80 <= intents[0].confidence < 1.0

        intents = parser.parse("fire up notepadd")
        assert len(intents) == 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"
        assert 0.80 <= intents[0].confidence < 1.0

    def test_standalone_app_name(self, parser):
        intents = parser.parse("notepad")
        assert len(intents) == 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"

    def test_close_app_standard(self, parser):
        intents = parser.parse("close notepad")
        assert len(intents) == 1
        assert intents[0].action == Action.CLOSE_APP
        assert intents[0].target == "notepad"

    def test_close_app_synonyms(self, parser):
        for cmd in ("kill chrome", "exit vs code", "quit calculator", "shut down explorer"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.CLOSE_APP

    def test_close_app_target_first(self, parser):
        intents = parser.parse("notepad close")
        assert len(intents) == 1
        assert intents[0].action == Action.CLOSE_APP
        assert intents[0].target == "notepad"

    def test_close_generic(self, parser):
        intents = parser.parse("close")
        assert len(intents) == 1
        assert intents[0].action == Action.CLOSE_APP
        assert intents[0].target == ""

    def test_navigate_url(self, parser):
        intents = parser.parse("go to youtube.com")
        assert len(intents) == 1
        assert intents[0].action == Action.NAVIGATE
        assert "youtube.com" in intents[0].parameters["url"]

    def test_search_query(self, parser):
        intents = parser.parse("search for weather today")
        assert len(intents) == 1
        assert intents[0].action == Action.NAVIGATE
        assert "weather+today" in intents[0].parameters["url"]

    def test_type_text(self, parser):
        intents = parser.parse("type hello world")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "hello world"

    def test_compound_and(self, parser):
        intents = parser.parse("open chrome and go to youtube.com")
        assert len(intents) == 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        assert "youtube.com" in intents[1].parameters["url"]

    def test_compound_then(self, parser):
        intents = parser.parse("open notepad then type hello test")
        assert len(intents) == 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"
        assert intents[1].action == Action.TYPE_TEXT
        assert intents[1].parameters["text"] == "hello test"

    def test_save_command(self, parser):
        intents = parser.parse("save")
        assert len(intents) == 1
        assert intents[0].action == Action.SAVE

    def test_help_command(self, parser):
        intents = parser.parse("help")
        assert len(intents) == 1
        assert intents[0].action == Action.UNKNOWN
        assert intents[0].target == "help"

    # ─── TYPE_TEXT with UI-location phrase stripping ──────────────────────

    def test_type_text_trailing_text_box(self, parser):
        """'write hello world in the text box' → TYPE_TEXT('hello world'), confidence 1.0."""
        intents = parser.parse("write hello world in the text box")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "hello world"
        assert intents[0].confidence == 1.0

    def test_type_text_trailing_prompt_box(self, parser):
        """'type my name is Snehi in the prompt box' → TYPE_TEXT('my name is Snehi')."""
        intents = parser.parse("type my name is Snehi in the prompt box")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "my name is Snehi"
        assert intents[0].confidence == 1.0

    def test_type_text_leading_search_bar(self, parser):
        """'in the search bar type python tutorials' → TYPE_TEXT('python tutorials')."""
        intents = parser.parse("in the search bar type python tutorials")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "python tutorials"
        assert intents[0].confidence == 1.0

    def test_type_text_trailing_input_field(self, parser):
        """'write some notes in the input field' → TYPE_TEXT('some notes')."""
        intents = parser.parse("write some notes in the input field")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "some notes"
        assert intents[0].confidence == 1.0

    def test_type_text_leading_prompt_box_write(self, parser):
        """'in the prompt box write testing 123' → TYPE_TEXT('testing 123')."""
        intents = parser.parse("in the prompt box write testing 123")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "testing 123"
        assert intents[0].confidence == 1.0

    def test_search_regression_not_type_text(self, parser):
        """'search for python tutorials' (no box/bar mention) → NAVIGATE/search, NOT TYPE_TEXT."""
        intents = parser.parse("search for python tutorials")
        assert len(intents) == 1
        assert intents[0].action == Action.NAVIGATE
        assert "google.com/search" in intents[0].parameters["url"]
        assert "python+tutorials" in intents[0].parameters["url"]

    # ─── Key Press, Send, Click, and Punctuation Tolerance ────────────────

    def test_send_command(self, parser):
        for cmd in ("send", "submit", "send it", "submit it", "send button", "Send button."):
            intents = parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.TYPE_TEXT, f"Failed for {cmd}"
            assert intents[0].parameters.get("key") == "{ENTER}", f"Failed for {cmd}"

    def test_press_enter_and_keys(self, parser):
        for cmd, expected_key in (
            ("press enter", "{ENTER}"),
            ("hit enter", "{ENTER}"),
            ("press tab", "{TAB}"),
            ("hit tab", "{TAB}"),
            ("press escape", "{ESC}"),
            ("press backspace", "{BACKSPACE}"),
            ("press space", "{ }"),
        ):
            intents = parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.TYPE_TEXT, f"Failed for {cmd}"
            assert intents[0].parameters.get("key") == expected_key, f"Failed for {cmd}"

    def test_click_commands(self, parser):
        intents = parser.parse("click send")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters.get("key") == "{ENTER}"

        intents = parser.parse("click ok")
        assert len(intents) == 1
        assert intents[0].action == Action.CLICK
        assert intents[0].target == "ok"

    def test_prompt_box_with_punctuation(self, parser):
        intents = parser.parse("Write what is home cleaning in that prompt box.")
        assert len(intents) == 1
        assert intents[0].action == Action.TYPE_TEXT
        assert intents[0].parameters["text"] == "what is home cleaning"

