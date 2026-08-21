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
