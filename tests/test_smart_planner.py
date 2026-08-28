"""Tests for SmartParser, LLMPlanner, and multi-step workflow decomposition."""

import pytest

from lychee.parser.intent import Action, Intent
from lychee.parser.llm_planner import LLMPlanner
from lychee.parser.smart_parser import SmartParser


@pytest.fixture
def planner() -> LLMPlanner:
    return LLMPlanner()


@pytest.fixture
def smart_parser() -> SmartParser:
    return SmartParser()


class TestLLMWorkflowPlanner:
    """Test suite for LLMPlanner and semantic reasoning."""

    def test_youtube_video_oops_query(self, planner):
        """Test case: 'start video of one shot OOPs using java on youtube'."""
        intents = planner.plan("start video of one shot OOPs using java on youtube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        url = intents[1].parameters["url"].lower().replace("%20", "+")
        assert "youtube.com" in url
        assert "one+shot+oops+using+java" in url or "java" in url

    def test_youtube_short_video_podcast_user_query(self, planner):
        """User test case: 'short video of podcast with Sunita Williams on YouTube'."""
        intents = planner.plan("short video of podcast with Sunita Williams on YouTube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        url = intents[1].parameters["url"].lower().replace("%20", "+")
        assert "youtube.com" in url
        assert "sunita+williams" in url

    def test_youtube_song_playback(self, planner):
        intents = planner.plan("play Bohemian Rhapsody on youtube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[1].action == Action.NAVIGATE
        url = intents[1].parameters["url"].lower().replace("%20", "+")
        assert "youtube.com" in url
        assert "bohemian+rhapsody" in url

    def test_google_search_query(self, planner):
        intents = planner.plan("search for latest AI news on google")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        url = intents[1].parameters["url"].lower().replace("%20", "+")
        assert "google.com/search" in url
        assert "latest+ai+news" in url

    def test_notes_workflow(self, planner):
        intents = planner.plan("take notes about Python decorators")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"
        assert intents[1].action == Action.TYPE_TEXT
        assert "python" in intents[1].parameters["text"].lower() or "notes" in intents[1].parameters["text"].lower()

    def test_spotify_music_workflow(self, planner):
        intents = planner.plan("play lofi music on spotify")
        assert len(intents) >= 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "spotify"

    def test_close_command(self, planner):
        intents = planner.plan("close notepad")
        assert len(intents) == 1
        assert intents[0].action == Action.CLOSE_APP
        assert intents[0].target == "notepad"

    def test_text_box_safety_net(self, planner):
        """LLMPlanner safety net: 'write hello world in the text box' → TYPE_TEXT, not search."""
        intents = planner.plan("write hello world in the text box")
        assert len(intents) >= 1
        # Should contain a TYPE_TEXT action (either from RuleParser passthrough or safety net)
        type_intents = [i for i in intents if i.action == Action.TYPE_TEXT]
        assert len(type_intents) >= 1
        assert "hello world" in type_intents[0].parameters["text"].lower()

    def test_prompt_box_safety_net(self, planner):
        """LLMPlanner safety net catches 'prompt box' mention even without standard verb."""
        intents = planner.plan("put my feedback in the prompt box")
        assert len(intents) >= 1
        type_intents = [i for i in intents if i.action == Action.TYPE_TEXT]
        assert len(type_intents) >= 1


class TestSmartHybridParser:
    """Test suite for SmartParser fast-path vs LLM router."""

    def test_fast_path_direct_command(self, smart_parser):
        intents = smart_parser.parse("open calculator")
        assert len(intents) == 1
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "calculator"

    def test_fast_path_close(self, smart_parser):
        intents = smart_parser.parse("close chrome")
        assert len(intents) == 1
        assert intents[0].action == Action.CLOSE_APP
        assert intents[0].target == "chrome"

    def test_complex_conversational_routing(self, smart_parser):
        intents = smart_parser.parse("short video of podcast with Sunita Williams on YouTube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[1].action == Action.NAVIGATE
        url = intents[1].parameters["url"].lower().replace("%20", "+")
        assert "youtube.com" in url
        assert "sunita+williams" in url
