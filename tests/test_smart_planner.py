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
        assert "youtube.com" in intents[1].parameters["url"]
        assert "one+shot+oops+using+java" in intents[1].parameters["url"].lower()

    def test_youtube_short_video_podcast_user_query(self, planner):
        """User test case: 'short video of podcast with Sunita Williams on YouTube'."""
        intents = planner.plan("short video of podcast with Sunita Williams on YouTube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        assert "youtube.com" in intents[1].parameters["url"]
        assert "sunita+williams" in intents[1].parameters["url"].lower()

    def test_youtube_song_playback(self, planner):
        intents = planner.plan("play Bohemian Rhapsody on youtube")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[1].action == Action.NAVIGATE
        assert "youtube.com" in intents[1].parameters["url"]
        assert "bohemian+rhapsody" in intents[1].parameters["url"].lower()

    def test_google_search_query(self, planner):
        intents = planner.plan("search for latest AI news on google")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "chrome"
        assert intents[1].action == Action.NAVIGATE
        assert "google.com/search" in intents[1].parameters["url"]
        assert "latest+ai+news" in intents[1].parameters["url"].lower()

    def test_notes_workflow(self, planner):
        intents = planner.plan("take notes about Python decorators")
        assert len(intents) >= 2
        assert intents[0].action == Action.OPEN_APP
        assert intents[0].target == "notepad"
        assert intents[1].action == Action.TYPE_TEXT
        assert "Python decorators" in intents[1].parameters["text"]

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
        assert "youtube.com" in intents[1].parameters["url"]
        assert "sunita+williams" in intents[1].parameters["url"].lower()
