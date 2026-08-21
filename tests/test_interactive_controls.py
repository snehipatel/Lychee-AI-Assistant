"""Tests for interactive page controls, scrolling, index selection, tabs, and session context."""

# pyrefly: ignore [missing-import]
import pytest

from lychee.core.context import SessionContext
from lychee.parser.intent import Action, Intent
from lychee.parser.rule_parser import RuleParser
from lychee.parser.smart_parser import SmartParser


@pytest.fixture
def parser() -> RuleParser:
    return RuleParser()


@pytest.fixture
def smart_parser() -> SmartParser:
    return SmartParser()


class TestInteractiveControls:
    """Test suite for interactive controls: scrolling, result selection, and tabs."""

    def test_scroll_down_variations(self, parser):
        for cmd in ("scroll the page", "scroll down", "scroll", "scroll page"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.SCROLL
            assert intents[0].parameters["direction"] == "down"

    def test_scroll_up(self, parser):
        for cmd in ("scroll the page up", "scroll up", "page up"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.SCROLL
            assert intents[0].parameters["direction"] == "up"

    def test_scroll_multiple_times(self, parser):
        intents = parser.parse("scroll 3 times")
        assert len(intents) == 1
        assert intents[0].action == Action.SCROLL
        assert intents[0].parameters["amount"] == 3

    def test_play_second_video_on_screen_variations(self, smart_parser):
        for cmd in (
            "play the second video on the screen",
            "play the 2nd video on the screen",
            "play the 2nd video",
            "play second video",
            "play video 2",
            "play video number 2",
            "the second video on the screen",
        ):
            intents = smart_parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.SELECT_RESULT, f"Failed for {cmd}"
            assert intents[0].parameters["index"] == 2, f"Failed for {cmd}"

    def test_click_first_link(self, parser):
        intents = parser.parse("click on the 1st link")
        assert len(intents) == 1
        assert intents[0].action == Action.SELECT_RESULT
        assert intents[0].parameters["index"] == 1
        assert intents[0].parameters["target_type"] == "link"

    def test_play_first_video(self, parser):
        intents = parser.parse("play the first video")
        assert len(intents) == 1
        assert intents[0].action == Action.SELECT_RESULT
        assert intents[0].parameters["index"] == 1

    def test_open_third_result(self, parser):
        intents = parser.parse("open third result")
        assert len(intents) == 1
        assert intents[0].action == Action.SELECT_RESULT
        assert intents[0].parameters["index"] == 3

    def test_play_named_video(self, smart_parser):
        intents = smart_parser.parse("play the video named Java tutorial for beginners")
        assert len(intents) >= 1
        assert intents[0].action == Action.NAVIGATE
        assert "java+tutorial+for+beginners" in intents[0].parameters["url"].lower()

    def test_open_new_tab_in_current_window(self, parser):
        for cmd in ("open new tab in current window", "open a new tab", "new tab"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.NEW_TAB

    def test_close_tab(self, parser):
        for cmd in ("close tab", "close this tab"):
            intents = parser.parse(cmd)
            assert len(intents) == 1
            assert intents[0].action == Action.CLOSE_TAB

    def test_media_controls_play_pause_variations(self, smart_parser):
        for cmd in (
            "play", "pause", "resume", "stop", "unpause",
            "play video", "play the video", "play current video", "play this video",
            "pause video", "pause the video", "pause current video", "pause this video",
            "toggle playback", "play pause"
        ):
            intents = smart_parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.MEDIA_CONTROL, f"Failed for {cmd}"
            assert intents[0].parameters["command"] == "play_pause", f"Failed for {cmd}"

    def test_media_controls_fullscreen_variations(self, smart_parser):
        for cmd in (
            "fullscreen", "full screen", "toggle fullscreen",
            "exit fullscreen", "go fullscreen", "make it fullscreen", "enter fullscreen"
        ):
            intents = smart_parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.MEDIA_CONTROL, f"Failed for {cmd}"
            assert intents[0].parameters["command"] == "fullscreen", f"Failed for {cmd}"

    def test_media_controls_mute_variations(self, smart_parser):
        for cmd in ("mute", "unmute", "mute video", "mute the video", "mute it", "unmute it", "sound off", "sound on"):
            intents = smart_parser.parse(cmd)
            assert len(intents) == 1, f"Failed for {cmd}"
            assert intents[0].action == Action.MEDIA_CONTROL, f"Failed for {cmd}"
            assert intents[0].parameters["command"] == "mute", f"Failed for {cmd}"

    def test_media_controls_volume_and_seek(self, smart_parser):
        intents = smart_parser.parse("volume up")
        assert intents[0].parameters["command"] == "volume_up"

        intents = smart_parser.parse("volume down")
        assert intents[0].parameters["command"] == "volume_down"

        intents = smart_parser.parse("restart video")
        assert intents[0].parameters["command"] == "restart"


class TestSessionContext:
    """Test suite for SessionContext multi-turn continuity."""

    def test_context_tracks_youtube_navigation(self):
        ctx = SessionContext()
        intent = Intent(action=Action.NAVIGATE, target="https://www.youtube.com/results?search_query=java")
        ctx.update(intent)
        assert ctx.active_app == "chrome"
        assert ctx.current_platform == "youtube"
        assert ctx.is_youtube_active() is True
        assert ctx.is_browser_active() is True

    def test_context_tracks_google_navigation(self):
        ctx = SessionContext()
        intent = Intent(action=Action.NAVIGATE, target="https://www.google.com/search?q=news")
        ctx.update(intent)
        assert ctx.active_app == "chrome"
        assert ctx.current_platform == "google"
        assert ctx.is_google_active() is True

    def test_context_tracks_notepad(self):
        ctx = SessionContext()
        intent = Intent(action=Action.OPEN_APP, target="notepad")
        ctx.update(intent)
        assert ctx.active_app == "notepad"
        assert ctx.current_platform == "text_editor"
