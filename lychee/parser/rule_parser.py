"""Rule-based Intent Parser with Compound Command Splitting and Interactive Controls.

Transforms natural language input (spoken or typed) into one or more structured
Intent objects. Handles compound sentences, scrolling, link/video selection by index,
tab management, media controls, and direct application operations.
"""

from __future__ import annotations

import re
from typing import Any

from lychee.executor.app_registry import _ALIAS_MAP, list_apps
from lychee.parser.intent import Action, Intent

# Word to ordinal number map
ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
    "seventh": 7, "7th": 7, "seven": 7,
    "eighth": 8, "8th": 8, "eight": 8,
    "ninth": 9, "9th": 9, "nine": 9,
    "tenth": 10, "10th": 10, "ten": 10,
}


class RuleParser:
    """Parses text into an ordered list of Intent objects."""

    def __init__(self) -> None:
        self._known_app_aliases = set(_ALIAS_MAP.keys())

    def parse(self, text: str) -> list[Intent]:
        """Parse natural language command into a sequence of Intents.

        Args:
            text: Raw input string from voice STT or text prompt.

        Returns:
            List of Intent objects in execution order.
        """
        raw = text.strip()
        if not raw:
            return []

        # Step 1: Split compound commands on sequence connectors
        fragments = self._split_compound_command(raw)

        # Step 2: Parse each fragment into an Intent
        intents: list[Intent] = []
        for fragment in fragments:
            intent = self._parse_single_command(fragment)
            if intent:
                intents.append(intent)

        return intents

    def _split_compound_command(self, text: str) -> list[str]:
        """Split text on sequence markers ('and', 'then', ';', ',').

        Example:
            'open chrome and go to youtube.com' -> ['open chrome', 'go to youtube.com']
        """
        cleaned = re.sub(r"\s+(?:and\s+then|and|then)\s+", " ; ", text, flags=re.IGNORECASE)
        cleaned = cleaned.replace(",", " ; ")

        fragments = [f.strip() for f in cleaned.split(";") if f.strip()]
        return fragments if fragments else [text]

    def _parse_single_command(self, raw: str) -> Intent | None:
        """Match a single command fragment against rule patterns."""
        s = raw.strip()
        lower = s.lower()

        # ─── 1. System / Control commands ─────────────────────────────────
        if lower in ("quit", "exit", "stop listening", "goodbye", "bye", "shutdown"):
            return Intent(action=Action.CLOSE_APP, target="lychee", raw_text=raw)

        if lower in ("help", "show help", "what can you do", "commands"):
            return Intent(action=Action.UNKNOWN, target="help", raw_text=raw)

        if re.match(r"^(?:save|save\s+file|save\s+document|save\s+it|ctrl\s+s)$", lower):
            return Intent(action=Action.SAVE, raw_text=raw)

        # ─── 2. Interactive Navigation: Scrolling ─────────────────────────
        # 'scroll the page', 'scroll down', 'scroll up', 'scroll 2 times'
        if re.match(r"^(?:scroll\s+(?:the\s+)?page\s+up|scroll\s+up|page\s+up)$", lower):
            return Intent(action=Action.SCROLL, parameters={"direction": "up", "amount": 1}, raw_text=raw)

        m = re.match(r"^(?:scroll\s+(?:the\s+)?page(?:\s+down)?|scroll\s+down|scroll)(?:\s+(\d+)\s+times?)?$", lower)
        if m:
            amount = int(m.group(1)) if m.group(1) else 1
            return Intent(action=Action.SCROLL, parameters={"direction": "down", "amount": amount}, raw_text=raw)

        # ─── 3. Interactive Navigation: Result Selection by Index ──────────
        # e.g., 'play the 2nd video on the screen', 'play video 2', 'click on the 1st link',
        #       'open second result', 'play first video', 'the second video on the screen'

        # Case A: Named video/link (e.g. 'play the video named Java tutorial for beginners')
        named_match = re.match(
            r"^(?:play|click|open|select|watch)\s+(?:the\s+)?(?:video|link|result|song)?\s*(?:named|titled|called)\s+(.+)$",
            lower
        )
        if named_match:
            video_name = named_match.group(1).strip()
            # If user asks for a specific named video on the current screen, search and load it
            encoded_name = video_name.replace(" ", "+")
            yt_url = f"https://www.youtube.com/results?search_query={encoded_name}"
            return Intent(
                action=Action.NAVIGATE,
                target=yt_url,
                parameters={"url": yt_url, "query": video_name, "auto_play": True},
                raw_text=raw
            )

        # Case B: Index/Ordinal Selection (e.g. 'play the second video on the screen', 'video 2', 'click 1st link')
        select_match = re.search(
            r"(?:play|click|open|select|watch|choose)?(?:\s+(?:on|to))?(?:\s+the)?\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)?|one|two|three|four|five|six|seven|eight|nine|ten)\s+(video|link|result|song|one|item)(?:\s+(?:on|from|in)\s+(?:the\s+)?(?:screen|page|list|youtube))?",
            lower
        )
        if not select_match:
            # e.g., 'play video 2', 'video number 3 on screen'
            select_match = re.search(
                r"(?:play|click|open|select|watch|choose)?\s*(?:the\s+)?(video|link|result|song|item)\s+(?:number\s+|#\s*)?(\d+|first|second|third|fourth|fifth|one|two|three|four|five)(?:\s+(?:on|from|in)\s+(?:the\s+)?(?:screen|page|list|youtube))?",
                lower
            )
            if select_match:
                # Groups swapped: group 1 is target_type, group 2 is ordinal_str
                target_type = select_match.group(1) or "video"
                ordinal_str = select_match.group(2)
            else:
                ordinal_str = None
                target_type = "video"
        else:
            ordinal_str = select_match.group(1)
            target_type = select_match.group(2) or "video"

        if ordinal_str:
            idx = ORDINAL_MAP.get(ordinal_str)
            if not idx:
                digits = re.findall(r"\d+", ordinal_str)
                if digits:
                    idx = int(digits[0])

            if idx:
                return Intent(action=Action.SELECT_RESULT, parameters={"index": idx, "target_type": target_type}, raw_text=raw)

        # ─── 4. Interactive Browser Tab Management ────────────────────────
        # 'open new tab in current window', 'open new tab', 'new tab'
        if re.match(r"^(?:open\s+(?:a\s+)?new\s+tab(?:\s+in\s+current\s+window)?|new\s+tab)$", lower):
            return Intent(action=Action.NEW_TAB, raw_text=raw)

        # 'close tab', 'close this tab'
        if re.match(r"^(?:close\s+(?:this\s+)?tab|close\s+tab)$", lower):
            return Intent(action=Action.CLOSE_TAB, raw_text=raw)

        # ─── 5. Media Playback Controls ───────────────────────────────────
        # Fullscreen: 'fullscreen', 'full screen', 'make it fullscreen', 'go fullscreen', 'enter fullscreen', 'toggle fullscreen', 'exit fullscreen'
        if re.search(r"\b(?:full\s*screen|theater\s+mode|theatre\s+mode)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "fullscreen"}, raw_text=raw)

        # Play / Resume: 'play', 'resume', 'play video', 'play the video', 'play current video', 'play this video', 'start playing', 'unpause'
        if re.match(r"^(?:play|resume|unpause|start\s+playing|continue\s+playing)(?:\s+(?:the|this|current|my|it)?\s*(?:video|song|track|media|audio|playback)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, raw_text=raw)

        # Pause / Stop: 'pause', 'stop', 'pause video', 'pause the video', 'pause current video', 'pause this video', 'stop playing', 'freeze'
        if re.match(r"^(?:pause|stop|freeze|stop\s+playing|hold)(?:\s+(?:the|this|current|my|it)?\s*(?:video|song|track|media|audio|playback)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, raw_text=raw)

        # Toggle playback: 'play pause', 'toggle playback', 'play/pause'
        if lower in ("play pause", "toggle playback", "play/pause"):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, raw_text=raw)

        # Mute / Unmute: 'mute', 'unmute', 'mute video', 'mute the video', 'mute it', 'unmute it', 'sound off', 'sound on'
        if re.match(r"^(?:mute|unmute|sound\s+off|sound\s+on|turn\s+(?:off|on)\s+(?:the\s+)?sound)(?:\s+(?:the|this|current|it)?\s*(?:video|audio|sound)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "mute"}, raw_text=raw)

        # Volume: 'volume up', 'volume down', 'increase volume', 'decrease volume', 'louder', 'softer'
        if re.search(r"\b(?:volume\s+up|increase\s+volume|louder|turn\s+(?:it\s+)?up)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "volume_up"}, raw_text=raw)
        if re.search(r"\b(?:volume\s+down|decrease\s+volume|lower\s+volume|softer|turn\s+(?:it\s+)?down)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "volume_down"}, raw_text=raw)

        # Seek: 'restart', 'restart video', 'replay', 'start over', 'forward', 'skip', 'rewind', 'back'
        if re.match(r"^(?:restart|replay|start\s+over)(?:\s+(?:the|this|current)?\s*video)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "restart"}, raw_text=raw)
        if re.match(r"^(?:forward|fast\s+forward|skip\s+forward|skip|next)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "forward"}, raw_text=raw)
        if re.match(r"^(?:rewind|backward|skip\s+back|back\s+10\s+seconds?|previous)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "rewind"}, raw_text=raw)

        # Browser navigation: 'go back', 'go forward', 'back page', 'forward page'
        if re.match(r"^(?:go\s+back|back\s+page|navigate\s+back|previous\s+page)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "browser_back"}, raw_text=raw)
        if re.match(r"^(?:go\s+forward|forward\s+page|navigate\s+forward|next\s+page)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "browser_forward"}, raw_text=raw)

        # ─── 6. Window Management (Minimize / Maximize) ────────────────────
        m = re.match(r"^(?:minimize|min)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MINIMIZE, target=target.strip(), raw_text=raw)

        m = re.match(r"^(?:maximize|max)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MAXIMIZE, target=target.strip(), raw_text=raw)

        # ─── 7. Close App Patterns ─────────────────────────────────────────
        m = re.match(
            r"^(?:close|quit|exit|kill|terminate|shut\s*down|shut|stop)(?:\s+(?:the\s+)?(.+))?$",
            lower
        )
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.CLOSE_APP, target=target.strip(), raw_text=raw)

        m = re.match(r"^(.+)\s+(?:close|quit|exit|kill)$", lower)
        if m:
            target = m.group(1).strip()
            return Intent(action=Action.CLOSE_APP, target=target, raw_text=raw)

        # ─── 8. Navigation & Search ───────────────────────────────────────
        m = re.match(r"^(?:go\s+to|goto|navigate\s+to|navigate|visit|browse\s+to)\s+(.+)$", lower)
        if m:
            url = self._format_url(m.group(1).strip())
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url}, raw_text=raw)

        m = re.match(r"^(?:search\s+for|search|google\s+search|google|find)\s+(.+)$", lower)
        if m:
            query = m.group(1).strip()
            url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url, "query": query}, raw_text=raw)

        url_match = re.match(
            r"^(?:open\s+)?(https?://\S+|www\.\S+|[\w-]+\.(?:com|org|net|io|edu|gov|co|in|ai)(?:/\S*)?)$",
            lower
        )
        if url_match:
            url = self._format_url(url_match.group(1).strip())
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url}, raw_text=raw)

        # ─── 9. Typing / Writing / Dictation ─────────────────────────────────
        # Handles: 'type hello', 'write hello', 'dictate hello world',
        # Google STT often hears 'write' as 'right' so we accept both.
        m = re.match(r"^(?:type|write|right|enter|input|say|dictate|take\s+(?:a\s+)?note)\s+(.+)$", lower)
        if m:
            text_to_type = m.group(1).strip()
            return Intent(action=Action.TYPE_TEXT, parameters={"text": text_to_type}, raw_text=raw)

        # ─── 10. Open App Patterns ─────────────────────────────────────────
        m = re.match(r"^(?:open|launch|start|run|open\s+up|start\s+up|please\s+open)\s+(.+)$", lower)
        if m:
            target = m.group(1).strip()
            complex_markers = ("youtube", "google", "video", " on ", " about ", " for ", " of ", " song ", " music ")
            if not any(marker in target for marker in complex_markers):
                return Intent(action=Action.OPEN_APP, target=target, raw_text=raw)

        # ─── 11. Standalone App Name ──────────────────────────────────────
        cleaned_target = lower.strip()
        if cleaned_target in self._known_app_aliases:
            return Intent(action=Action.OPEN_APP, target=cleaned_target, raw_text=raw)

        # ─── 12. Fallback / Unrecognized ──────────────────────────────────
        return Intent(action=Action.UNKNOWN, target=raw, raw_text=raw)

    @staticmethod
    def _format_url(url_str: str) -> str:
        """Normalize spoken or typed URL string."""
        url = url_str.replace(" dot ", ".").replace(" ", "")
        url = re.sub(r"\s*\.\s*", ".", url)
        return url
