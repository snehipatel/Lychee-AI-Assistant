"""Rule-based Intent Parser with Canonical Verb Dictionaries, Fuzzy Matching, and Confidence Scoring.

Transforms natural language input (spoken or typed) into one or more structured
Intent objects with calibrated confidence scores (0.0 to 1.0).

Features:
- Canonical Verb Synonym Dictionaries ('pull up', 'fire up', 'bring up', 'spin up' -> OPEN_APP).
- Fuzzy verb & target matching using string similarity scoring.
- Calibrated confidence scoring:
    - 1.0: Exact regex / exact canonical dictionary match.
    - 0.80 - 0.95: High-confidence fuzzy verb / app match.
    - 0.65 - 0.79: Soft fuzzy match.
    - 0.0: Unrecognized / UNKNOWN.
- Compound sequence command splitting ('and', 'then', ';', ',').
"""

from __future__ import annotations

import difflib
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

# ─── Canonical Action Verb Dictionaries ────────────────────────────────────────

_OPEN_VERBS = frozenset({
    "open", "launch", "start", "pull up", "fire up", "bring up", "pop open",
    "spin up", "load", "run", "open up", "start up", "please open", "show me", "bring",
})

_CLOSE_VERBS = frozenset({
    "close", "quit", "exit", "kill", "terminate", "shut down", "shut",
    "dismiss", "hide", "stop", "close down",
})

_TYPE_VERBS = frozenset({
    "type", "write", "right", "enter", "input", "say", "dictate",
    "take note", "take a note", "put down", "type in", "write down",
    "also write", "also type", "also add", "also put",
    "and write", "and type", "and add",
    "write that", "type that", "add that", "add text", "write text",
    "write further", "continue writing", "type further",
})

_NAVIGATE_VERBS = frozenset({
    "go to", "goto", "navigate to", "navigate", "visit", "browse to", "browse", "head to",
})

_SEARCH_VERBS = frozenset({
    "search for", "search", "google search", "google", "find", "look up", "query",
})

# Regex pattern matching trailing UI-location phrases like "in the text box",
# "into the prompt box", "in this search bar", "in the input field", etc.
_LOCATION_SUFFIX_RE = re.compile(
    r"\s+(?:in(?:to)?|on)\s+(?:the|this|that|a)\s+"
    r"(?:text|prompt|search|input|chat|message|address|url|comment|reply)?\s*"
    r"(?:box|bar|field|area|input)[.!?,;]?\s*$",
    re.IGNORECASE,
)

# Regex pattern matching leading UI-location phrases like "in the text box write ...",
# "in the prompt box type ...", etc.
_LOCATION_PREFIX_RE = re.compile(
    r"^(?:in(?:to)?|on)\s+(?:the|this|that|a)\s+"
    r"(?:text|prompt|search|input|chat|message|address|url|comment|reply)?\s*"
    r"(?:box|bar|field|area|input)\s+",
    re.IGNORECASE,
)


class RuleParser:
    """Parses text into an ordered list of Intent objects with calibrated confidence scores."""

    def __init__(self) -> None:
        self._known_app_aliases = set(_ALIAS_MAP.keys())
        # Sort multi-word verbs by length descending to match longest phrase first
        self._sorted_open_verbs = sorted(_OPEN_VERBS, key=len, reverse=True)
        self._sorted_close_verbs = sorted(_CLOSE_VERBS, key=len, reverse=True)
        self._sorted_type_verbs = sorted(_TYPE_VERBS, key=len, reverse=True)
        self._sorted_nav_verbs = sorted(_NAVIGATE_VERBS, key=len, reverse=True)
        self._sorted_search_verbs = sorted(_SEARCH_VERBS, key=len, reverse=True)

    def parse(self, text: str) -> list[Intent]:
        """Parse natural language command into a sequence of Intents with confidence scores.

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
        """Match a single command fragment against rule patterns, canonical dictionaries, and fuzzy matching."""
        s = raw.strip()
        # Strip trailing punctuation from voice STT (e.g. 'Send button.' → 'Send button')
        s = re.sub(r"[.!?,;]+$", "", s).strip()
        lower = s.lower()

        # ─── 1. System / Lifecycle Commands ───────────────────────────────
        if lower in ("quit", "exit", "stop listening", "goodbye", "bye", "bye bye", "shutdown", "terminate"):
            return Intent(action=Action.CLOSE_APP, target="lychee", confidence=1.0, raw_text=raw)

        if lower in ("help", "show help", "what can you do", "commands"):
            return Intent(action=Action.UNKNOWN, target="help", confidence=1.0, raw_text=raw)

        if re.match(r"^(?:save|save\s+file|save\s+document|save\s+it|ctrl\s+s)$", lower):
            return Intent(action=Action.SAVE, confidence=1.0, raw_text=raw)

        # ─── 1b. Keyboard Key Presses ─────────────────────────────────────
        # "press enter", "hit tab", "press escape", "press backspace", etc.
        _KEY_MAP = {
            "enter": ("{ENTER}", "Enter"),
            "return": ("{ENTER}", "Enter"),
            "tab": ("{TAB}", "Tab"),
            "escape": ("{ESC}", "Escape"),
            "esc": ("{ESC}", "Escape"),
            "backspace": ("{BACKSPACE}", "Backspace"),
            "back space": ("{BACKSPACE}", "Backspace"),
            "delete": ("{DELETE}", "Delete"),
            "del": ("{DELETE}", "Delete"),
            "space": ("{ }", "Space"),
            "spacebar": ("{ }", "Space"),
            "space bar": ("{ }", "Space"),
            "up": ("{UP}", "Up"),
            "up arrow": ("{UP}", "Up"),
            "down": ("{DOWN}", "Down"),
            "down arrow": ("{DOWN}", "Down"),
            "left": ("{LEFT}", "Left"),
            "left arrow": ("{LEFT}", "Left"),
            "right": ("{RIGHT}", "Right"),
            "right arrow": ("{RIGHT}", "Right"),
            "home": ("{HOME}", "Home"),
            "end": ("{END}", "End"),
        }

        key_match = re.match(r"^(?:press|hit|push)\s+(?:the\s+)?(.+?)(?:\s+key|\s+button)?$", lower)
        if key_match:
            key_name = key_match.group(1).strip()
            if key_name in _KEY_MAP:
                key_code, display_name = _KEY_MAP[key_name]
                return Intent(action=Action.TYPE_TEXT, parameters={"key": key_code, "key_name": display_name}, confidence=1.0, raw_text=raw)

        # "new line", "next line", "add new line" → Enter
        if re.match(r"^(?:new\s+line|next\s+line|add\s+(?:a\s+)?new\s+line)$", lower):
            return Intent(action=Action.TYPE_TEXT, parameters={"text": "\n", "press_enter": True}, confidence=1.0, raw_text=raw)

        # "send", "submit", "send it", "submit it", "send button" → press Enter (common in chat/form contexts)
        if re.match(r"^(?:send|submit|send\s+it|submit\s+it|send\s+message|send\s+this|send\s+button|submit\s+button|send\s+the\s+message|submit\s+the\s+message)$", lower):
            return Intent(action=Action.TYPE_TEXT, parameters={"key": "{ENTER}", "key_name": "Enter"}, confidence=1.0, raw_text=raw)

        # Standalone "[name] button" (e.g. "search button", "ok button", "login button")
        btn_match = re.match(r"^(.+?)\s+button$", lower)
        if btn_match:
            b_name = btn_match.group(1).strip()
            if b_name in ("send", "submit"):
                return Intent(action=Action.TYPE_TEXT, parameters={"key": "{ENTER}", "key_name": "Enter"}, confidence=1.0, raw_text=raw)
            elif b_name in _KEY_MAP:
                k_code, d_name = _KEY_MAP[b_name]
                return Intent(action=Action.TYPE_TEXT, parameters={"key": k_code, "key_name": d_name}, confidence=1.0, raw_text=raw)
            elif b_name not in ("the", "this", "that", "a"):
                return Intent(action=Action.CLICK, target=b_name, parameters={"element": b_name}, confidence=0.90, raw_text=raw)

        # ─── 1c. Generic Click / Tap Element ──────────────────────────────
        # "click send", "click on the submit button", "tap ok", "click yes"
        click_match = re.match(
            r"^(?:click|tap|press)\s+(?:on\s+)?(?:the\s+)?(.+?)(?:\s+button)?$",
            lower
        )
        if click_match:
            element_name = click_match.group(1).strip()
            # Don't match if it's a keyboard key name (handled above)
            # Don't match if it contains ordinals — those are SELECT_RESULT targets
            _ORDINAL_WORDS = ("first", "second", "third", "fourth", "fifth", "sixth",
                              "seventh", "eighth", "ninth", "tenth")
            has_ordinal = any(w in element_name for w in _ORDINAL_WORDS) or re.search(r"\d+(?:st|nd|rd|th)\b", element_name)
            if (element_name not in _KEY_MAP
                    and element_name not in ("enter", "return", "tab", "escape", "esc", "backspace", "delete", "space")
                    and not has_ordinal):
                if element_name in ("send", "submit"):
                    # Clicking send/submit in a chat/web interface can either press Enter or click the button
                    return Intent(action=Action.TYPE_TEXT, parameters={"key": "{ENTER}", "key_name": "Enter"}, confidence=1.0, raw_text=raw)
                return Intent(action=Action.CLICK, target=element_name, parameters={"element": element_name}, confidence=0.90, raw_text=raw)

        # ─── 2. Interactive Navigation: Scrolling ─────────────────────────
        if re.match(r"^(?:scroll\s+(?:the\s+)?page\s+up|scroll\s+up|page\s+up)$", lower):
            return Intent(action=Action.SCROLL, parameters={"direction": "up", "amount": 1}, confidence=1.0, raw_text=raw)

        m = re.match(r"^(?:scroll\s+(?:the\s+)?page(?:\s+down)?|scroll\s+down|scroll)(?:\s+(\d+)\s+times?)?$", lower)
        if m:
            amount = int(m.group(1)) if m.group(1) else 1
            return Intent(action=Action.SCROLL, parameters={"direction": "down", "amount": amount}, confidence=1.0, raw_text=raw)

        # ─── 3. Interactive Navigation: Result Selection by Index ──────────
        named_match = re.match(
            r"^(?:play|click|open|select|watch)\s+(?:the\s+)?(?:video|link|result|song)?\s*(?:named|titled|called)\s+(.+)$",
            lower
        )
        if named_match:
            video_name = named_match.group(1).strip()
            encoded_name = video_name.replace(" ", "+")
            yt_url = f"https://www.youtube.com/results?search_query={encoded_name}"
            return Intent(
                action=Action.NAVIGATE,
                target=yt_url,
                parameters={"url": yt_url, "query": video_name, "auto_play": True},
                confidence=1.0,
                raw_text=raw
            )

        select_match = re.search(
            r"(?:play|click|open|select|watch|choose)?(?:\s+(?:on|to))?(?:\s+the)?\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)?|one|two|three|four|five|six|seven|eight|nine|ten)\s+(video|link|result|song|one|item)(?:\s+(?:on|from|in)\s+(?:the\s+)?(?:screen|page|list|youtube))?",
            lower
        )
        if not select_match:
            select_match = re.search(
                r"(?:play|click|open|select|watch|choose)?\s*(?:the\s+)?(video|link|result|song|item)\s+(?:number\s+|#\s*)?(\d+|first|second|third|fourth|fifth|one|two|three|four|five)(?:\s+(?:on|from|in)\s+(?:the\s+)?(?:screen|page|list|youtube))?",
                lower
            )
            if select_match:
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
                return Intent(action=Action.SELECT_RESULT, parameters={"index": idx, "target_type": target_type}, confidence=1.0, raw_text=raw)

        # ─── 4. Interactive Browser Tab Management ────────────────────────
        if re.match(r"^(?:open\s+(?:a\s+)?new\s+tab(?:\s+in\s+current\s+window)?|new\s+tab)$", lower):
            return Intent(action=Action.NEW_TAB, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:close\s+(?:this\s+)?tab|close\s+tab)$", lower):
            return Intent(action=Action.CLOSE_TAB, confidence=1.0, raw_text=raw)

        # ─── 5. Media Playback Controls ───────────────────────────────────
        if re.search(r"\b(?:full\s*screen|theater\s+mode|theatre\s+mode)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "fullscreen"}, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:play|resume|unpause|start\s+playing|continue\s+playing)(?:\s+(?:the|this|current|my|it)?\s*(?:video|song|track|media|audio|playback)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:pause|stop|freeze|stop\s+playing|hold)(?:\s+(?:the|this|current|my|it)?\s*(?:video|song|track|media|audio|playback)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, confidence=1.0, raw_text=raw)

        if lower in ("play pause", "toggle playback", "play/pause"):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "play_pause"}, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:mute|unmute|sound\s+off|sound\s+on|turn\s+(?:off|on)\s+(?:the\s+)?sound)(?:\s+(?:the|this|current|it)?\s*(?:video|audio|sound)?)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "mute"}, confidence=1.0, raw_text=raw)

        if re.search(r"\b(?:volume\s+up|increase\s+volume|louder|turn\s+(?:it\s+)?up)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "volume_up"}, confidence=1.0, raw_text=raw)
        if re.search(r"\b(?:volume\s+down|decrease\s+volume|lower\s+volume|softer|turn\s+(?:it\s+)?down)\b", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "volume_down"}, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:restart|replay|start\s+over)(?:\s+(?:the|this|current)?\s*video)?$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "restart"}, confidence=1.0, raw_text=raw)
        if re.match(r"^(?:forward|fast\s+forward|skip\s+forward|skip|next)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "forward"}, confidence=1.0, raw_text=raw)
        if re.match(r"^(?:rewind|backward|skip\s+back|back\s+10\s+seconds?|previous)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "rewind"}, confidence=1.0, raw_text=raw)

        if re.match(r"^(?:go\s+back|back\s+page|navigate\s+back|previous\s+page)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "browser_back"}, confidence=1.0, raw_text=raw)
        if re.match(r"^(?:go\s+forward|forward\s+page|navigate\s+forward|next\s+page)$", lower):
            return Intent(action=Action.MEDIA_CONTROL, parameters={"command": "browser_forward"}, confidence=1.0, raw_text=raw)

        # ─── 6. Window Management (Minimize / Maximize) ────────────────────
        m = re.match(r"^(?:minimize|min)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MINIMIZE, target=target.strip(), confidence=1.0, raw_text=raw)

        m = re.match(r"^(?:maximize|max)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MAXIMIZE, target=target.strip(), confidence=1.0, raw_text=raw)

        # ─── 7. Semantic & Fuzzy Verb: Open App Patterns ───────────────────
        # Matches: 'open chrome', 'pull up chrome', 'fire up notepad', 'bring up vscode', 'pop open calc'
        open_intent = self._match_verb_target(lower, raw, self._sorted_open_verbs, Action.OPEN_APP)
        if open_intent:
            return open_intent

        # ─── 8. Semantic & Fuzzy Verb: Close App Patterns ──────────────────
        # Matches: 'close notepad', 'kill chrome', 'shut down vs code', 'notepad close'
        if lower.endswith(" close") or lower.endswith(" quit") or lower.endswith(" exit") or lower.endswith(" kill"):
            target = re.sub(r"\s+(?:close|quit|exit|kill)$", "", lower).strip()
            resolved_target, conf = self._resolve_target_app(target)
            if resolved_target:
                return Intent(action=Action.CLOSE_APP, target=resolved_target, confidence=conf, raw_text=raw)

        close_intent = self._match_verb_target(lower, raw, self._sorted_close_verbs, Action.CLOSE_APP)
        if close_intent:
            return close_intent

        # ─── 9. Semantic & Fuzzy Verb: Typing / Dictation ─────────────────
        for verb in self._sorted_type_verbs:
            if lower.startswith(verb + " "):
                text_to_type = raw[len(verb):].strip()
                # Strip trailing location phrases like "in the text box"
                text_to_type = _LOCATION_SUFFIX_RE.sub("", text_to_type).strip()
                if text_to_type:
                    return Intent(action=Action.TYPE_TEXT, parameters={"text": text_to_type}, confidence=1.0, raw_text=raw)

        # ─── 9.5 Reordered location-first phrasing ───────────────────────
        # "in the text box write hello world", "in the prompt box type my name"
        loc_prefix_match = _LOCATION_PREFIX_RE.match(lower)
        if loc_prefix_match:
            remainder = raw[loc_prefix_match.end():].strip()
            remainder_lower = remainder.lower()
            for verb in self._sorted_type_verbs:
                if remainder_lower.startswith(verb + " "):
                    text_to_type = remainder[len(verb):].strip()
                    if text_to_type:
                        return Intent(action=Action.TYPE_TEXT, parameters={"text": text_to_type}, confidence=1.0, raw_text=raw)


        # ─── 10. Navigation & Search ──────────────────────────────────────
        for verb in self._sorted_nav_verbs:
            if lower.startswith(verb + " "):
                target_url = self._format_url(raw[len(verb):].strip())
                return Intent(action=Action.NAVIGATE, target=target_url, parameters={"url": target_url}, confidence=1.0, raw_text=raw)

        for verb in self._sorted_search_verbs:
            if lower.startswith(verb + " "):
                query = raw[len(verb):].strip()
                url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
                return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url, "query": query}, confidence=1.0, raw_text=raw)

        url_match = re.match(
            r"^(?:open\s+)?(https?://\S+|www\.\S+|[\w-]+\.(?:com|org|net|io|edu|gov|co|in|ai)(?:/\S*)?)$",
            lower
        )
        if url_match:
            url = self._format_url(url_match.group(1).strip())
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url}, confidence=1.0, raw_text=raw)

        # ─── 11. Standalone App Name ──────────────────────────────────────
        resolved_app, conf = self._resolve_target_app(lower.strip())
        if resolved_app and conf >= 0.80:
            return Intent(action=Action.OPEN_APP, target=resolved_app, confidence=conf, raw_text=raw)

        # ─── 12. Fallback / Unrecognized ──────────────────────────────────
        return Intent(action=Action.UNKNOWN, target=raw, confidence=0.0, raw_text=raw)

    def _match_verb_target(
        self,
        lower: str,
        raw: str,
        sorted_verbs: list[str],
        action: Action,
    ) -> Intent | None:
        """Extract canonical or fuzzy verb + target and calculate combined confidence."""
        # 1. Exact verb prefix match
        for verb in sorted_verbs:
            if lower.startswith(verb + " ") or lower == verb:
                target_str = lower[len(verb):].strip()
                if not target_str and action == Action.CLOSE_APP:
                    return Intent(action=Action.CLOSE_APP, target="", confidence=1.0, raw_text=raw)

                # Skip complex query markers (e.g. 'open youtube and search video of java') -> send to planner
                complex_markers = ("youtube", "google", "video", " on ", " about ", " for ", " of ", " song ", " music ")
                if any(marker in target_str for marker in complex_markers):
                    return None

                resolved_target, target_conf = self._resolve_target_app(target_str)
                if resolved_target:
                    return Intent(
                        action=action,
                        target=resolved_target,
                        confidence=round(1.0 * target_conf, 2),
                        raw_text=raw,
                    )
                elif target_str:
                    # Allow unknown raw app name with slightly lower confidence
                    return Intent(
                        action=action,
                        target=target_str,
                        confidence=0.75,
                        raw_text=raw,
                    )

        # 2. Fuzzy verb prefix match (handles typos in verbs like 'opne', 'lanch', 'pul up', 'fireup')
        words = lower.split()
        if len(words) >= 2:
            leading_phrase = words[0]
            for verb in sorted_verbs:
                sim = difflib.SequenceMatcher(None, leading_phrase, verb).ratio()
                if sim >= 0.82:
                    target_str = " ".join(words[1:])
                    resolved_target, target_conf = self._resolve_target_app(target_str)
                    if resolved_target:
                        conf = round(sim * target_conf, 2)
                        return Intent(
                            action=action,
                            target=resolved_target,
                            confidence=conf,
                            raw_text=raw,
                        )

        return None

    def _resolve_target_app(self, raw_app: str) -> tuple[str | None, float]:
        """Resolve app name using exact lookup, phonetic alias, or fuzzy string similarity.

        Returns:
            (canonical_target_name, confidence_score)
        """
        cleaned = raw_app.strip().lower()
        if not cleaned:
            return None, 0.0

        # Exact alias match
        if cleaned in self._known_app_aliases:
            return cleaned, 1.0

        # Fuzzy string similarity matching
        matches = difflib.get_close_matches(cleaned, self._known_app_aliases, n=1, cutoff=0.70)
        if matches:
            best_match = matches[0]
            sim = difflib.SequenceMatcher(None, cleaned, best_match).ratio()
            confidence = round(0.70 + (0.25 * sim), 2)
            return best_match, confidence

        return None, 0.0

    @staticmethod
    def _format_url(url_str: str) -> str:
        """Normalize spoken or typed URL string."""
        url = url_str.replace(" dot ", ".").replace(" ", "")
        url = re.sub(r"\s*\.\s*", ".", url)
        return url
