"""Rule-based Intent Parser with Compound Command Splitting.

Transforms natural language input (spoken or typed) into one or more structured
Intent objects. Handles compound sentences (e.g., 'open chrome and go to youtube.com'),
flexible phrasing, standalone app names, and action verbs.
"""

from __future__ import annotations

import re
from typing import Any

from lychee.executor.app_registry import _ALIAS_MAP, list_apps
from lychee.parser.intent import Action, Intent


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
        # Replace sequence connectors with a standard delimiter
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

        # ─── 2. Window Management (Minimize / Maximize) ────────────────────
        m = re.match(r"^(?:minimize|min)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MINIMIZE, target=target.strip(), raw_text=raw)

        m = re.match(r"^(?:maximize|max)(?:\s+(?:the\s+)?(.+))?$", lower)
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.MAXIMIZE, target=target.strip(), raw_text=raw)

        # ─── 3. Close App Patterns ─────────────────────────────────────────
        # 'close notepad', 'kill chrome', 'exit vs code', 'shut down explorer'
        m = re.match(
            r"^(?:close|quit|exit|kill|terminate|shut\s*down|shut|stop)(?:\s+(?:the\s+)?(.+))?$",
            lower
        )
        if m:
            target = m.group(1) or ""
            return Intent(action=Action.CLOSE_APP, target=target.strip(), raw_text=raw)

        # 'notepad close', 'chrome kill' (app name first)
        m = re.match(r"^(.+)\s+(?:close|quit|exit|kill)$", lower)
        if m:
            target = m.group(1).strip()
            return Intent(action=Action.CLOSE_APP, target=target, raw_text=raw)

        # ─── 4. Navigation & Search ───────────────────────────────────────
        # 'go to youtube.com', 'navigate to google.com', 'visit reddit.com'
        m = re.match(r"^(?:go\s+to|goto|navigate\s+to|navigate|visit|browse\s+to)\s+(.+)$", lower)
        if m:
            url = self._format_url(m.group(1).strip())
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url}, raw_text=raw)

        # 'search for weather today', 'google python tutorial', 'search cars'
        m = re.match(r"^(?:search\s+for|search|google\s+search|google|find)\s+(.+)$", lower)
        if m:
            query = m.group(1).strip()
            url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url, "query": query}, raw_text=raw)

        # Direct domain or URL (e.g. 'youtube.com' or 'open youtube.com')
        url_match = re.match(
            r"^(?:open\s+)?(https?://\S+|www\.\S+|[\w-]+\.(?:com|org|net|io|edu|gov|co|in|ai)(?:/\S*)?)$",
            lower
        )
        if url_match:
            url = self._format_url(url_match.group(1).strip())
            return Intent(action=Action.NAVIGATE, target=url, parameters={"url": url}, raw_text=raw)

        # ─── 5. Typing / Writing Text ─────────────────────────────────────
        # 'type hello world', 'write test message', 'enter 1234'
        m = re.match(r"^(?:type|write|enter|input|say)\s+(.+)$", lower)
        if m:
            text_to_type = m.group(1).strip()
            return Intent(action=Action.TYPE_TEXT, parameters={"text": text_to_type}, raw_text=raw)

        # ─── 6. Open App Patterns ──────────────────────────────────────────
        # 'open chrome', 'launch notepad', 'start vs code', 'run calculator'
        m = re.match(r"^(?:open|launch|start|run|open\s+up|start\s+up|please\s+open)\s+(.+)$", lower)
        if m:
            target = m.group(1).strip()
            # If target looks like a complex goal (contains 'youtube', 'google', 'video', or ' on '), don't treat as single app
            complex_markers = ("youtube", "google", "video", " on ", " about ", " for ", " of ", " song ", " music ")
            if not any(marker in target for marker in complex_markers):
                return Intent(action=Action.OPEN_APP, target=target, raw_text=raw)

        # ─── 7. Standalone App Name (Default to OPEN_APP) ───────────────────
        # If user simply says 'notepad', 'calculator', 'chrome', 'vscode', etc.
        cleaned_target = lower.strip()
        if cleaned_target in self._known_app_aliases:
            return Intent(action=Action.OPEN_APP, target=cleaned_target, raw_text=raw)

        # ─── 8. Fallback / Unrecognized ────────────────────────────────────
        return Intent(action=Action.UNKNOWN, target=raw, raw_text=raw)

    @staticmethod
    def _format_url(url_str: str) -> str:
        """Normalize spoken or typed URL string."""
        url = url_str.replace(" dot ", ".").replace(" ", "")
        url = re.sub(r"\s*\.\s*", ".", url)
        return url
