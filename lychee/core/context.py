"""Session Context — tracks active desktop applications, platforms, and conversation state.

Enables multi-turn conversational continuity (e.g., following up a YouTube search
with 'play the 2nd video' or 'scroll down' without treating it as an isolated command).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)


@dataclass
class SessionContext:
    """Maintains active state across interactive commands in the session."""

    active_app: str = ""                # Currently active app (e.g. "chrome", "notepad", "vscode")
    current_platform: str = "desktop"   # "youtube", "google", "text_editor", "desktop"
    last_query: str = ""                # Most recent search query
    last_intents: list[Intent] = field(default_factory=list)
    history: list[str] = field(default_factory=list)

    def update(self, intent: Intent) -> None:
        """Update context based on an executed intent."""
        self.last_intents.append(intent)
        if len(self.last_intents) > 10:
            self.last_intents.pop(0)

        if intent.action == Action.OPEN_APP:
            self.active_app = intent.target.lower()
            if self.active_app in ("chrome", "edge", "browser"):
                self.current_platform = "browser"
            elif self.active_app in ("notepad", "vscode", "word"):
                self.current_platform = "text_editor"

        elif intent.action == Action.NAVIGATE:
            self.active_app = "chrome"
            url = intent.parameters.get("url", intent.target).lower()
            if "youtube.com" in url:
                self.current_platform = "youtube"
            elif "google.com" in url:
                self.current_platform = "google"
            else:
                self.current_platform = "browser"

            query = intent.parameters.get("query", "")
            if query:
                self.last_query = query

        elif intent.action == Action.TYPE_TEXT:
            if not self.active_app or self.active_app in ("notepad", "vscode", "word"):
                self.current_platform = "text_editor"
                if not self.active_app:
                    self.active_app = (intent.target.lower() if intent.target else "notepad")

        elif intent.action == Action.CLOSE_APP:
            target = intent.target.lower() if intent.target else ""
            if not target or target == self.active_app:
                self.active_app = ""
                self.current_platform = "desktop"

    def is_text_editor_active(self) -> bool:
        """True if Notepad, VSCode, or any text editor is currently active."""
        return self.active_app in ("notepad", "vscode", "word") or self.current_platform == "text_editor"

    def is_browser_active(self) -> bool:
        return self.active_app in ("chrome", "edge", "browser") or self.current_platform in ("youtube", "google", "browser")

    def is_youtube_active(self) -> bool:
        return self.current_platform == "youtube"

    def is_google_active(self) -> bool:
        return self.current_platform == "google"

    def get_summary(self) -> str:
        """Get a concise string description of the current desktop context for LLM planning."""
        last_action_desc = f"{self.last_intents[-1].action.value} ({self.last_intents[-1].target or ''})" if self.last_intents else "none"
        return f"active_app={self.active_app or 'none'}, platform={self.current_platform}, last_action={last_action_desc}"
