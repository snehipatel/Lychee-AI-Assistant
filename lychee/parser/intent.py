"""Intent dataclass — the contract between parser and executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Action(Enum):
    """Actions the executor knows how to perform.

    MVP actions only — add more as needed, but every entry here must have
    a corresponding handler in uia_executor.py.
    """

    OPEN_APP = "open_app"
    CLOSE_APP = "close_app"
    CLICK = "click"
    TYPE_TEXT = "type_text"
    NAVIGATE = "navigate"       # Go to a URL (type + Enter in address bar)
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"
    SAVE = "save"               # Ctrl+S shortcut
    UNKNOWN = "unknown"


@dataclass
class Intent:
    """A single parsed intent representing one atomic action.

    Attributes:
        action: What to do (from the Action enum).
        target: What to do it to — app name, element name, URL, etc.
        parameters: Extra context the executor might need.
            Examples:
                {"text": "hello"}  for TYPE_TEXT
                {"url": "youtube.com"}  for NAVIGATE
                {"key": "ctrl+s"}  for keyboard shortcuts
        confidence: How confident the parser is (1.0 for hardcoded rules).
        raw_text: The original text fragment this intent was parsed from.
    """

    action: Action
    target: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    raw_text: str = ""

    def __str__(self) -> str:
        parts = [f"{self.action.value}"]
        if self.target:
            parts.append(f"target={self.target!r}")
        if self.parameters:
            parts.append(f"params={self.parameters}")
        return f"Intent({', '.join(parts)})"
