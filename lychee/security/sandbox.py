"""Security Sandbox — content-based safety enforcement for desktop actions.

Scans intent payloads to prevent destructive commands and unsafe URL navigations
without restricting application launch permissions.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
from typing import Any

from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)

# Destructive command patterns for typed text (case-insensitive substrings)
_DESTRUCTIVE_COMMAND_PATTERNS = (
    "format ",
    "diskpart",
    "del /f",
    "del /s /q",
    "del /q /s",
    "rd /s /q",
    "rd /q /s",
    "rm -rf",
    "-enc ",
    "-encodedcommand",
    "reg delete",
    "bcdedit",
    "vssadmin delete",
)

# Regex matching IPv4 address as host or standalone
_IP_ADDRESS_PATTERN = re.compile(
    r"^(?:https?://)?(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/.*)?$",
    re.IGNORECASE,
)


class ActionSandbox:
    """Evaluates action safety based on content analysis."""

    def is_safe(self, intent: Intent) -> tuple[bool, str]:
        """Check if an intent is safe to execute.

        Args:
            intent: The parsed Intent to check.

        Returns:
            (is_safe, reason_if_blocked)
        """
        if intent.action == Action.TYPE_TEXT:
            return self._check_type_text(intent)
        elif intent.action == Action.NAVIGATE:
            return self._check_navigate(intent)

        # All other actions are safe by default
        return True, ""

    def _check_type_text(self, intent: Intent) -> tuple[bool, str]:
        """Scan typed text content for destructive patterns."""
        # Collect all text content from parameters and target
        text_parts: list[str] = []
        if intent.target:
            text_parts.append(intent.target)

        for val in intent.parameters.values():
            if isinstance(val, str):
                text_parts.append(val)

        full_text = " ".join(text_parts).lower()

        for pattern in _DESTRUCTIVE_COMMAND_PATTERNS:
            if pattern in full_text:
                msg = f"blocked: destructive command pattern detected in typed text ({pattern.strip()!r})"
                logger.warning("🛡️ Security Sandbox: %s", msg)
                return False, "blocked: destructive command pattern detected in typed text"

        return True, ""

    def _check_navigate(self, intent: Intent) -> tuple[bool, str]:
        """Scan navigation target URLs for dangerous schemes or bare IP addresses."""
        raw_url = intent.parameters.get("url", intent.target).strip()
        if not raw_url:
            return True, ""

        lower_url = raw_url.lower()

        # Block dangerous schemes
        if lower_url.startswith("javascript:"):
            msg = "blocked: javascript: URI scheme is not permitted"
            logger.warning("🛡️ Security Sandbox: %s", msg)
            return False, msg

        if lower_url.startswith("file://") or lower_url.startswith("file:"):
            msg = "blocked: file:// URI scheme is not permitted"
            logger.warning("🛡️ Security Sandbox: %s", msg)
            return False, msg

        # Parse host
        parsed = urllib.parse.urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
        host = (parsed.hostname or parsed.netloc or "").split(":")[0]

        # Block bare IP address hostnames
        if self._is_bare_ip(host) or _IP_ADDRESS_PATTERN.match(raw_url):
            msg = "blocked: navigation to bare IP address is not permitted"
            logger.warning("🛡️ Security Sandbox: %s", msg)
            return False, msg

        return True, ""

    @staticmethod
    def _is_bare_ip(host: str) -> bool:
        """Check if hostname consists solely of a numeric IPv4 address."""
        if not host:
            return False
        parts = host.split(".")
        if len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
            return True
        return False
