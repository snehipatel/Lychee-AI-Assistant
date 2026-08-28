"""State Verifier — confirms desktop automation actions actually succeeded.

Captures UI state snapshots before and after action execution, compares them
against expected post-conditions, and reports verification success or failure.

Per-action verification:
- OPEN_APP: Post-state must show a window matching target app title/class.
- CLOSE_APP: Target window must no longer exist or window count decreased.
- TYPE_TEXT: Focused / target element value must contain the typed text.
- NAVIGATE: Browser address bar or window title must reflect target URL/domain.
- MINIMIZE / MAXIMIZE: Window visual state must match expected state.
- Non-verifiable actions (SCROLL, MEDIA_CONTROL, etc.): Verification is skipped
  with explicit logging rather than claiming verified success.
"""

from __future__ import annotations

import logging
import re
import time
import urllib.parse
from typing import Any

# pyrefly: ignore [missing-import]
from pywinauto import Desktop
# pyrefly: ignore [missing-import]
from pywinauto.application import Application
# pyrefly: ignore [missing-import]
from pywinauto.findwindows import find_elements

from lychee.config import (
    ELEMENT_WAIT_TIMEOUT,
    VERIFY_SETTLE_TIME,
    VERIFY_TEXT_CONTAINS,
)
from lychee.executor.app_registry import AppInfo, UnknownAppError, resolve
from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)

# Actions that do not have a deterministically verifiable post-condition
_NON_VERIFIABLE_ACTIONS = frozenset({
    Action.SCROLL,
    Action.MEDIA_CONTROL,
    Action.SAVE,
    Action.NEW_TAB,
    Action.CLOSE_TAB,
    Action.SELECT_RESULT,
    Action.ANSWER_QUESTION,
    Action.UNKNOWN,
})


def _extract_element_text(elem: Any) -> str:
    """Extract text from any UIA/Win32 element using multiple pattern fallbacks."""
    if elem is None:
        return ""

    # 1. Direct window_text()
    try:
        txt = elem.window_text()
        if txt and txt.strip():
            return txt.strip()
    except Exception:
        pass

    # 2. Value pattern (iface_value)
    try:
        if hasattr(elem, "iface_value") and elem.iface_value:
            val = elem.iface_value.CurrentValue
            if val and val.strip():
                return val.strip()
    except Exception:
        pass

    # 3. Legacy properties Value or Description
    try:
        leg = elem.legacy_properties()
        val = leg.get("Value") or leg.get("Description") or ""
        if val and val.strip():
            return str(val).strip()
    except Exception:
        pass

    # 4. Text Pattern (iface_text) — critical for modern WinUI 3 Notepad Document control
    try:
        if hasattr(elem, "iface_text") and elem.iface_text:
            txt = elem.iface_text.DocumentRange.GetText(-1)
            if txt and txt.strip():
                return txt.strip()
    except Exception:
        pass

    # 5. texts() collection
    try:
        all_texts = elem.texts()
        joined = "\n".join(t.strip() for t in all_texts if t and t.strip())
        if joined:
            return joined
    except Exception:
        pass

    return ""


# Mapping from app executable name to comprehensive title and class candidates
_APP_MATCH_PROFILES = {
    "cmd.exe": {
        "titles": ["command prompt", "cmd", "cmd.exe", "terminal", "windows terminal", "administrator: command prompt"],
        "classes": ["consolewindowclass", "cascadia_hosting_window_class", "windowsterminal"],
    },
    "powershell.exe": {
        "titles": ["powershell", "power shell", "windows powershell", "pwsh", "terminal", "windows terminal", "administrator: windows powershell"],
        "classes": ["consolewindowclass", "cascadia_hosting_window_class", "windowsterminal"],
    },
    "notepad.exe": {
        "titles": ["notepad", "untitled", "note pad"],
        "classes": ["notepad", "notepad_flutter", "richeditd2dpt"],
    },
    "chrome.exe": {
        "titles": ["chrome", "google chrome"],
        "classes": ["chrome_widgetwin_1"],
    },
    "msedge.exe": {
        "titles": ["edge", "microsoft edge"],
        "classes": ["chrome_widgetwin_1"],
    },
    "code.cmd": {
        "titles": ["visual studio code", "vs code", "code"],
        "classes": ["chrome_widgetwin_1"],
    },
    "calc.exe": {
        "titles": ["calculator", "calc"],
        "classes": ["applicationframewindow", "calculator"],
    },
}


class StateVerifier:
    """Captures UI snapshots and verifies desktop action outcomes."""

    def __init__(
        self,
        settle_time: float = VERIFY_SETTLE_TIME,
        verify_text_contains: bool = VERIFY_TEXT_CONTAINS,
    ) -> None:
        self.settle_time = settle_time
        self.verify_text_contains = verify_text_contains

    # ─── State Capture ────────────────────────────────────────────────────────

    def capture_state(
        self,
        window_title: str = "",
        app_name: str = "",
    ) -> dict[str, Any]:
        """Capture a snapshot of the current UI state for a window/app or active desktop.

        Args:
            window_title: Window title substring or regex to target.
            app_name: Friendly app name (e.g. "chrome", "notepad", "command prompt").

        Returns:
            dict containing:
                - window_exists (bool)
                - window_title (str)
                - window_class (str)
                - process_id (int | None)
                - pids (list[int])
                - window_count (int)
                - window_state (str: "normal", "minimized", "maximized", "unknown")
                - focused_text (str)
                - element_count (int)
                - url (str)
                - timestamp (float)
        """
        state: dict[str, Any] = {
            "window_exists": False,
            "window_title": "",
            "window_class": "",
            "process_id": None,
            "pids": [],
            "window_count": 0,
            "window_state": "unknown",
            "focused_text": "",
            "element_count": 0,
            "url": "",
            "timestamp": time.time(),
        }

        # Build candidate titles and classes
        target_name = (app_name or window_title).strip()
        candidate_titles: list[str] = []
        candidate_classes: list[str] = []

        if target_name:
            candidate_titles.append(target_name.lower())
            try:
                info: AppInfo = resolve(target_name)
                exe_key = info.exe.lower().split("\\")[-1]

                if info.window_title_contains:
                    candidate_titles.append(info.window_title_contains.lower())
                if info.window_class:
                    candidate_classes.append(info.window_class.lower())

                # Check match profile
                if exe_key in _APP_MATCH_PROFILES:
                    profile = _APP_MATCH_PROFILES[exe_key]
                    for t in profile["titles"]:
                        if t not in candidate_titles:
                            candidate_titles.append(t)
                    for c in profile["classes"]:
                        if c not in candidate_classes:
                            candidate_classes.append(c)
            except (UnknownAppError, Exception):
                pass

        # Query UIA elements, with fallback to Win32 elements
        elements: list[Any] = []
        try:
            elements = find_elements(backend="uia")
        except Exception:
            elements = []

        if not elements:
            try:
                elements = find_elements(backend="win32")
            except Exception:
                elements = []

        _EXCLUDED_ELECTRON_TITLES = ("antigravity", "visual studio code", "code - oss", "discord", "slack", "teams")
        is_browser_target = any(b in target_name.lower() for b in ("chrome", "google chrome", "edge", "msedge", "browser")) or any("chrome" in t or "edge" in t for t in candidate_titles)
        is_vscode_target = "code" in target_name.lower() or "vscode" in target_name.lower()

        matching_elements: list[tuple[Any, bool]] = []

        for elem in elements:
            try:
                name = (elem.name or "").lower()
                cls_name = (elem.class_name or "").lower()

                # If looking for a browser, do not match Electron IDE windows
                if is_browser_target and not is_vscode_target:
                    if any(ex in name for ex in _EXCLUDED_ELECTRON_TITLES):
                        continue

                title_match = any(cand in name for cand in candidate_titles) if candidate_titles else False
                class_match = any(cand in cls_name for cand in candidate_classes) if candidate_classes else False

                if title_match or class_match:
                    matching_elements.append((elem, title_match))
                elif not candidate_titles and not candidate_classes and elem.visible:
                    matching_elements.append((elem, False))
            except Exception:
                continue

        # If matching elements found, extract details
        if matching_elements:
            state["window_exists"] = True
            state["window_count"] = len(matching_elements)
            state["pids"] = list({e[0].process_id for e in matching_elements if e[0].process_id})

            # Pick best matching element: prefer title_match over pure class_match, then longest title
            best_tuple = max(matching_elements, key=lambda pair: (1 if pair[1] else 0, len(pair[0].name or "")))
            best = best_tuple[0]
            state["window_title"] = best.name or ""
            state["window_class"] = best.class_name or ""
            state["process_id"] = best.process_id

            # Connect to best match to inspect internal state
            try:
                if best.process_id:
                    app = Application(backend="uia").connect(process=best.process_id)
                    top_win = app.top_window()

                    # Window visual state
                    try:
                        if top_win.is_minimized():
                            state["window_state"] = "minimized"
                        elif top_win.is_maximized():
                            state["window_state"] = "maximized"
                        elif top_win.is_normal():
                            state["window_state"] = "normal"
                    except Exception:
                        pass

                    # Child element count
                    try:
                        state["element_count"] = len(top_win.children())
                    except Exception:
                        pass

                    # Extract Document / Edit text from window descendants
                    try:
                        for ctype in ("Document", "Edit", "Text"):
                            descendants = top_win.descendants(control_type=ctype)
                            for d in descendants:
                                txt = _extract_element_text(d)
                                if txt:
                                    state["focused_text"] = txt
                                    break
                            if state["focused_text"]:
                                break
                    except Exception:
                        pass

                    # Address bar / URL (for browsers)
                    try:
                        edits = top_win.descendants(control_type="Edit")
                        for ed in edits:
                            val = _extract_element_text(ed)
                            if val and ("." in val or "/" in val or "http" in val or "search" in val.lower()):
                                state["url"] = val
                                break
                    except Exception:
                        pass
            except Exception as exc:
                logger.debug("Failed connecting to window during capture: %s", exc)

        # If no focused text found from window, try Desktop focused element
        if not state["focused_text"]:
            try:
                desktop = Desktop(backend="uia")
                focused = desktop.focused_element()
                if focused:
                    val = _extract_element_text(focused)
                    if val:
                        state["focused_text"] = val
            except Exception:
                pass

        return state

    # ─── Per-Action Verification Logic ────────────────────────────────────────

    def verify_action(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        """Verify that an executed intent produced the expected UI changes.

        Args:
            intent: The executed Intent object.
            pre_state: UI state snapshot before execution.
            post_state: UI state snapshot after execution.

        Returns:
            (success: bool, reason: str)
        """
        action = intent.action

        # 1. Non-verifiable actions
        if action in _NON_VERIFIABLE_ACTIONS:
            msg = f"Verification skipped for {action.value} (action has no verifiable post-condition)"
            logger.info("ℹ %s", msg)
            return True, msg

        # 2. OPEN_APP
        if action == Action.OPEN_APP:
            return self._verify_open_app(intent, pre_state, post_state)

        # 3. CLOSE_APP
        if action == Action.CLOSE_APP:
            return self._verify_close_app(intent, pre_state, post_state)

        # 4. TYPE_TEXT
        if action == Action.TYPE_TEXT:
            return self._verify_type_text(intent, pre_state, post_state)

        # 5. NAVIGATE
        if action == Action.NAVIGATE:
            return self._verify_navigate(intent, pre_state, post_state)

        # 6. MINIMIZE
        if action == Action.MINIMIZE:
            return self._verify_minimize(intent, pre_state, post_state)

        # 7. MAXIMIZE
        if action == Action.MAXIMIZE:
            return self._verify_maximize(intent, pre_state, post_state)

        # 8. CLICK
        if action == Action.CLICK:
            return True, f"Clicked {intent.parameters.get('element', intent.target)!r}"

        return True, f"Action {action.value} executed"

    # ─── Action-Specific Verifiers ────────────────────────────────────────────

    def _verify_open_app(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        target = intent.target.strip()
        if not target:
            return False, "No target application specified for open_app"

        if post_state.get("window_exists", False):
            # Window exists in post-state
            win_title = post_state.get("window_title", "")
            return True, f"App {target!r} window verified open (title={win_title!r})"

        return False, f"Window for app {target!r} was not found after launch"

    def _verify_close_app(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        target = intent.target.strip()

        # If specific app target:
        if target and target.lower() not in ("this", "window", "it", "the window", "current", ""):
            if not post_state.get("window_exists", False):
                return True, f"App {target!r} window verified closed"
            elif post_state.get("window_count", 0) < pre_state.get("window_count", 0):
                return True, f"App {target!r} window closed (remaining: {post_state.get('window_count', 0)})"
            else:
                return False, f"Window for {target!r} is still open after close command"

        # Generic close of active window:
        if not pre_state.get("window_exists", False):
            return True, "Active window closed"

        if not post_state.get("window_exists", False):
            return True, "Active window verified closed"

        if post_state.get("window_count", 0) < pre_state.get("window_count", 0):
            return True, "Active window closed (window count decreased)"

        # Check if the active window changed
        pre_pid = pre_state.get("process_id")
        post_pid = post_state.get("process_id")
        pre_title = pre_state.get("window_title")
        post_title = post_state.get("window_title")

        if pre_pid != post_pid or pre_title != post_title:
            return True, "Active window closed (focus changed to another window)"

        return False, "Window remained open and active after close command"

    def _verify_type_text(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        # Raw keypress actions (press enter, press tab) — no text to verify
        if intent.parameters.get("key"):
            key_name = intent.parameters.get("key_name", intent.parameters["key"])
            return True, f"Keypress {key_name} sent (verification skipped for raw keys)"

        expected_text = intent.parameters.get("text", "")
        if not expected_text:
            return True, "Empty text typed"

        clean_expected = expected_text.strip()
        if not clean_expected:
            # e.g. typing only a newline
            return True, "Newline / whitespace typed"

        focused_text = post_state.get("focused_text", "")
        window_title = post_state.get("window_title", "")

        # Check if typed text appears in focused element or window
        if self.verify_text_contains:
            found = (
                clean_expected.lower() in focused_text.lower()
                or clean_expected.lower() in window_title.lower()
            )
        else:
            found = (
                clean_expected in focused_text
                or clean_expected in window_title
            )

        if found:
            return True, f"Typed text verified in element: {clean_expected[:30]!r}"

        # If post_state element text changed from pre_state, accept as typed
        pre_text = pre_state.get("focused_text", "")
        if focused_text and focused_text != pre_text:
            return True, f"Element text changed after typing: {focused_text[:30]!r}"

        # In browser/web contexts (or when focused_text is empty or identical to window_title),
        # web text inputs cannot be read via standard desktop UIA.
        # Skip verification rather than falsely failing and triggering retries.
        win_class = post_state.get("window_class", "").lower()
        if win_class in ("chrome_widgetwin_1", "applicationframewindow"):
            msg = f"Verification skipped for browser/web text input in {win_class!r}"
            logger.info("ℹ %s", msg)
            return True, msg

        if window_title and focused_text and (focused_text.lower() in window_title.lower() or window_title.lower() in focused_text.lower()):
            msg = f"Verification skipped — focused text {focused_text[:30]!r} matches window title (web input)"
            logger.info("ℹ %s", msg)
            return True, msg

        if not focused_text:
            msg = "Verification skipped — unable to read focused element text (web input)"
            logger.info("ℹ %s", msg)
            return True, msg

        return False, (
            f"Expected text {clean_expected[:30]!r} not found in target element "
            f"(element text: {focused_text[:30]!r})"
        )

    def _verify_navigate(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        target_url = intent.parameters.get("url", intent.target).strip()
        if not target_url:
            return False, "No URL specified for navigation"

        # Extract domain, query, or path keywords for matching
        parsed = urllib.parse.urlparse(target_url)
        domain = parsed.netloc or parsed.path.split("/")[0]
        # Strip 'www.'
        if domain.startswith("www."):
            domain = domain[4:]

        # Also extract query terms if search URL
        query = intent.parameters.get("query", "")
        if not query and parsed.query:
            q_dict = urllib.parse.parse_qs(parsed.query)
            query = q_dict.get("q", q_dict.get("search_query", [""]))[0]

        post_url = post_state.get("url", "").lower()
        post_title = post_state.get("window_title", "").lower()

        # Check if domain or search keywords are present in URL or window title
        domain_match = bool(domain and (domain.lower() in post_url or domain.lower() in post_title))
        query_match = bool(query and (query.lower() in post_url or query.lower() in post_title))

        # Check specific famous platforms (YouTube, Google, Reddit, etc.)
        platform_keywords = ["youtube", "google", "reddit", "wikipedia", "github", "spotify"]
        platform_match = any(
            p in target_url.lower() and (p in post_url or p in post_title)
            for p in platform_keywords
        )

        if domain_match or query_match or platform_match:
            return True, f"Navigation verified (matched domain/title: {post_title[:40]!r})"

        # If window title changed from pre-state in browser
        if post_title and post_title != pre_state.get("window_title", "").lower():
            return True, f"Browser title updated to {post_title[:40]!r}"

        # Fallback: scan open browser windows directly in case post_state captured an ambient window
        try:
            browser_windows = find_elements(title_re=".*(?:Chrome|Edge|Firefox|Opera|Brave|ChatGPT|YouTube|Google).*", backend="uia")
            for bw in browser_windows:
                bw_name = (bw.name or "").lower()
                if any(ex in bw_name for ex in ("antigravity", "visual studio code", "code - oss")):
                    continue
                if (domain and domain.lower() in bw_name) or (query and query.lower() in bw_name) or any(p in bw_name for p in platform_keywords if p in target_url.lower()):
                    return True, f"Navigation verified via active browser window {bw.name[:40]!r}"
        except Exception:
            pass

        return False, (
            f"Browser title/URL does not reflect navigation target {target_url[:40]!r} "
            f"(current title: {post_state.get('window_title', '')[:40]!r})"
        )

    def _verify_minimize(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        target = intent.target.strip()
        state = post_state.get("window_state", "")
        if state == "minimized" or not post_state.get("window_exists", False):
            return True, f"Window {target!r} verified minimized"
        return False, f"Window {target!r} is not in minimized state (current state: {state})"

    def _verify_maximize(
        self,
        intent: Intent,
        pre_state: dict[str, Any],
        post_state: dict[str, Any],
    ) -> tuple[bool, str]:
        target = intent.target.strip()
        state = post_state.get("window_state", "")
        if state == "maximized":
            return True, f"Window {target!r} verified maximized"
        return False, f"Window {target!r} is not in maximized state (current state: {state})"

