"""UIA Executor — performs Windows UI Automation actions.

This is the non-negotiable core of Lychee. Everything else (parser, verifier,
logger) depends on this module working reliably.

MVP scope: open_app, click_element, type_text, find_element.
Target apps: Chrome and Notepad (traditional desktop .exe apps only).

Uses pywinauto's UIA backend (not the older win32 backend) for better
compatibility with modern Windows applications.

Connection strategy: connect by process ID when we launched the app ourselves.
For already-running apps, use find_windows (plural) to handle ambiguity
(Chrome spawns multiple top-level windows for helpers/extensions).
"""

from __future__ import annotations

import logging
import subprocess
import time
from typing import Any

# pyrefly: ignore [missing-import]
from pywinauto import Desktop
# pyrefly: ignore [missing-import]
from pywinauto.application import Application
# pyrefly: ignore [missing-import]
from pywinauto.findwindows import (
    ElementAmbiguousError,
    ElementNotFoundError,
    find_elements,
)
# pyrefly: ignore [missing-import]
from pywinauto.timings import TimeoutError as PywinautoTimeoutError

from lychee.config import (
    ACTION_DELAY,
    APP_LAUNCH_TIMEOUT,
    ELEMENT_WAIT_TIMEOUT,
)
from lychee.executor.app_registry import AppInfo, UnknownAppError, resolve
from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)


class ExecutionError(Exception):
    """Raised when a UIA action fails."""

    def __init__(self, message: str, action: Action | None = None):
        self.action = action
        super().__init__(message)


class UIAExecutor:
    """Executes desktop automation actions via Windows UIA.

    Usage:
        executor = UIAExecutor()
        executor.execute(Intent(Action.OPEN_APP, target="chrome"))
        executor.execute(Intent(Action.TYPE_TEXT, target="chrome",
                                parameters={"text": "hello"}))
    """

    def __init__(self) -> None:
        # Track launched apps: name → Application object
        self._apps: dict[str, Application] = {}
        # Track PIDs of apps we launched ourselves: name → pid
        self._pids: dict[str, int] = {}

    # ─── Public API ───────────────────────────────────────────────────────

    def execute(self, intent: Intent) -> dict[str, Any]:
        """Execute a single intent. Returns a result dict.

        Returns:
            dict with keys:
                - success (bool)
                - action (str)
                - target (str)
                - message (str) — human-readable result/error description
                - duration_ms (float)
        """
        start = time.perf_counter()
        result = {
            "success": False,
            "action": intent.action.value,
            "target": intent.target,
            "message": "",
            "duration_ms": 0.0,
        }

        handler = self._get_handler(intent.action)
        if handler is None:
            result["message"] = f"No handler for action: {intent.action.value}"
            logger.error(result["message"])
            return result

        try:
            message = handler(intent)
            result["success"] = True
            result["message"] = message
            logger.info("✓ %s → %s", intent, message)
        except ExecutionError as exc:
            result["message"] = str(exc)
            logger.error("✗ %s → %s", intent, exc)
        except Exception as exc:
            result["message"] = f"Unexpected error: {exc}"
            logger.exception("✗ %s failed unexpectedly", intent)

        result["duration_ms"] = (time.perf_counter() - start) * 1000
        return result

    # ─── Action Handlers ──────────────────────────────────────────────────

    def open_app(self, intent: Intent) -> str:
        """Launch an application and wait for its window to appear.

        Handles the Chrome multi-process case: when Chrome is already running,
        launching chrome.exe just sends a message to the existing instance
        and the launcher process exits immediately. We detect this and fall
        back to title-based connection.
        """
        app_name = intent.target
        if not app_name:
            raise ExecutionError("No app name provided.", Action.OPEN_APP)

        # Resolve friendly name → executable info
        try:
            info: AppInfo = resolve(app_name)
        except UnknownAppError as exc:
            raise ExecutionError(str(exc), Action.OPEN_APP) from exc

        # Launch the process
        logger.info("Launching %r (%s)...", app_name, info.exe)
        try:
            proc = subprocess.Popen(
                [info.exe],
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError as exc:
            raise ExecutionError(
                f"Executable not found: {info.exe}", Action.OPEN_APP
            ) from exc

        pid = proc.pid
        logger.info("Process started with PID %d, waiting for window...", pid)

        # Wait for the app to settle
        time.sleep(2)

        # Check if the launcher process is still alive.
        # Chrome (and other multi-instance apps) will exit the launcher
        # quickly if an existing instance is running.
        launcher_alive = proc.poll() is None

        if launcher_alive:
            # Process is still running — connect by PID (most reliable)
            try:
                app = Application(backend="uia").connect(
                    process=pid,
                    timeout=APP_LAUNCH_TIMEOUT,
                )
                self._apps[app_name.lower()] = app
                self._pids[app_name.lower()] = pid
                logger.info("Connected to %r via PID %d.", app_name, pid)
                return f"Opened {app_name}"
            except Exception:
                logger.debug(
                    "PID %d connection failed, falling back to title match.", pid
                )

        # Launcher exited (e.g. Chrome delegated to existing instance)
        # or PID connection failed — fall back to title-based connection
        logger.info(
            "Launcher process exited (delegated to existing instance). "
            "Connecting by title..."
        )
        try:
            app = self._connect_by_title(
                info.window_title_contains,
                timeout=APP_LAUNCH_TIMEOUT,
            )
            self._apps[app_name.lower()] = app
            logger.info("Connected to %r via title match.", app_name)
            return f"Opened {app_name}"
        except (PywinautoTimeoutError, ElementNotFoundError) as exc:
            raise ExecutionError(
                f"Launched {app_name} but could not find its window. "
                f"Tried PID {pid} and title {info.window_title_contains!r}.",
                Action.OPEN_APP,
            ) from exc

    def close_app(self, intent: Intent) -> str:
        """Close an application's main window."""
        target = intent.target.strip()
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        # Handle generic targets like 'close', 'close window', 'close it'
        if not target or target.lower() in ("this", "window", "it", "the window", "current"):
            if self._apps:
                # Close the most recently opened app
                last_app_name = list(self._apps.keys())[-1]
                app = self._apps.pop(last_app_name)
                self._pids.pop(last_app_name, None)
                try:
                    app.top_window().close()
                    return f"Closed {last_app_name}"
                except Exception:
                    pass
            # Fallback to closing active foreground window via Alt+F4
            send_keys("%{F4}")
            return "Closed active window"

        app = self._get_app_connection(target)
        try:
            window = app.top_window()
            window.close()
            # Remove from tracked apps
            key = target.lower()
            self._apps.pop(key, None)
            self._pids.pop(key, None)
            return f"Closed {target}"
        except Exception as exc:
            raise ExecutionError(
                f"Failed to close {target}: {exc}",
                Action.CLOSE_APP,
            ) from exc

    def click_element(self, intent: Intent) -> str:
        """Click a UI element by name within the target app's window."""
        element_name = intent.parameters.get("element", intent.target)
        window_title = intent.parameters.get("window", "")

        wrapper = self._find_element(
            window_title=window_title,
            name=element_name,
        )
        wrapper.click_input()
        time.sleep(ACTION_DELAY)
        return f"Clicked {element_name!r}"

    def type_text(self, intent: Intent) -> str:
        """Type text into the focused element or a named element.

        Parameters (from intent.parameters):
            text: The text to type.
            key: Optional raw pywinauto key code to send (e.g. '{ENTER}', '{TAB}').
                 When present, sends this key directly instead of pasting text.
            element: Optional element name to focus before typing.
            window: Optional window title to target.
            press_enter: If True, press Enter after typing (default: False).
        """
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        element_name = intent.parameters.get("element", "")
        window_title = intent.parameters.get("window", intent.target)

        if element_name:
            wrapper = self._find_element(
                window_title=window_title,
                name=element_name,
            )
            wrapper.click_input()
            time.sleep(0.2)

        # Raw keypress mode (e.g. "press enter", "press tab")
        raw_key = intent.parameters.get("key", "")
        if raw_key:
            send_keys(raw_key)
            key_name = intent.parameters.get("key_name", raw_key)
            return f"Pressed {key_name}"

        text = intent.parameters.get("text", "")
        if not text:
            raise ExecutionError("No text provided to type.", Action.TYPE_TEXT)

        press_enter = intent.parameters.get("press_enter", False)

        # Use clipboard paste for fast, 100% accurate text entry without pywinauto key corruption
        import pyperclip

        pyperclip.copy(text)
        send_keys("^v")
        time.sleep(0.1)

        if press_enter:
            time.sleep(0.1)
            send_keys("{ENTER}")

        action_desc = f"Typed {text!r}"
        if press_enter:
            action_desc += " + Enter"
        return action_desc

    def navigate(self, intent: Intent) -> str:
        """Navigate to a URL in a browser.

        This is a compound convenience action:
        1. Focus the address bar (Ctrl+L)
        2. Type the URL
        3. Press Enter
        """
        url = intent.parameters.get("url", intent.target)
        if not url:
            raise ExecutionError("No URL provided.", Action.NAVIGATE)

        # Ensure we have a browser connection
        app = self._get_app_connection_any_browser()

        import pyperclip
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        # Focus address bar via keyboard shortcut (works in all browsers)
        window = app.top_window()
        window.set_focus()
        time.sleep(0.25)

        send_keys("^l")  # Ctrl+L = focus address bar
        time.sleep(0.2)

        # Clear existing content and paste URL via clipboard
        # This completely avoids pywinauto's send_keys '+' (which means Shift) corrupting spaces
        pyperclip.copy(url)
        send_keys("^v")  # Paste URL
        time.sleep(0.2)

        send_keys("{ENTER}")

        return f"Navigated to {url}"

    def minimize_window(self, intent: Intent) -> str:
        """Minimize the target app's window."""
        app = self._get_app_connection(intent.target)
        window = app.top_window()
        window.minimize()
        return f"Minimized {intent.target}"

    def maximize_window(self, intent: Intent) -> str:
        """Maximize the target app's window."""
        app = self._get_app_connection(intent.target)
        window = app.top_window()
        window.maximize()
        return f"Maximized {intent.target}"

    def save(self, intent: Intent) -> str:
        """Send Ctrl+S to the active window."""
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        if intent.target:
            app = self._get_app_connection(intent.target)
            window = app.top_window()
            window.set_focus()
            time.sleep(0.2)

        send_keys("^s")
        return "Sent Ctrl+S (Save)"

    def scroll_page(self, intent: Intent) -> str:
        """Scroll the active window or page up or down."""
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        direction = intent.parameters.get("direction", "down").lower()
        amount = int(intent.parameters.get("amount", 1))

        if direction == "up":
            for _ in range(amount):
                send_keys("{PGUP}")
                time.sleep(0.1)
            return "Scrolled page up"
        else:
            for _ in range(amount):
                send_keys("{PGDN}")
                time.sleep(0.1)
            return "Scrolled page down"

    def select_search_result(self, intent: Intent) -> str:
        """Click or play the 1st, 2nd, 3rd, etc. video or search result link."""
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys
        # pyrefly: ignore [missing-import]
        import pywinauto.mouse as mouse

        index = int(intent.parameters.get("index", 1))
        target_type = intent.parameters.get("target_type", "video")

        try:
            app = self._get_app_connection_any_browser()
            window = app.top_window()
            window.set_focus()
            time.sleep(0.3)
            rect = window.rectangle()

            # If selecting 3rd or later video, scroll down slightly first
            if index >= 3:
                send_keys("{PGDN}")
                time.sleep(0.3)
                # After scroll, relative position resets
                effective_index = (index - 1) % 2 + 1
            else:
                effective_index = index

            # Video thumbnail / result link coordinate calculation
            # Video thumbnails are in the central-left column of the browser
            target_x = rect.left + int(rect.width() * 0.38)
            base_y = rect.top + int(rect.height() * 0.28)
            spacing_y = int(rect.height() * 0.22)
            target_y = base_y + (effective_index - 1) * spacing_y

            # Clamp coordinates to inside the window
            target_x = max(rect.left + 50, min(rect.right - 50, target_x))
            target_y = max(rect.top + 100, min(rect.bottom - 50, target_y))

            # Direct mouse click on the video thumbnail/title
            mouse.click(coords=(target_x, target_y))
            time.sleep(0.2)

            return f"Playing {target_type} #{index}"
        except Exception as exc:
            # Fallback to keyboard navigation if coordinates fail
            tab_count = 4 + (index - 1) * 2
            send_keys(f"{{TAB {tab_count}}}")
            time.sleep(0.2)
            send_keys("{ENTER}")
            return f"Selected {target_type} #{index}"

    def new_tab(self, intent: Intent) -> str:
        """Open a new tab in the active browser window (Ctrl+T)."""
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        try:
            app = self._get_app_connection_any_browser()
            window = app.top_window()
            window.set_focus()
            time.sleep(0.2)
        except Exception:
            pass

        send_keys("^t")  # Ctrl+T
        return "Opened new tab"

    def close_tab(self, intent: Intent) -> str:
        """Close the active browser tab (Ctrl+W)."""
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        try:
            app = self._get_app_connection_any_browser()
            window = app.top_window()
            window.set_focus()
            time.sleep(0.2)
        except Exception:
            pass

        send_keys("^w")  # Ctrl+W
        return "Closed active tab"

    def media_control(self, intent: Intent) -> str:
        """Control media playback (play/pause, fullscreen, mute, volume, seek).

        Uses a robust browser-finding strategy that works even when Chrome
        was not launched by Lychee:
        1. Try tracked app connection (_get_app_connection_any_browser)
        2. Fall back to Desktop find_elements scanning for browser title text
        """
        # pyrefly: ignore [missing-import]
        from pywinauto.keyboard import send_keys

        cmd = intent.parameters.get("command", "play_pause").lower()
        browser_focused = False

        # Strategy 1: tracked connection
        try:
            app = self._get_app_connection_any_browser()
            window = app.top_window()
            window.set_focus()
            browser_focused = True
        except Exception:
            pass

        # Strategy 2: Desktop scan for any Chrome / Edge / Firefox window
        if not browser_focused:
            try:
                hits = find_elements(
                    title_re=".*(?:Chrome|Edge|Firefox|Opera|Brave).*",
                    backend="uia",
                    visible_only=True,
                )
                if hits:
                    best = max(hits, key=lambda e: len(e.name or ""))
                    app = Application(backend="uia").connect(
                        process=best.process_id
                    )
                    window = app.top_window()
                    window.set_focus()
                    browser_focused = True
                    # Cache for next time
                    self._apps["chrome"] = app
            except Exception:
                pass

        if not browser_focused:
            return "No browser window found — open a browser first."

        time.sleep(0.15)
        # Blur address bar / dismiss popups without clicking on the video
        send_keys("{ESC}")
        time.sleep(0.1)

        if cmd in ("fullscreen", "full screen", "maximize", "theatre mode", "theater mode"):
            send_keys("f")
            return "Toggled fullscreen"
        elif cmd in ("mute", "unmute", "sound"):
            send_keys("m")
            return "Toggled mute"
        elif cmd == "volume_up":
            send_keys("{UP 3}")
            return "Increased volume"
        elif cmd == "volume_down":
            send_keys("{DOWN 3}")
            return "Decreased volume"
        elif cmd == "restart":
            send_keys("0")
            return "Restarted video"
        elif cmd == "forward":
            send_keys("l")
            return "Skipped forward 10s"
        elif cmd == "rewind":
            send_keys("j")
            return "Skipped backward 10s"
        elif cmd == "browser_back":
            send_keys("%{LEFT}")
            return "Navigated back"
        elif cmd == "browser_forward":
            send_keys("%{RIGHT}")
            return "Navigated forward"
        else:
            # YouTube universal play/pause shortcut is 'k'
            send_keys("k")
            return "Toggled media playback"

    # ─── Internal Helpers ─────────────────────────────────────────────────

    def _get_handler(self, action: Action):
        """Map an Action enum to its handler method."""
        handlers = {
            Action.OPEN_APP: self.open_app,
            Action.CLOSE_APP: self.close_app,
            Action.CLICK: self.click_element,
            Action.TYPE_TEXT: self.type_text,
            Action.NAVIGATE: self.navigate,
            Action.MINIMIZE: self.minimize_window,
            Action.MAXIMIZE: self.maximize_window,
            Action.SAVE: self.save,
            Action.SCROLL: self.scroll_page,
            Action.SELECT_RESULT: self.select_search_result,
            Action.NEW_TAB: self.new_tab,
            Action.CLOSE_TAB: self.close_tab,
            Action.MEDIA_CONTROL: self.media_control,
        }
        return handlers.get(action)

    def _connect_by_title(
        self, title_contains: str, timeout: int | float
    ) -> Application:
        """Connect to a window by title substring, with polling and disambiguation.

        Uses find_elements (plural) instead of Application.connect(title_re=...)
        to avoid ElementAmbiguousError. Polls every 0.5s until timeout.

        When multiple windows match (common with Chrome — browser window +
        background helpers), picks the one with the longest title (real app
        windows have titles like "YouTube - Google Chrome", while helpers
        have short/empty titles).
        """
        import re as re_module

        title_pattern = re_module.compile(
            f".*{re_module.escape(title_contains)}.*", re_module.IGNORECASE
        )
        deadline = time.time() + timeout

        logger.debug("Polling for window matching %r (timeout=%ss)...", title_contains, timeout)

        while time.time() < deadline:
            try:
                elements = find_elements(backend="uia")
            except Exception:
                elements = []

            # Filter by title
            matches = []
            for elem in elements:
                try:
                    name = elem.name or ""
                    if title_pattern.match(name):
                        matches.append(elem)
                except Exception:
                    continue

            if matches:
                # Pick the best match: longest title = most likely the real window
                best = max(matches, key=lambda e: len(e.name or ""))
                pid = best.process_id
                logger.debug(
                    "Found %d match(es) for %r. Selected PID %d (%r).",
                    len(matches), title_contains, pid, best.name,
                )
                try:
                    app = Application(backend="uia").connect(process=pid)
                    return app
                except Exception as exc:
                    logger.debug("connect(process=%d) failed: %s", pid, exc)
                    # Try the next best match
                    for m in sorted(matches, key=lambda e: len(e.name or ""), reverse=True)[1:]:
                        try:
                            app = Application(backend="uia").connect(process=m.process_id)
                            return app
                        except Exception:
                            continue

            time.sleep(0.5)

        raise ElementNotFoundError(
            f"No windows matching '{title_contains}' found within {timeout}s"
        )

    def _get_app_connection(self, app_name: str) -> Application:
        """Get an existing pywinauto connection for a named app.

        Resolution order:
        1. Return cached connection if we have one
        2. Connect by tracked PID if we launched it
        3. Connect by title with ambiguity handling
        """
        key = app_name.strip().lower()

        # 1. Cached connection
        if key in self._apps:
            return self._apps[key]

        # 2. Connect by PID if we launched it
        if key in self._pids:
            try:
                app = Application(backend="uia").connect(
                    process=self._pids[key],
                    timeout=ELEMENT_WAIT_TIMEOUT,
                )
                self._apps[key] = app
                return app
            except (PywinautoTimeoutError, ElementNotFoundError):
                # PID might be stale — fall through to title-based
                self._pids.pop(key, None)
                logger.debug("Stale PID for %r, falling back to title match.", key)

        # 3. Connect by title (with ambiguity handling)
        try:
            info = resolve(app_name)
            app = self._connect_by_title(
                info.window_title_contains,
                timeout=ELEMENT_WAIT_TIMEOUT,
            )
            self._apps[key] = app
            return app
        except (UnknownAppError, PywinautoTimeoutError, ElementNotFoundError) as exc:
            raise ExecutionError(
                f"App {app_name!r} is not running or could not be found. "
                f"Try opening it first.",
                Action.UNKNOWN,
            ) from exc

    def _get_app_connection_any_browser(self) -> Application:
        """Get a connection to any open browser window."""
        # Check tracked apps for a browser
        for name in ("chrome", "google chrome"):
            if name in self._apps:
                return self._apps[name]

        # Try connecting to Chrome with ambiguity handling
        try:
            app = self._connect_by_title("Chrome", timeout=ELEMENT_WAIT_TIMEOUT)
            self._apps["chrome"] = app
            return app
        except (PywinautoTimeoutError, ElementNotFoundError) as exc:
            raise ExecutionError(
                "No browser window found. Open a browser first.",
                Action.NAVIGATE,
            ) from exc

    def _find_element(
        self,
        window_title: str = "",
        name: str = "",
        automation_id: str = "",
        control_type: str = "",
    ) -> Any:
        """Find a UI element using flexible criteria.

        Searches the UIA tree of the target window (or the desktop if no
        window is specified). At least one of name/automation_id/control_type
        must be provided.

        Returns:
            A pywinauto wrapper for the matched element.

        Raises:
            ExecutionError: If the element can't be found.
        """
        criteria: dict[str, Any] = {}
        if name:
            criteria["title"] = name
        if automation_id:
            criteria["auto_id"] = automation_id
        if control_type:
            criteria["control_type"] = control_type

        if not criteria:
            raise ExecutionError(
                "No search criteria provided for find_element.",
                Action.CLICK,
            )

        try:
            if window_title:
                # Search within a specific window (with ambiguity handling)
                app = self._connect_by_title(
                    window_title, timeout=ELEMENT_WAIT_TIMEOUT
                )
                window = app.top_window()
                element = window.child_window(**criteria).wait(
                    "visible", timeout=ELEMENT_WAIT_TIMEOUT
                )
            else:
                # Search across the entire desktop
                desktop = Desktop(backend="uia")
                element = desktop.window(**criteria)

            return element

        except (PywinautoTimeoutError, ElementNotFoundError) as exc:
            raise ExecutionError(
                f"Element not found: {criteria} "
                f"(window={window_title!r}).",
                Action.CLICK,
            ) from exc
