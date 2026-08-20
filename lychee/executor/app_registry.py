"""App registry — maps friendly app names to launch commands.

Supports all major Windows desktop applications out of the box with
comprehensive phonetic alias mapping and fuzzy matching for voice recognition.

Resolution strategy:
1. Exact alias lookup
2. Phonetic / common mishearing aliases (e.g., 'notebag', 'not bad' -> notepad)
3. Fuzzy matching via difflib (cutoff 0.60)
4. Executable path discovery: Common install paths -> Windows Registry (App Paths) -> PATH
"""

from __future__ import annotations

import difflib
import logging
import os
import shutil
import winreg
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class AppInfo:
    """How to launch and identify an application.

    Attributes:
        exe: Executable name (e.g. "chrome.exe").
        common_paths: OS-specific paths where this app is commonly installed.
        window_class: Optional — the window class name for UIA matching.
        window_title_contains: Substring to match window title against.
    """

    exe: str
    common_paths: list[str] = field(default_factory=list)
    window_class: str = ""
    window_title_contains: str = ""


# ─── Registry of Famous Windows Applications ──────────────────────────────────

_REGISTRY: dict[frozenset[str], AppInfo] = {
    # Web Browsers
    frozenset({
        "chrome", "google chrome", "google", "crome", "chrom", "google chrom"
    }): AppInfo(
        exe="chrome.exe",
        common_paths=[
            r"%PROGRAMFILES%\Google\Chrome\Application\chrome.exe",
            r"%PROGRAMFILES(X86)%\Google\Chrome\Application\chrome.exe",
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
        ],
        window_class="Chrome_WidgetWin_1",
        window_title_contains="Chrome",
    ),
    frozenset({
        "edge", "microsoft edge", "ms edge", "browser"
    }): AppInfo(
        exe="msedge.exe",
        common_paths=[
            r"%PROGRAMFILES(X86)%\Microsoft\Edge\Application\msedge.exe",
            r"%PROGRAMFILES%\Microsoft\Edge\Application\msedge.exe",
        ],
        window_class="Chrome_WidgetWin_1",
        window_title_contains="Edge",
    ),

    # Text & Code Editors
    frozenset({
        "notepad", "note pad", "notebag", "note bag", "not bad", "know pad",
        "know bad", "notepads", "text editor"
    }): AppInfo(
        exe="notepad.exe",
        common_paths=[
            r"%WINDIR%\notepad.exe",
            r"%WINDIR%\System32\notepad.exe",
        ],
        window_class="Notepad",
        window_title_contains="Notepad",
    ),
    frozenset({
        "vscode", "vs code", "v s code", "visual studio code", "visual studio", "code"
    }): AppInfo(
        exe="code.cmd",
        common_paths=[
            r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
            r"%PROGRAMFILES%\Microsoft VS Code\Code.exe",
        ],
        window_class="Chrome_WidgetWin_1",
        window_title_contains="Visual Studio Code",
    ),

    # Utilities & Tools
    frozenset({
        "calculator", "calc", "calculater", "calci"
    }): AppInfo(
        exe="calc.exe",
        common_paths=[
            r"%WINDIR%\System32\calc.exe",
            r"%WINDIR%\calc.exe",
        ],
        window_title_contains="Calculator",
    ),
    frozenset({
        "explorer", "file explorer", "files", "my computer", "this pc", "folder"
    }): AppInfo(
        exe="explorer.exe",
        common_paths=[
            r"%WINDIR%\explorer.exe",
        ],
        window_title_contains="File Explorer",
    ),
    frozenset({
        "cmd", "command prompt", "terminal", "command line", "cmd exe"
    }): AppInfo(
        exe="cmd.exe",
        common_paths=[
            r"%WINDIR%\System32\cmd.exe",
        ],
        window_title_contains="Command Prompt",
    ),
    frozenset({
        "powershell", "power shell", "windows powershell"
    }): AppInfo(
        exe="powershell.exe",
        common_paths=[
            r"%WINDIR%\System32\WindowsPowerShell\v1.0\powershell.exe",
        ],
        window_title_contains="PowerShell",
    ),
    frozenset({
        "paint", "ms paint", "mspaint"
    }): AppInfo(
        exe="mspaint.exe",
        common_paths=[
            r"%WINDIR%\System32\mspaint.exe",
        ],
        window_title_contains="Paint",
    ),
    frozenset({
        "task manager", "taskmgr", "task manager app"
    }): AppInfo(
        exe="taskmgr.exe",
        common_paths=[
            r"%WINDIR%\System32\taskmgr.exe",
        ],
        window_title_contains="Task Manager",
    ),
    frozenset({
        "control panel", "settings", "control"
    }): AppInfo(
        exe="control.exe",
        common_paths=[
            r"%WINDIR%\System32\control.exe",
        ],
        window_title_contains="Control Panel",
    ),

    # Media & Communication
    frozenset({
        "vlc", "vlc player", "vlc media player", "media player"
    }): AppInfo(
        exe="vlc.exe",
        common_paths=[
            r"%PROGRAMFILES%\VideoLAN\VLC\vlc.exe",
            r"%PROGRAMFILES(X86)%\VideoLAN\VLC\vlc.exe",
        ],
        window_title_contains="VLC",
    ),
    frozenset({
        "spotify", "spotify music", "music player"
    }): AppInfo(
        exe="Spotify.exe",
        common_paths=[
            r"%APPDATA%\Spotify\Spotify.exe",
            r"%LOCALAPPDATA%\Microsoft\WindowsApps\Spotify.exe",
        ],
        window_title_contains="Spotify",
    ),
    frozenset({
        "discord", "discord app"
    }): AppInfo(
        exe="Discord.exe",
        common_paths=[
            r"%LOCALAPPDATA%\Discord\Update.exe",
        ],
        window_title_contains="Discord",
    ),

    # Microsoft Office
    frozenset({
        "word", "ms word", "microsoft word", "winword"
    }): AppInfo(
        exe="WINWORD.EXE",
        common_paths=[
            r"%PROGRAMFILES%\Microsoft Office\root\Office16\WINWORD.EXE",
            r"%PROGRAMFILES(X86)\Microsoft Office\root\Office16\WINWORD.EXE",
        ],
        window_title_contains="Word",
    ),
    frozenset({
        "excel", "ms excel", "microsoft excel"
    }): AppInfo(
        exe="EXCEL.EXE",
        common_paths=[
            r"%PROGRAMFILES%\Microsoft Office\root\Office16\EXCEL.EXE",
            r"%PROGRAMFILES(X86)\Microsoft Office\root\Office16\EXCEL.EXE",
        ],
        window_title_contains="Excel",
    ),
    frozenset({
        "powerpoint", "power point", "ppt", "microsoft powerpoint", "ms powerpoint"
    }): AppInfo(
        exe="POWERPNT.EXE",
        common_paths=[
            r"%PROGRAMFILES%\Microsoft Office\root\Office16\POWERPNT.EXE",
            r"%PROGRAMFILES(X86)\Microsoft Office\root\Office16\POWERPNT.EXE",
        ],
        window_title_contains="PowerPoint",
    ),
}

# Build flat lookup table: alias -> AppInfo
_ALIAS_MAP: dict[str, AppInfo] = {}
for aliases, info in _REGISTRY.items():
    for alias in aliases:
        _ALIAS_MAP[alias] = info


class UnknownAppError(Exception):
    """Raised when an app name can't be resolved to a known executable."""


def _check_registry(exe_name: str) -> str | None:
    """Check Windows registry App Paths for an executable."""
    key_path = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "")
                if value and Path(value).exists():
                    return str(value)
        except OSError:
            continue

    return None


def _resolve_exe_path(info: AppInfo) -> str | None:
    """Find the actual executable path for an AppInfo entry."""
    # 1. Check common installation paths
    for path_template in info.common_paths:
        expanded = os.path.expandvars(path_template)
        if Path(expanded).exists():
            logger.debug("Found via common path: %s", expanded)
            return expanded

    # 2. Check Windows registry (App Paths)
    reg_path = _check_registry(info.exe)
    if reg_path:
        logger.debug("Found via registry: %s", reg_path)
        return reg_path

    # 3. Fall back to system PATH
    which_path = shutil.which(info.exe)
    if which_path:
        logger.debug("Found via PATH: %s", which_path)
        return which_path

    return None


def resolve(app_name: str) -> AppInfo:
    """Resolve a friendly app name to its launch info.

    Applies exact lookup -> fuzzy matching -> executable path discovery.

    Args:
        app_name: User-provided app name (case-insensitive).

    Returns:
        AppInfo with resolved exe path and window matching hints.

    Raises:
        UnknownAppError: If the app name doesn't match any known application.
    """
    key = app_name.strip().lower()

    # Step 1: Direct alias match
    info = _ALIAS_MAP.get(key)

    # Step 2: Fuzzy match against known aliases if no exact match
    if info is None:
        matches = difflib.get_close_matches(key, _ALIAS_MAP.keys(), n=1, cutoff=0.60)
        if matches:
            best_match = matches[0]
            logger.info("Fuzzy matched app name %r -> %r", app_name, best_match)
            info = _ALIAS_MAP[best_match]

    if info is None:
        available = sorted({
            "chrome", "edge", "notepad", "vscode", "calculator",
            "explorer", "cmd", "powershell", "paint", "task manager",
            "vlc", "spotify", "discord", "word", "excel", "powerpoint"
        })
        raise UnknownAppError(
            f"Unknown app: {app_name!r}. "
            f"Known apps: {', '.join(available)}"
        )

    # Resolve executable path on disk
    resolved_path = _resolve_exe_path(info)

    if resolved_path:
        logger.debug("Resolved %r -> %s", app_name, resolved_path)
        return AppInfo(
            exe=resolved_path,
            common_paths=info.common_paths,
            window_class=info.window_class,
            window_title_contains=info.window_title_contains,
        )
    else:
        logger.warning(
            "Could not find installed executable for %r on this machine.",
            app_name,
        )
        return info


def list_apps() -> list[str]:
    """Return a sorted list of all known primary app names."""
    primary_names = sorted({
        "calculator", "chrome", "cmd", "control panel", "discord", "edge",
        "excel", "explorer", "notepad", "paint", "powershell", "powerpoint",
        "spotify", "task manager", "vlc", "vscode", "word"
    })
    return primary_names
