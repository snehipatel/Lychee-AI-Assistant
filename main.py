"""Lychee — AI Desktop Automation Assistant.

Entry point supporting both voice and text input modes with RuleParser and Floating Desktop Overlay.

Usage:
    python main.py              # Voice mode (default) — speak commands
    python main.py --text       # Text mode — type commands
    python main.py --no-overlay # Run without floating desktop widget
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import uuid

from lychee.executor.app_registry import resolve, UnknownAppError
from lychee.executor.uia_executor import UIAExecutor, ExecutionError
from lychee.parser.intent import Action, Intent
from lychee.parser.rule_parser import RuleParser
from lychee.ui.floating_widget import FloatingWidget

# ─── Logging Setup ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("lychee")


# ─── Session ──────────────────────────────────────────────────────────────────

SESSION_ID = str(uuid.uuid4())


def main() -> None:
    """Run Lychee in the selected input mode."""
    arg_parser = argparse.ArgumentParser(description="Lychee — AI Desktop Automation Assistant")
    arg_parser.add_argument(
        "--mode", "-m",
        choices=["voice", "text"],
        default="voice",
        help="Input mode: 'voice' (default) or 'text'",
    )
    arg_parser.add_argument(
        "--text", "-t",
        action="store_true",
        help="Shorthand for --mode text",
    )
    arg_parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the floating desktop overlay widget",
    )
    args = arg_parser.parse_args()

    mode = "text" if args.text else args.mode

    _print_banner(mode)

    executor = UIAExecutor()
    parser = RuleParser()

    # Launch floating desktop widget
    overlay = None
    if not args.no_overlay:
        try:
            overlay = FloatingWidget()
            overlay.start()
        except Exception as e:
            logger.warning("Could not launch floating widget: %s", e)

    try:
        if mode == "voice":
            _run_voice_mode(parser, executor, overlay)
        else:
            _run_text_mode(parser, executor, overlay)
    finally:
        if overlay:
            overlay.stop()


def _print_banner(mode: str) -> None:
    """Print the startup banner."""
    mode_icon = "🎤" if mode == "voice" else "⌨️"
    print()
    print("  🍒 Lychee — AI Desktop Automation Assistant")
    print(f"  Session: {SESSION_ID[:8]}...")
    print(f"  Mode: {mode_icon} {mode.capitalize()}")
    print("  Widget: 🍒 Floating Desktop Icon Active (Bottom-Right)")
    print()


# ─── Voice Mode ──────────────────────────────────────────────────────────────

def _run_voice_mode(
    parser: RuleParser,
    executor: UIAExecutor,
    overlay: FloatingWidget | None = None,
) -> None:
    """Run with Vosk voice recognition."""
    try:
        from lychee.input.voice_input import VoiceInput, VoiceInputError
    except ImportError:
        print("  ⚠ Voice dependencies not installed.")
        print("  Install with: pip install vosk sounddevice")
        print("  Falling back to text mode...\n")
        _run_text_mode(parser, executor, overlay)
        return

    voice = VoiceInput()
    exec_lock = threading.Lock()

    def on_command(text: str) -> None:
        """Called when a complete utterance is recognized."""
        if not text:
            return

        with exec_lock:
            print(f"\r  🎤 Heard: {text!r}" + " " * 30)
            if overlay:
                overlay.set_heard(text)

            _process_command(text, parser, executor, overlay)
            print("\n  🎤 Listening...", flush=True)
            if overlay:
                overlay.set_listening()

    def on_partial(text: str) -> None:
        """Called during speech (partial recognition)."""
        if text:
            display = f"  🎤 ... {text}"
            print(f"\r{display}" + " " * max(0, 60 - len(display)), end="", flush=True)
            if overlay:
                overlay.set_partial(text)

    voice.on_command = on_command
    voice.on_partial = on_partial

    try:
        voice.start()
        print("  🎤 Listening... (say 'quit' or 'exit' to stop)")
        print("  💡 Try: 'open chrome', 'go to youtube.com', 'open notepad', 'close notepad'")
        print()

        while voice.is_running:
            try:
                raw = input("")
                if raw.strip().lower() in ("quit", "exit", "q"):
                    break
            except (EOFError, KeyboardInterrupt):
                break

    except Exception as e:
        print(f"\n  ⚠ Voice error: {e}")
        print("  Falling back to text mode...\n")
        _run_text_mode(parser, executor, overlay)
        return
    finally:
        voice.stop()
        print("\n  Goodbye!")


# ─── Text Mode ───────────────────────────────────────────────────────────────

def _run_text_mode(
    parser: RuleParser,
    executor: UIAExecutor,
    overlay: FloatingWidget | None = None,
) -> None:
    """Run with text input."""
    print("  Type 'help' for commands, 'quit' to exit.\n")

    while True:
        try:
            raw = input("  lychee> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            print("  Goodbye!")
            break

        if raw.lower() == "help":
            _print_help()
            continue

        _process_command(raw, parser, executor, overlay)


# ─── Command Processing ──────────────────────────────────────────────────────

def _process_command(
    raw: str,
    parser: RuleParser,
    executor: UIAExecutor,
    overlay: FloatingWidget | None = None,
) -> None:
    """Parse and execute a command string (used by both voice and text modes)."""
    intents = parser.parse(raw)

    if not intents:
        print(f"  ⚠ Empty or unrecognized command: {raw!r}")
        if overlay:
            overlay.set_error("Unknown command")
        return

    for intent in intents:
        # Handle system shutdown/quit
        if intent.action == Action.CLOSE_APP and intent.target == "lychee":
            print("  Goodbye!")
            if overlay:
                overlay.stop()
            sys.exit(0)

        # Handle help
        if intent.action == Action.UNKNOWN and intent.target == "help":
            _print_help()
            if overlay:
                overlay.set_success("Help displayed")
            continue

        # Handle unknown/unrecognized
        if intent.action == Action.UNKNOWN:
            # Check if user just spoke an app name
            try:
                resolve(intent.target)
                intent = Intent(action=Action.OPEN_APP, target=intent.target, raw_text=raw)
            except UnknownAppError:
                print(f"  ⚠ Unknown command: {raw!r}. Say or type 'help' for commands.")
                if overlay:
                    overlay.set_error(f"Unknown: {raw}")
                continue

        # Show executing on widget
        if overlay:
            overlay.set_executing(intent.target or intent.action.value)

        # Execute intent via UIA
        result = executor.execute(intent)
        status = "✓" if result["success"] else "✗"
        print(f"  {status} {result['message']} ({result['duration_ms']:.0f}ms)")

        # Update overlay result
        if overlay:
            if result["success"]:
                overlay.set_success(result["message"])
            else:
                overlay.set_error(result["message"])


def _print_help() -> None:
    """Print available commands."""
    print("""
  Commands (voice or text):
    open <app>              Open an application (or just say app name)
                            (e.g., chrome, notepad, edge, vscode, calculator,
                             explorer, cmd, powershell, paint, task manager,
                             spotify, discord, vlc, word, excel, powerpoint)
    close <app> / close     Close application or active window
                            (e.g., 'close notepad', 'notepad close', 'close')
    go to <url>             Navigate to a URL (e.g. 'go to youtube.com')
    search <query>          Google search (e.g. 'search for weather today')
    type <text>             Type text into the focused element
    minimize <app>          Minimize app window
    maximize <app>          Maximize app window
    save                    Send Ctrl+S (Save)
    help                    Show this help
    quit / exit             Exit Lychee
""")


if __name__ == "__main__":
    main()
